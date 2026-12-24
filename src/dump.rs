//! The indexed dump: classes with their layouts, the objects, roots,
//! threads and stacks. Built by `index.rs`, read by everything after.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::io;
use std::ops::Range;
use std::sync::OnceLock;

use super::boxed::Tally;
use super::cache::{Reader, Writer};
use super::classes::{Class, Classes, Names, Static};
use super::hash::GOLDEN_RATIO;
use super::hprof::{Frame, Header, Piece, Root, Ty, Value};
use super::objects::Objects;
use super::parallel;
use super::sizes::Sizing;

pub const NONE: u32 = u32::MAX;

/// Multiply-fold hash for id-keyed maps: ids are addresses, `SipHash` is waste.
#[derive(Default, Clone, Copy)]
pub struct FastHash(u64);

/// Folds the well-mixed high bits of the product back into the low bits a table indexes by.
const FAST_HASH_FOLD: u32 = 29;

impl Hasher for FastHash {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for eight in bytes.chunks(8) {
            let mut value = [0; 8];
            value[..eight.len()].copy_from_slice(eight);
            self.write_u64(u64::from_le_bytes(value));
        }
    }

    fn write_u64(&mut self, value: u64) {
        let hash = (self.0 ^ value).wrapping_mul(GOLDEN_RATIO);
        self.0 = hash ^ (hash >> FAST_HASH_FOLD);
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHash>>;

/// Symbol texts in one piece, found by id: no allocation per symbol. They come long before the first is asked
/// for, so the index is only made then, with room for all of them.
#[derive(Default)]
pub struct Symbols {
    text: Vec<u8>,
    /// Ids, and where the text of each starts and how long it is.
    places: Vec<(u64, u64, u32)>,
    /// Their positions in `places`, in as many maps as there were workers to make them.
    index: OnceLock<Vec<FastMap<u64, u32>>>,
}

/// Which of `count` maps has an id.
#[inline]
fn map_of(id: u64, count: usize) -> usize {
    ((id.wrapping_mul(GOLDEN_RATIO) >> 32) as usize * count) >> 32
}

impl Symbols {
    pub fn insert(&mut self, id: u64, text: &[u8]) {
        self.place(id, self.text.len() as u64, text.len() as u32);
        self.text.extend_from_slice(text);
    }

    /// Bring the text that symbols were placed in.
    pub fn set_text(&mut self, text: Vec<u8>) {
        self.text = text;
    }

    /// Add a symbol by where it is in the text, which comes later: see [`Symbols::set_text`].
    pub fn place(&mut self, id: u64, start: u64, len: u32) {
        self.places.push((id, start, len));
        self.index.take();
    }

    /// The text of a symbol; the last one the file has for an id counts.
    pub fn get(&self, id: u64) -> Option<Cow<'_, str>> {
        let maps = self.index();
        maps[map_of(id, maps.len())].get(&id).map(|&at| self.text_at(at as usize))
    }

    /// What finds a symbol by its id. It is made on the workers, so before any of them asks for a symbol:
    /// one that waited for it could not help to make it.
    pub fn index(&self) -> &[FastMap<u64, u32>] {
        self.index.get_or_init(|| {
            let maps: Vec<usize> = (0..parallel::threads()).collect();
            parallel::items(&maps, |&map| {
                let mine = (0u32..).zip(&self.places).filter(|&(_, &(id, ..))| map_of(id, maps.len()) == map);
                let room = self.places.len() / maps.len();
                let mut index = FastMap::with_capacity_and_hasher(room, BuildHasherDefault::default());
                index.extend(mine.map(|(at, &(id, ..))| (id, at)));
                index
            })
        })
    }

    fn text_at(&self, at: usize) -> Cow<'_, str> {
        let (_, start, len) = self.places[at];
        String::from_utf8_lossy(&self.text[start as usize..][..len as usize])
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, Cow<'_, str>)> {
        self.places.iter().enumerate().map(|(at, &(id, ..))| (id, self.text_at(at)))
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        out.list(&self.text)?;
        out.rows(self.places.iter().map(|&(id, start, len)| [id, start, u64::from(len)]))
    }

    pub fn read(input: &mut Reader) -> io::Result<Symbols> {
        let text = input.list()?;
        let places = input.rows()?.into_iter().map(|[id, start, len]| (id, start, len as u32)).collect();
        Ok(Symbols { text, places, index: OnceLock::new() })
    }

    /// Only the symbols `keep` names, each once.
    pub fn only(&self, keep: impl IntoIterator<Item = u64>) -> Symbols {
        let mut kept = Symbols::default();
        let mut seen = HashSet::new();
        for id in keep.into_iter().filter(|&id| seen.insert(id)) {
            if let Some(text) = self.get(id) {
                kept.insert(id, text.as_bytes());
            }
        }
        kept
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Kind {
    Instance,
    ObjectArray,
    PrimitiveArray,
    Class,
}

impl Kind {
    pub const ALL: [Kind; 4] = [Kind::Instance, Kind::ObjectArray, Kind::PrimitiveArray, Kind::Class];
}

/// Hashes of primitive arrays, of one block after another.
#[derive(Clone, Default)]
pub struct HashList {
    /// The places of the arrays in their blocks, ascending in each.
    pub places: Vec<u16>,
    /// The grouping hash of each.
    pub contents: Vec<u64>,
    /// When a baseline is to show it, the String hash of each byte and char array, zero for one not taken.
    /// Else empty.
    pub strings: Vec<u64>,
}

/// The hashes the index pass took of the primitive arrays: a list for each run of the file, and where in
/// which the ones of each block are.
#[derive(Clone, Default)]
pub struct ArrayHashes {
    lists: Vec<HashList>,
    parts: Vec<(usize, Range<usize>)>,
}

/// The hashes of one block.
#[derive(Clone, Copy)]
pub struct BlockHashes<'h> {
    pub places: &'h [u16],
    pub contents: &'h [u64],
    pub strings: &'h [u64],
}

impl ArrayHashes {
    pub fn new(lists: Vec<HashList>, parts: Vec<(usize, Range<usize>)>) -> ArrayHashes {
        ArrayHashes { lists, parts }
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        out.number(self.lists.len() as u64)?;
        for HashList { places, contents, strings } in &self.lists {
            out.list(places)?;
            out.list(contents)?;
            out.list(strings)?;
        }
        out.rows(
            self.parts.iter().map(|(list, part)| [*list, part.start, part.end].map(|value| value as u64)),
        )
    }

    pub fn read(input: &mut Reader) -> io::Result<ArrayHashes> {
        let mut lists = Vec::new();
        for _ in 0..input.number()? {
            lists.push(HashList { places: input.list()?, contents: input.list()?, strings: input.list()? });
        }
        let part = |part: [u64; 3]| part.map(|value| value as usize);
        let parts = input.rows()?.into_iter().map(part).map(|[list, start, end]| (list, start..end));
        Ok(ArrayHashes { lists, parts: parts.collect() })
    }

    /// The String hashes were taken.
    pub fn has_strings(&self) -> bool {
        self.lists.iter().any(|list| !list.strings.is_empty())
    }

    /// The hashes of the block at `at`.
    pub fn of(&self, at: usize) -> BlockHashes<'_> {
        let (list, part) = &self.parts[at];
        let HashList { places, contents, strings } = &self.lists[*list];
        BlockHashes {
            places: &places[part.clone()],
            contents: &contents[part.clone()],
            strings: strings.get(part.clone()).unwrap_or(&[]),
        }
    }

    /// Keep the grouping hashes of the arrays `keep` accepts by block and place, and drop the rest.
    pub fn retain(&mut self, keep: impl Fn(usize, u16) -> bool + Sync) {
        let mut parts: Vec<Vec<(usize, Range<usize>)>> = vec![Vec::new(); self.lists.len()];
        for (at, (list, part)) in self.parts.iter().enumerate() {
            parts[*list].push((at, part.clone()));
        }
        for parts in &mut parts {
            parts.sort_unstable_by_key(|(_, part)| part.start);
        }
        let moved = parallel::chunks(&mut self.lists, |first, lists| {
            let mut moved = Vec::new();
            for (list, parts) in lists.iter_mut().zip(&parts[first..]) {
                let mut kept = 0;
                for (at, part) in parts {
                    let start = kept;
                    for index in part.clone() {
                        if keep(*at, list.places[index]) {
                            list.places[kept] = list.places[index];
                            list.contents[kept] = list.contents[index];
                            kept += 1;
                        }
                    }
                    moved.push((*at, start..kept));
                }
                list.places.truncate(kept);
                list.contents.truncate(kept);
                list.places.shrink_to_fit();
                list.contents.shrink_to_fit();
                list.strings = Vec::new();
            }
            moved
        });
        for (at, part) in moved.into_iter().flatten() {
            self.parts[at].1 = part;
        }
    }
}

/// A stack trace, as frame ids.
pub struct Trace {
    pub frames: Vec<u64>,
}

/// A thread root with its stack.
pub struct Thread {
    pub object: u32,
    pub serial: u32,
    pub trace_serial: u32,
}

/// Everything pass one learned about the file.
pub struct Dump {
    pub path: String,
    pub file_size: u64,
    pub gzip: bool,
    /// The archive member the dump was read from, when it was one.
    pub member: Option<String>,
    pub header: Header,
    pub truncated: bool,
    pub sizing: Sizing,
    /// Heap sub-record byte ranges, for parallel passes over a plain file.
    pub chunks: Vec<(u64, u64)>,
    /// The same records in smaller pieces, with the ids in each.
    pub pieces: Vec<Piece>,
    /// Interned field names, by the labels in `Field::name` and `Static::name`.
    pub names: Names,
    pub symbols: Symbols,
    pub classes: Classes,
    /// By class: the object that stands for it, `NONE` when there is none.
    pub class_objects: Vec<u32>,
    pub objects: Objects,
    /// The values of the boxed classes.
    pub boxed: Vec<Tally>,
    pub roots: Vec<(u32, Root)>,
    pub dangling_roots: u64,
    /// Objects ART marked unreachable: counted, never roots.
    pub marked_unreachable: u64,
    pub threads: Vec<Thread>,
    pub traces: HashMap<u32, Trace>,
    pub frames: FastMap<u64, Frame>,
    pub class_by_serial: FastMap<u32, u32>,
    /// `java.lang.Class`, `java.lang.String`, and the `value` / `name` labels.
    pub class_class: u32,
    pub string_class: u32,
    pub value_label: u32,
    pub name_label: u32,
}

impl Dump {
    pub fn lookup(&self, id: u64) -> Option<u32> {
        self.objects.lookup(id)
    }

    pub fn class_of(&self, object: u32) -> &Class {
        &self.classes[self.objects.class(object as usize) as usize]
    }

    pub fn class_name(&self, object: u32) -> &str {
        self.classes.name(self.objects.class(object as usize))
    }

    pub fn class_by_serial(&self, serial: u32) -> Option<u32> {
        self.class_by_serial.get(&serial).copied()
    }

    /// The class with exactly this name that has a layout, else any with the name.
    pub fn class_named(&self, name: &str) -> Option<u32> {
        self.classes.named(name)
    }

    /// Whether `class` is `base` or extends it.
    pub fn extends(&self, class: u32, base: u32) -> bool {
        self.ancestry(class).any(|ancestor| ancestor == base)
    }

    /// A class and its superclasses, nearest first.
    pub fn ancestry(&self, class: u32) -> impl Iterator<Item = u32> + '_ {
        self.classes.ancestry(class)
    }

    /// Index of an interned field name.
    pub fn name_id(&self, name: &str) -> Option<u32> {
        self.names.find(name)
    }

    /// Instance field layout for `class`: `(name, type, offset)` up the chain.
    pub fn field_layout(&self, class: u32) -> Vec<(u32, Ty, u32)> {
        self.classes.field_layout(self.header.id_size, class).collect()
    }

    /// Offset and type of the instance field called `name`, if `class` has one.
    pub fn field_offset(&self, class: u32, name: &str) -> Option<(u32, Ty)> {
        self.classes.field_offset(self.header.id_size, class, |place| {
            self.names.get(self.classes.field_at(place).name) == name
        })
    }

    /// The label a class-object edge carries for its `k`-th static field.
    pub fn static_name(&self, class: u32, index: usize) -> &str {
        self.names.get(self.classes.statics(class)[index].name)
    }

    pub fn static_value(&self, class: u32, name: &str) -> Option<Value> {
        let mut statics = self.classes.statics(class).iter();
        statics.find(|field| self.names.get(field.name) == name).map(Static::value)
    }

    /// A thread's stack, top frame first.
    pub fn stack(&self, trace_serial: u32) -> Vec<String> {
        let Some(trace) = self.traces.get(&trace_serial) else { return Vec::new() };
        trace.frames.iter().map(|id| self.frame_text(*id)).collect()
    }

    /// `Class.method(File.java:12)` for a frame id.
    pub fn frame_text(&self, frame_id: u64) -> String {
        let Some(frame) = self.frames.get(&frame_id) else { return format!("<frame 0x{frame_id:x}>") };
        let class = self.class_by_serial(frame.class_serial).map_or("?", |class| self.classes.name(class));
        let method = self.symbols.get(frame.method_id).unwrap_or("?".into());
        let source = self.symbols.get(frame.source_id).unwrap_or_default();
        let line = match frame.line {
            n if n > 0 => format!(":{n}"),
            -2 => " compiled".to_string(),
            -3 => " native".to_string(),
            _ => String::new(),
        };
        if source.is_empty() {
            format!("{class}.{method}")
        } else {
            format!("{class}.{method}({source}{line})")
        }
    }

    /// The method holding a java-frame root's local.
    pub fn frame_of(&self, thread_serial: u32, frame: u32) -> Option<String> {
        let thread = self.threads.iter().find(|thread| thread.serial == thread_serial)?;
        let trace = self.traces.get(&thread.trace_serial)?;
        trace.frames.get(frame as usize).map(|id| self.frame_text(*id))
    }
}
