//! Pass one: everything in one read of the heap. Symbols, classes and their layouts, GC roots and thread
//! stacks, and the objects with their references, which the workers turn into blocks as they read.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::hash::Hasher;
use std::io;
use std::ops::{ControlFlow, Range};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

use super::analysis::duplicates::{self, boxed_classes};
use super::blocks::{
    self, BLOCK_LEN, Decoded, Elements, Encoder, FIXED_SLOTS, Form, ShapeKey, ShapeTable, Shapes,
};
use super::boxed::{self, Counter, Values};
use super::classes::{self, Class, Classes, Field, MAX_CLASS_DEPTH, Names, RefKind, Static};
use super::detail::ArrayHash;
use super::dump::{self, ArrayHashes, Dump, FastHash, FastMap, HashList, Kind, NONE, Symbols};
use super::graph::{Graph, LOADER, ReferencePolicy};
use super::hash::GOLDEN_RATIO;
use super::hprof::{
    self, Body, ClassDump, Frame, Header, Heap, IO_BUFFER_SIZE, Reader, ReaderParts, Root, RootKind, Sink,
    Ty, Value, View, Walked, be_uint,
};
use super::ids::{IdMaps, Span};
use super::objects::{Objects, Part};
use super::parallel;
use super::sizes::{SizeMode, Sizing};
use super::source::Progress;
use crate::error::{Error, Result};

/// Byte and char arrays up to this long get the String hash as the walk reads them; a String's longer
/// array is hashed by the detail read.
const STRING_HASH_MAX_BYTES: u64 = 64 << 10;

/// Primitive array classes by `Ty as usize`; room for every HPROF basic-type tag (long, the largest, is 11).
const BASIC_TYPE_SLOTS: usize = 12;

const ARRAY_TYPES: [Ty; 8] =
    [Ty::Bool, Ty::Char, Ty::Float, Ty::Double, Ty::Byte, Ty::Short, Ty::Int, Ty::Long];

/// A block with ascending ids is closed, once it has this many objects, before an id lower than its last or
/// this many bytes on: heap regions are dumped whole, but by several workers in turn.
const MIN_ASCENDING: usize = if cfg!(test) { 4 } else { 1 << 10 };
const REGION_JUMP: u64 = 1 << 20;

/// An array of this many objects is read by several workers, each this many of them at a time.
pub const GIANT_ARRAY: u32 = if cfg!(test) { 16 } else { 1 << 20 };
const GIANT_PART: u64 = if cfg!(test) { 8 } else { 1 << 22 };

/// What the walk takes from an instance's body, by class.
#[derive(Clone, Copy)]
struct Plan {
    /// Where its slots' offsets are: the strong ones, then the weak referents left out of the graph.
    first: u32,
    strong: u32,
    weak: u32,
    /// A boxed class's value.
    boxed: Option<(u32, Ty)>,
    form: Form,
}

/// The classes as the object walk needs them, fixed before the first object and shared by the workers.
struct Layout {
    id_size: u32,
    /// Where the dump is, when it is read in parts.
    view: Option<View>,
    class_by_id: FastMap<u64, u32>,
    plans: Vec<Plan>,
    offsets: Vec<u32>,
    array_classes: [u32; BASIC_TYPE_SLOTS],
    shapes: Mutex<ShapeTable>,
    /// Encoders the workers are done with, for the next run.
    encoders: Mutex<Vec<Encoder>>,
    /// Take the String hash, which only a baseline shows.
    string_hashes: bool,
    /// Ids more than one object has: only the first is kept, so the file is walked in order.
    repeated: HashSet<u64>,
    /// What each class's object references, and where that ends. A writer may dump a class object as an
    /// instance too, of `java.lang.Class`: that one gets the statics and the loader.
    class_targets: Vec<u64>,
    target_ends: Vec<u32>,
    class_class: u32,
    /// Look for class objects among the instances of every class: the names are no help in this file.
    seek_twins: bool,
}

impl Layout {
    /// The ids the object of a class references.
    fn targets_of(&self, class: u32) -> &[u64] {
        let class = class as usize;
        let start = if class == 0 { 0 } else { self.target_ends[class - 1] };
        &self.class_targets[start as usize..self.target_ends[class] as usize]
    }
}

/// What the blocks of one run of the file have besides their objects, a list of each kind for all of them:
/// that goes back to the system whole once it is done with.
#[derive(Default)]
struct Extras {
    /// The ids of the blocks' far targets, where the blocks have no room for them.
    far_ids: Vec<u64>,
    /// Weak referents left out of the graph: the reference's place, and the referent's id.
    weak: Vec<(u32, u64)>,
    hashes: HashList,
    maps: IdMaps,
}

/// Where the parts of one block are in the [`Extras`] of its run.
#[derive(Clone)]
struct Portion {
    run: usize,
    far_ids: Range<usize>,
    weak: Range<usize>,
    hashes: Range<usize>,
}

impl Extras {
    /// The portion of the block that comes next, given the one of the block before.
    fn next_portion(&self, last: Option<&Portion>) -> Portion {
        let after = |last: Option<&Range<usize>>, len| last.map_or(0, |last| last.end)..len;
        Portion {
            run: 0,
            far_ids: after(last.map(|last| &last.far_ids), self.far_ids.len()),
            weak: after(last.map(|last| &last.weak), self.weak.len()),
            hashes: after(last.map(|last| &last.hashes), self.hashes.places.len()),
        }
    }

    fn shrink(&mut self) {
        self.far_ids.shrink_to_fit();
        self.weak.shrink_to_fit();
        self.hashes.places.shrink_to_fit();
        self.hashes.contents.shrink_to_fit();
        self.hashes.strings.shrink_to_fit();
        self.maps.shrink();
    }
}

/// Collects a block's objects and closes it when it is full.
struct Builder {
    /// The block so far.
    encoder: Encoder,
    ascending: bool,
    /// The finished ones.
    parts: Vec<(Part, Portion)>,
    extras: Extras,
    boxed: Counter,
    /// Class objects dumped as instances: the class one stands for, and the one it is an instance of.
    twins: Vec<(u32, u32)>,
    max_id: u64,
    seen: HashSet<u64>,
    /// Classes met lately, by a hash of their ids.
    recent: Vec<(u64, u32)>,
    /// An object's class is not among the known ones.
    missed: bool,
}

/// Classes a builder keeps at hand.
const RECENT_CLASSES: usize = 1 << 10;

impl Builder {
    fn new(layout: &Layout) -> Builder {
        Builder {
            encoder: lock(&layout.encoders).pop().unwrap_or_else(Encoder::new),
            ascending: true,
            parts: Vec::new(),
            extras: Extras::default(),
            boxed: Counter::default(),
            twins: Vec::new(),
            max_id: 0,
            seen: HashSet::new(),
            recent: vec![(0, NONE); RECENT_CLASSES],
            missed: false,
        }
    }

    #[inline]
    fn class_index(&mut self, layout: &Layout, id: u64) -> u32 {
        let slot = id.wrapping_mul(GOLDEN_RATIO) >> (u64::BITS - RECENT_CLASSES.trailing_zeros());
        let recent = &mut self.recent[slot as usize];
        if recent.0 != id || recent.1 == NONE {
            let class = layout.class_by_id.get(&id).copied();
            self.missed |= class.is_none();
            *recent = (id, class.unwrap_or(NONE));
        }
        recent.1
    }

    /// Whether the record with this id adds an object: the first of its id does. Closes a full block.
    fn admit(&mut self, layout: &Layout, id: u64) -> bool {
        self.max_id = self.max_id.max(id);
        if !layout.repeated.is_empty() && layout.repeated.contains(&id) && !self.seen.insert(id) {
            return false;
        }
        let ids = &self.encoder.ids;
        let (descends, jumps) =
            ids.last().map_or((false, false), |&last| (id < last, id.wrapping_sub(last) > REGION_JUMP));
        let full = ids.len() == BLOCK_LEN || self.encoder.is_heavy();
        if full || (jumps && self.ascending && ids.len() >= MIN_ASCENDING) {
            self.close(layout);
        } else {
            self.ascending &= !descends;
        }
        true
    }

    /// Add references with a mask of which are set; how many slots that covers.
    fn push_masked(&mut self, targets: impl Iterator<Item = u64>) -> u32 {
        let (mut slots, mut mask) = (0, 0);
        for target in targets {
            if target != 0 {
                mask |= 1 << (slots % 8);
                self.encoder.references.push(target);
            }
            slots += 1;
            if slots % 8 == 0 {
                self.encoder.masks.push(std::mem::take(&mut mask));
            }
        }
        if slots % 8 != 0 {
            self.encoder.masks.push(mask);
        }
        slots
    }

    /// Turn the objects read so far into a block.
    fn close(&mut self, layout: &Layout) {
        if self.encoder.ids.is_empty() {
            return;
        }
        let span = Span::of(&self.encoder.ids);
        let map = span.map(|span| (0, self.extras.maps.add(&self.encoder.ids, span)));
        let (block, ids) = self.encoder.finish(span, &layout.shapes, &mut self.extras.far_ids);
        self.push_part(Part { block, ids, map });
    }

    fn push_part(&mut self, part: Part) {
        let portion = self.extras.next_portion(self.parts.last().map(|(_, portion)| portion));
        self.parts.push((part, portion));
        self.ascending = true;
    }

    /// Close the last block and hand everything over.
    fn finish(mut self, layout: &Layout) -> Taken {
        self.close(layout);
        lock(&layout.encoders).push(self.encoder);
        let Builder { parts, mut extras, boxed, twins, max_id, missed, .. } = self;
        extras.shrink();
        Taken { parts, extras, boxed: boxed.finish(), twins, max_id, missed }
    }

    fn instance(&mut self, layout: &Layout, id: u64, class_id: u64, body: Body) -> io::Result<()> {
        let class = self.class_index(layout, class_id);
        if class == NONE {
            return Ok(());
        }
        let plan = layout.plans[class as usize];
        let reads = plan.strong + plan.weak > 0 || plan.boxed.is_some();
        let bytes = if reads { body.bytes()? } else { &[] };
        let id_size = layout.id_size;
        let value = plan.boxed.and_then(|(at, ty)| Value::decode(ty, bytes.get(at as usize..)?, id_size));
        if let Some(value) = value {
            self.boxed.add(class, value.bits());
        }
        if !self.admit(layout, id) {
            return Ok(());
        }
        // Zero past a short body, like a null.
        let width = id_size as usize;
        let read = |&at: &u32| bytes.get(at as usize..at as usize + width).map_or(0, be_uint);
        let offsets = &layout.offsets[plan.first as usize..][..(plan.strong + plan.weak) as usize];
        let (strong, weak) = offsets.split_at(plan.strong as usize);
        if (class == layout.class_class || layout.seek_twins)
            && let Some(&of) = layout.class_by_id.get(&id)
        {
            let targets = layout.targets_of(of);
            if !targets.is_empty() {
                let slots = self.push_masked(strong.iter().map(read).chain(targets.iter().copied()));
                // `twins` has the class whose fields come first.
                self.twins.push((of, class));
                let key = ShapeKey::new(of, Kind::Class, Form::Masked, 0);
                self.encoder.add(id, key, slots, 0, &layout.shapes);
                return Ok(());
            }
        }
        let place = self.encoder.ids.len() as u32;
        let (mut mask, mut slots) = (0, 0);
        if plan.form == Form::Fixed {
            for (slot, at) in strong.iter().enumerate() {
                let target = read(at);
                if target != 0 {
                    mask |= 1 << slot;
                    self.encoder.references.push(target);
                }
            }
        } else {
            slots = self.push_masked(strong.iter().map(read));
        }
        self.extras
            .weak
            .extend(weak.iter().map(read).filter(|&target| target != 0).map(|target| (place, target)));
        let key = ShapeKey::new(class, Kind::Instance, plan.form, mask);
        self.encoder.add(id, key, slots, 0, &layout.shapes);
        Ok(())
    }

    fn object_array(
        &mut self,
        layout: &Layout,
        id: u64,
        class_id: u64,
        len: u32,
        body: Body,
    ) -> io::Result<()> {
        let class = self.class_index(layout, class_id);
        if class == NONE {
            return Ok(());
        }
        // A cut off or repeated array takes back what it added.
        let admitted = self.admit(layout, id);
        if let Some(view) = layout.view.as_ref().filter(|_| len >= GIANT_ARRAY && admitted) {
            return self.giant_array(layout, view, (id, class, len), body);
        }
        let encoder = &mut self.encoder;
        let width = layout.id_size as usize;
        let read = body.chunks(IO_BUFFER_SIZE, |chunk| {
            Elements::read(chunk, width, &mut encoder.masks, &mut encoder.references);
            Ok(())
        });
        if read.is_err() || !admitted {
            encoder.take_back();
            return read;
        }
        let key = ShapeKey::new(class, Kind::ObjectArray, Form::Elements, 0);
        encoder.add(id, key, len, 0, &layout.shapes);
        Ok(())
    }

    /// Read an array of a great many objects on all workers, and give it a block of its own.
    fn giant_array(
        &mut self,
        layout: &Layout,
        view: &View,
        (id, class, len): (u64, u32, u32),
        body: Body,
    ) -> io::Result<()> {
        let (start, end) = (body.position(), body.position() + body.len());
        body.pass()?;
        self.close(layout);
        let step = GIANT_PART * u64::from(layout.id_size);
        let parts: Vec<(u64, u64)> =
            (start..end).step_by(step as usize).map(|start| (start, end.min(start + step))).collect();
        let parts = parallel::items_with(&parts, ReaderParts::default, |tools, &(start, end)| {
            let mut elements = Elements::default();
            let mut reader = Reader::open_with(view, (start, end), layout.id_size, std::mem::take(tools))?;
            while reader.position() < end {
                let some = (end - reader.position()).min(IO_BUFFER_SIZE as u64) as usize;
                let some = reader.read_bytes(some)?;
                Elements::read(some, layout.id_size as usize, &mut elements.mask, &mut elements.ids);
            }
            *tools = reader.into_parts();
            Ok(elements)
        });
        let mut parts = parts.into_iter().collect::<io::Result<Vec<Elements>>>()?;
        let key = ShapeKey::new(class, Kind::ObjectArray, Form::Elements, 0);
        // An array in itself has a target in its block, and one with the same few objects over and over takes
        // less room when each is a far target once: both are like any other.
        if parts.iter().any(|part| part.ids.contains(&id)) || has_repeats(&parts) {
            self.encoder.masks = parts.iter_mut().flat_map(|part| std::mem::take(&mut part.mask)).collect();
            self.encoder.references = parts.into_iter().flat_map(|part| part.ids).collect();
            self.encoder.add(id, key, len, 0, &layout.shapes);
            self.close(layout);
            return Ok(());
        }
        let span = Span::of(&[id]);
        let map = span.map(|span| (0, self.extras.maps.add(&[id], span)));
        let shape = lock(&layout.shapes).id(key);
        let (block, ids) = blocks::array_block((id, shape, len), span, parts, &mut self.extras.far_ids);
        self.push_part(Part { block, ids, map });
        Ok(())
    }

    fn primitive_array(&mut self, layout: &Layout, id: u64, ty: Ty, len: u32, body: Body) -> io::Result<()> {
        let class = layout.array_classes[ty as usize];
        if class == NONE {
            self.missed = true;
            return Ok(());
        }
        // Only arrays a report could group are hashed; the rest are too small or never a String's.
        let text = matches!(ty, Ty::Byte | Ty::Char);
        let hash = if text || u64::from(len) * u64::from(ty.size(8)) > duplicates::MAX_UNHASHED_BYTES {
            let string = layout.string_hashes && text && body.len() <= STRING_HASH_MAX_BYTES;
            Some(hash_array(string, ty, len, body)?)
        } else {
            body.pass()?;
            None
        };
        if !self.admit(layout, id) {
            return Ok(());
        }
        if let Some([string, content]) = hash {
            let hashes = &mut self.extras.hashes;
            hashes.places.push(self.encoder.ids.len() as u16);
            hashes.contents.push(content);
            if layout.string_hashes {
                hashes.strings.push(string);
            }
        }
        let key = ShapeKey::new(class, Kind::PrimitiveArray, Form::Data, 0);
        self.encoder.add(id, key, len, ty.size(8) as u8, &layout.shapes);
        Ok(())
    }
}

/// References of a giant array that are looked at to tell whether many lead to the same object.
const SAMPLED: usize = 1 << 12;

/// Whether many of the elements are the same few objects.
fn has_repeats(parts: &[Elements]) -> bool {
    let count: usize = parts.iter().map(|part| part.ids.len()).sum();
    let ids = parts.iter().flat_map(|part| part.ids.iter().step_by(count.div_ceil(SAMPLED).max(1)));
    let mut sample: Vec<u64> = ids.copied().collect();
    let sampled = sample.len();
    sample.sort_unstable();
    sample.dedup();
    (sampled - sample.len()) * 64 > sampled
}

/// What a builder has taken from its part of the file.
struct Taken {
    parts: Vec<(Part, Portion)>,
    extras: Extras,
    boxed: Vec<Values>,
    twins: Vec<(u32, u32)>,
    max_id: u64,
    missed: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A primitive array's hashes: the String one, zero when it is not taken, and the grouping one.
fn hash_array(string: bool, ty: Ty, len: u32, body: Body) -> io::Result<[u64; 2]> {
    let mut hash = ArrayHash::new(ty, len, &body);
    body.chunks(IO_BUFFER_SIZE, |chunk| {
        if string {
            hash.string(chunk);
        }
        hash.content(chunk);
        Ok(())
    })?;
    let [string_hash, content_hash] = hash.finish(len);
    Ok([if string { string_hash } else { 0 }, content_hash])
}

/// Where the objects of a dump start.
struct First {
    /// The time in the header of their segment, which all segments have.
    time: u32,
    /// The first object, and the end of its segment.
    object: u64,
    end: u64,
}

/// The heap segments of a stored dump, for the workers to read in runs: a run has those that start between
/// two places, which are as far apart for every run.
struct Runs<'a> {
    view: &'a View,
    layout: &'a Layout,
    progress: &'a Arc<Progress>,
    first: &'a First,
    step: u64,
    /// The segments, when they are known; else a worker looks for the first of its run.
    segments: Option<&'a [u64]>,
    /// Segments that go on past the end of their run, as the workers meet them.
    long: Mutex<Vec<(u64, u64)>>,
}

/// Class objects in a block of them: fewer than others have, so that several workers have something to do.
const CLASS_BLOCK: usize = 1 << 12;

/// About how many runs a dump is read in, and the least bytes of one. Most are of [`hprof::CHUNK_SIZE`].
const RUNS: u64 = 128;
const SHORTEST_RUN: u64 = if cfg!(test) { 64 } else { 1 << 21 };
/// What comes before the first object is about this share of a dump, or as much as the bounds say. It is read
/// at once.
const HEAD_SHARE: u64 = 48;
const LEAST_HEAD: u64 = 1 << 22;
const MOST_HEAD: u64 = 1 << 27;
/// Runs that were not read from the right place on, or not at all, before the segments are listed first.
const MOST_WRONG: usize = 8;

/// A run a worker read.
struct Run {
    /// The place it was to stop at.
    until: u64,
    /// Where its first segment starts, `None` if none does, and where the first of the next run does.
    start: Option<u64>,
    end: u64,
    /// `None` when something in it is not as it should be, or `others` in it were not known.
    parsed: Option<Parsed>,
    others: bool,
}

/// What came of a run.
struct Parsed {
    taken: Taken,
    roots: Vec<Root>,
    /// A class dump among the objects: its layout was not known in time.
    late: bool,
    walked: Walked,
}

/// Why the workers could not read the heap.
enum Unread {
    /// The segments, or the records among them, have to be known before.
    Unlisted,
    /// Something they cannot settle: it takes a walk in order, which names a corrupt record.
    Corrupt,
}

impl Runs<'_> {
    fn count(&self) -> usize {
        (self.view.len - self.first.object).div_ceil(self.step) as usize
    }

    /// Read the run `at`, from `start` on when that is known.
    fn read(&self, at: usize, start: Option<u64>, parts: &mut ReaderParts) -> io::Result<Run> {
        let from = self.first.object + at as u64 * self.step;
        let until = self.view.len.min(from + self.step);
        let none = Run { until, start: None, end: from, parsed: None, others: false };
        let start = if at == 0 { Some(from) } else { start.or_else(|| self.known_start(from)) };
        if start.is_some_and(|start| start >= until) {
            return Ok(none);
        }
        let ahead = (start.unwrap_or(from), until);
        let mut reader = Reader::open_with(self.view, ahead, self.layout.id_size, std::mem::take(parts))?;
        let start = match start {
            None => hprof::find_segment(&mut reader, self.view, until, self.first.time)?,
            start => start,
        };
        let Some(start) = start else {
            *parts = reader.into_parts();
            return Ok(none);
        };
        reader.progress = self.progress.counter(start);
        let builder = Builder::new(self.layout);
        let mut sink = RunSink { layout: self.layout, builder, roots: Vec::new(), late: false };
        let mut walked = Walked::default();
        let read = if at == 0 {
            hprof::segment(&mut reader, self.first.end, &mut sink, &mut walked)
        } else {
            Ok(())
        };
        let known = self.segments.is_some();
        let long = |start, end| lock(&self.long).push((start, end));
        let read =
            read.and_then(|()| hprof::segments(&mut reader, until, known, &mut sink, &mut walked, long));
        let whole = match read {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                hprof::cut_off(&mut walked, reader.position());
                true
            }
            read => read.is_ok(),
        };
        let (end, others) = (reader.position(), walked.others);
        *parts = reader.into_parts();
        let RunSink { builder, roots, late, .. } = sink;
        let parsed = whole.then(|| Parsed { taken: builder.finish(self.layout), roots, late, walked });
        Ok(Run { until, start: Some(start), end, parsed, others })
    }

    /// The first segment from `from` on, when that takes no search: they are all known, or a long one is on
    /// the way.
    fn known_start(&self, from: u64) -> Option<u64> {
        if let Some(segments) = self.segments {
            let next = segments.partition_point(|&start| start < from);
            return Some(segments.get(next).copied().unwrap_or(self.view.len));
        }
        lock(&self.long).iter().find(|&&(start, end)| start < from && from < end).map(|&(_, end)| end)
    }
}

/// The sink for one run of segments.
struct RunSink<'l> {
    layout: &'l Layout,
    builder: Builder,
    roots: Vec<Root>,
    late: bool,
}

impl Sink for RunSink<'_> {
    fn root(&mut self, root: Root) {
        self.roots.push(root);
    }

    fn class(&mut self, _class: &ClassDump) {
        self.late = true;
    }

    fn instance(&mut self, id: u64, class_id: u64, body: Body) -> io::Result<()> {
        self.builder.instance(self.layout, id, class_id, body)
    }

    fn object_array(&mut self, id: u64, class_id: u64, len: u32, body: Body) -> io::Result<()> {
        self.builder.object_array(self.layout, id, class_id, len, body)
    }

    fn primitive_array(&mut self, id: u64, ty: Ty, len: u32, body: Body) -> io::Result<()> {
        self.builder.primitive_array(self.layout, id, ty, len, body)
    }
}

/// How far an indexer takes the file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// Everything in one walk: the classes come before the objects that need them.
    Whole,
    /// Only the classes, roots and records: they come too late for the objects, which a second walk reads.
    Classes,
    /// Only the objects, with every class known.
    Objects,
}

/// Class dumps as the walk met them, the fields by the symbols of their names, in lists for all classes.
#[derive(Default)]
struct ClassDumps {
    list: Vec<Declared>,
    fields: Vec<(u64, Ty)>,
    statics: Vec<(u64, Ty, Value)>,
}

/// One of the [`ClassDumps`].
struct Declared {
    id: u64,
    super_id: u64,
    loader_id: u64,
    /// Where its fields and statics end.
    fields: usize,
    statics: usize,
}

/// Gives the names of fields their labels: one `value` whatever symbol ids the file used.
#[derive(Default)]
struct Interner {
    names: Names,
    /// Labels by symbol, and by a hash of the text.
    by_id: FastMap<u64, u32>,
    by_text: FastMap<u64, u32>,
}

impl Interner {
    /// The label for a field name symbol.
    fn label(&mut self, symbols: &Symbols, id: u64) -> u32 {
        if let Some(&label) = self.by_id.get(&id) {
            return label;
        }
        let label = match symbols.get(id) {
            Some(text) => self.label_of(&text),
            None => self.label_of(&format!("<0x{id:x}>")),
        };
        self.by_id.insert(id, label);
        label
    }

    fn label_of(&mut self, text: &str) -> u32 {
        let mut hasher = FastHash::default();
        hasher.write(text.as_bytes());
        let mut hash = hasher.finish();
        while let Some(&label) = self.by_text.get(&hash) {
            if self.names.get(label) == text {
                return label;
            }
            // Another text with the same hash: this one takes the next free place.
            hash = hash.wrapping_add(1);
        }
        let label = self.names.push(text);
        self.by_text.insert(hash, label);
        label
    }
}

/// Labels for fields and statics, and what they were found with: of the symbols only those of the stack
/// frames, as the class and field names are copied out.
struct Labelled {
    fields: Vec<u32>,
    statics: Vec<u32>,
    interner: Interner,
    symbols: Symbols,
}

/// A field of an instance that holds a reference.
struct Slot {
    /// Where it is in the instance's data.
    offset: u32,
    label: u32,
    /// The `referent` of a `java.lang.ref.Reference`: not an owning edge.
    weak: bool,
}

pub struct Indexer {
    id_size: u32,
    policy: ReferencePolicy,
    string_hashes: bool,
    pass: Pass,
    symbols: Symbols,
    /// The texts of the symbols stay where they were read.
    in_place: bool,
    classes: Classes,
    /// Classes without a name yet, and the symbols that are theirs: they are looked up all at once.
    unnamed: Vec<(u32, u64)>,
    class_by_id: FastMap<u64, u32>,
    class_by_serial: FastMap<u32, u32>,
    class_dumps: ClassDumps,
    /// Those applied to their classes, whose fields have no labels yet.
    unlabelled: ClassDumps,
    interner: Interner,
    /// Where the `referent` of a `java.lang.ref.Reference` is among the fields of all classes.
    referent: Option<usize>,
    roots: Vec<Root>,
    traces: HashMap<u32, dump::Trace>,
    frames: FastMap<u64, Frame>,
    prim_array_classes: [u32; BASIC_TYPE_SLOTS],
    last_class: (u64, u32),
    /// The layouts the objects are read with, from the first object on.
    layout: Option<Arc<Layout>>,
    /// Where the dump is, while the workers read the heap.
    view: Option<View>,
    /// Takes the objects of a walk in file order.
    builder: Option<Builder>,
    /// The objects need a class the file had not shown before them.
    late: bool,
    taken: Vec<Taken>,
    repeated: HashSet<u64>,
    seek_twins: bool,
}

/// What the index pass makes of a file.
pub struct Index {
    pub dump: Dump,
    pub graph: Graph,
    pub hashes: ArrayHashes,
}

/// The options that shape the index.
#[derive(Clone, Copy)]
pub struct Options {
    pub policy: ReferencePolicy,
    pub sizes: SizeMode,
    pub string_hashes: bool,
}

/// Index a dump from its reader, positioned after the header. `reopen` starts the file again, for a dump
/// whose classes come too late to read it in one walk.
pub fn index(
    name: &str,
    mut reader: Reader,
    header: Header,
    options: Options,
    progress: &Arc<Progress>,
    mut reopen: impl FnMut() -> Result<Reader>,
) -> Result<(Index, Reader)> {
    let id_size = header.id_size;
    let mut indexer = Indexer::new(id_size, options, Pass::Whole);
    let mut walked = indexer.read(&mut reader, progress)?;
    if indexer.late || indexer.taken.iter().any(|taken| taken.missed) {
        // Classes first, then the objects.
        let mut classes = Indexer::new(id_size, options, Pass::Classes);
        reader = reopen()?;
        hprof::walk(&mut reader, &mut classes, Heap::Walk)?;
        classes.pass = Pass::Objects;
        classes.freeze();
        reader = reopen()?;
        walked = classes.read(&mut reader, progress)?;
        indexer = classes;
    }
    loop {
        let assembled = indexer.assemble(options.sizes);
        let repeated = assembled.objects.repeated();
        let missed_twins = !indexer.seek_twins && indexer.misses_twins(&assembled);
        if repeated.is_empty() && !missed_twins {
            return indexer.finish(name, reader, header, walked, assembled);
        }
        // Only the first object of an id counts, in file order: walk the objects once more in that order.
        drop(assembled);
        indexer.repeated.extend(repeated);
        indexer.seek_twins |= missed_twins;
        indexer.pass = Pass::Objects;
        indexer.freeze();
        indexer.taken.clear();
        reader = reopen()?;
        walked = hprof::walk(&mut reader, &mut indexer, Heap::Walk)?;
        indexer.close();
    }
}

/// The blocks numbered, their far references still ids.
struct Assembled {
    objects: Objects,
    sizing: Sizing,
    /// By class: the object with its id, `NONE` when there is none yet.
    class_objects: Vec<u32>,
    /// By run of the file, and by block where in them its part is.
    extras: Vec<Extras>,
    portions: Vec<Portion>,
}

impl Indexer {
    fn new(id_size: u32, options: Options, pass: Pass) -> Indexer {
        Indexer {
            id_size,
            policy: options.policy,
            string_hashes: options.string_hashes,
            pass,
            symbols: Symbols::default(),
            in_place: false,
            classes: Classes::default(),
            unnamed: Vec::new(),
            class_by_id: FastMap::default(),
            class_by_serial: FastMap::default(),
            class_dumps: ClassDumps::default(),
            unlabelled: ClassDumps::default(),
            interner: Interner::default(),
            referent: None,
            roots: Vec::new(),
            traces: HashMap::new(),
            frames: FastMap::default(),
            prim_array_classes: [NONE; BASIC_TYPE_SLOTS],
            last_class: (0, NONE),
            layout: None,
            view: None,
            builder: None,
            late: false,
            taken: Vec::new(),
            repeated: HashSet::new(),
            seek_twins: false,
        }
    }

    /// Walk the file: a stored one split over the workers, any other in order.
    fn read(&mut self, reader: &mut Reader, progress: &Arc<Progress>) -> Result<Walked> {
        let (view, first_record) = (reader.view.clone(), reader.position());
        let Some(view) = view else {
            let walked = hprof::walk(reader, self, Heap::Walk)?;
            self.close();
            return Ok(walked);
        };
        let (id_size, pass) = (self.id_size, self.pass);
        let options =
            Options { policy: self.policy, sizes: SizeMode::Mat, string_hashes: self.string_hashes };
        let mut again = None;
        let mut heap = Heap::Before;
        loop {
            let reader = again.as_mut().unwrap_or(&mut *reader);
            match heap {
                Heap::Before => {
                    let share = (view.len / HEAD_SHARE).clamp(LEAST_HEAD, MOST_HEAD);
                    reader.keep_all(share as usize);
                    // A walk for the objects alone has its symbols already.
                    self.in_place = pass == Pass::Whole;
                }
                Heap::Walk => reader.read_ahead()?,
                // The way around the heap is made of steps too far to read ahead.
                Heap::Around => {}
            }
            let mut walked = hprof::walk(reader, self, heap)?;
            let first = match (heap, walked.segments.first()) {
                (Heap::Walk, _) | (_, None) => Ok(None),
                (heap, Some(&start)) => {
                    if heap == Heap::Before {
                        reader.go_back(start);
                    } else {
                        *reader = Reader::open_at(&view, start, id_size)?;
                    }
                    self.prelude(reader, heap, &mut walked)
                }
            };
            if heap == Heap::Before {
                let all = reader.take_all();
                if self.in_place {
                    self.symbols.set_text(all);
                }
            }
            let unread = match first {
                Ok(None) => None,
                Ok(Some(first)) => self.read_heap(&view, heap, &first, &mut walked, progress).err(),
                Err(why) => Some(why),
            };
            heap = match unread {
                None => {
                    self.close();
                    return Ok(walked);
                }
                Some(Unread::Unlisted) if heap == Heap::Before => Heap::Around,
                Some(_) => Heap::Walk,
            };
            if pass == Pass::Whole {
                *self = Indexer::new(id_size, options, pass);
            }
            self.taken.clear();
            let mut reader = Reader::open_at(&view, first_record, id_size)?;
            reader.progress = progress.counter(0);
            again = Some(reader);
        }
    }

    /// Hand over what the walk in file order built.
    fn close(&mut self) {
        if let (Some(layout), Some(builder)) = (&self.layout, self.builder.take()) {
            self.taken.push(builder.finish(layout));
        }
    }

    /// The class index for an id, minting a placeholder when the load record is missing (Android).
    fn class_index(&mut self, id: u64) -> u32 {
        if self.last_class.0 == id && self.last_class.1 != NONE {
            return self.last_class.1;
        }
        let idx = if let Some(&idx) = self.class_by_id.get(&id) {
            idx
        } else {
            let idx = self.classes.add(id);
            self.unnamed.push((idx, 0));
            self.class_by_id.insert(id, idx);
            idx
        };
        self.last_class = (id, idx);
        idx
    }

    fn primitive_array_class(&mut self, ty: Ty) -> u32 {
        let ty_idx = ty as usize;
        if self.prim_array_classes[ty_idx] == NONE {
            self.name_classes();
            let name = format!("{}[]", ty.name());
            let idx = self.class_or_new(&name);
            self.classes[idx as usize].element_type = Some(ty);
            self.prim_array_classes[ty_idx] = idx;
        }
        self.prim_array_classes[ty_idx]
    }

    /// The first class with this name, or a new one.
    fn class_or_new(&mut self, name: &str) -> u32 {
        self.classes.first_named(name).unwrap_or_else(|| {
            let class = self.classes.add(0);
            self.classes.set_name(class, name);
            class
        })
    }

    /// Give every class met so far its name.
    fn name_classes(&mut self) {
        let unnamed = std::mem::take(&mut self.unnamed);
        let (classes, symbols) = (&self.classes, &self.symbols);
        symbols.index();
        let named = parallel::some(unnamed.len(), |lo, hi| {
            // All names in one text, and where each ends.
            let (mut text, mut named) = (String::new(), Vec::with_capacity(hi - lo));
            for &(class, symbol) in &unnamed[lo..hi] {
                let (raw, start) = (symbols.get(symbol).unwrap_or_default(), text.len());
                if raw.is_empty() {
                    write!(text, "<class 0x{:x}>", classes[class as usize].id).expect("a String takes all");
                } else {
                    classes::push_pretty_name(&raw, &mut text);
                }
                named.push((class, text.len(), classes::array_element_type(&raw, &text[start..])));
            }
            (text, named)
        });
        for (text, named) in named {
            let mut start = 0;
            for (class, end, element_type) in named {
                self.classes.set_name(class, &text[start..end]);
                self.classes[class as usize].element_type = element_type;
                start = end;
            }
        }
    }

    /// Whether the field at this place among those of all classes has this name.
    fn is_field(&self, place: usize, name: &str) -> bool {
        match place.checked_sub(self.classes.field_count() - self.unlabelled.fields.len()) {
            Some(at) => self.symbols.get(self.unlabelled.fields[at].0).is_some_and(|text| text == name),
            None => self.interner.names.get(self.classes.field_at(place).name) == name,
        }
    }

    /// What finds the labels of the fields that have none yet, for [`Indexer::take_labels`]. It takes a
    /// while, and the objects can be read without.
    fn labelling(&mut self) -> impl FnOnce() -> Labelled + Send + use<> {
        let dumps = std::mem::take(&mut self.unlabelled);
        let (mut interner, symbols) = (std::mem::take(&mut self.interner), std::mem::take(&mut self.symbols));
        let of_frames = self.frames.values().flat_map(|frame| [frame.method_id, frame.source_id]);
        let of_frames: Vec<u64> = of_frames.collect();
        move || {
            let mut fields = Vec::with_capacity(dumps.fields.len());
            let mut statics = Vec::with_capacity(dumps.statics.len());
            for declared in dumps.list {
                let some = &dumps.fields[fields.len()..declared.fields];
                fields.extend(some.iter().map(|&(id, _)| interner.label(&symbols, id)));
                let some = &dumps.statics[statics.len()..declared.statics];
                statics.extend(some.iter().map(|&(id, ..)| interner.label(&symbols, id)));
            }
            Labelled { fields, statics, interner, symbols: symbols.only(of_frames) }
        }
    }

    fn take_labels(&mut self, labelled: Labelled) {
        self.classes.set_labels(&labelled.fields, &labelled.statics);
        (self.interner, self.symbols) = (labelled.interner, labelled.symbols);
    }

    fn label_fields(&mut self) {
        let labelled = self.labelling()();
        self.take_labels(labelled);
    }

    /// Fix the layouts once the class dumps before the first object are in (`HotSpot` writes them all
    /// first). A dump naming a class the file never loaded would mint placeholders out of their usual
    /// order, so then the objects wait for a second walk.
    fn freeze(&mut self) {
        let known = |id: u64| id == 0 || self.class_by_id.contains_key(&id);
        let settled = self.pass == Pass::Objects;
        if !settled
            && !self.class_dumps.list.iter().all(|declared| known(declared.id) && known(declared.super_id))
        {
            self.late = true;
            return;
        }
        self.resolve_class_dumps();
        let (mut plans, mut offsets, mut weak) =
            (Vec::with_capacity(self.classes.len()), Vec::new(), Vec::new());
        let (mut class_targets, mut target_ends) = (Vec::new(), Vec::with_capacity(self.classes.len()));
        for class in 0..self.classes.len() as u32 {
            let ref_kind = self.classes[class as usize].ref_kind;
            let strong = |slot: &Slot| !slot.weak || self.policy.keeps(ref_kind.unwrap_or(RefKind::Weak));
            let first = offsets.len();
            for slot in self.slots(class) {
                if strong(&slot) { &mut offsets } else { &mut weak }.push(slot.offset);
            }
            let count = offsets.len() - first;
            offsets.append(&mut weak);
            plans.push(Plan {
                first: first as u32,
                strong: count as u32,
                weak: (offsets.len() - first - count) as u32,
                boxed: None,
                form: if count <= FIXED_SLOTS { Form::Fixed } else { Form::Masked },
            });
            class_targets.extend(targets_of(&self.classes, class));
            target_ends.push(class_targets.len() as u32);
        }
        let is_value = |place| self.is_field(place, "value");
        for (class, _, offset, ty) in boxed_classes(&self.classes, self.id_size, is_value) {
            plans[class as usize].boxed = Some((offset, ty));
        }
        let mut array_classes = [NONE; BASIC_TYPE_SLOTS];
        for ty in ARRAY_TYPES {
            let name = format!("{}[]", ty.name());
            array_classes[ty as usize] = self.classes.first_named(&name).unwrap_or(NONE);
        }
        self.layout = Some(Arc::new(Layout {
            id_size: self.id_size,
            view: self.view.clone(),
            class_by_id: self.class_by_id.clone(),
            plans,
            offsets,
            array_classes,
            shapes: Mutex::default(),
            encoders: Mutex::default(),
            string_hashes: self.string_hashes,
            repeated: self.repeated.clone(),
            class_targets,
            target_ends,
            class_class: self.classes.first_named("java.lang.Class").unwrap_or(NONE),
            seek_twins: self.seek_twins,
        }));
    }

    /// The builder an object in file order goes to; none while only classes are wanted.
    fn builder(&mut self) -> Option<(&Layout, &mut Builder)> {
        if self.pass == Pass::Classes || self.late {
            return None;
        }
        if self.layout.is_none() {
            self.freeze();
        }
        let layout = &**self.layout.as_ref()?;
        Some((layout, self.builder.get_or_insert_with(|| Builder::new(layout))))
    }
}

impl Sink for Indexer {
    fn utf8(&mut self, id: u64, at: u64, text: &[u8]) {
        if self.pass != Pass::Objects {
            if self.in_place {
                self.symbols.place(id, at, text.len() as u32);
            } else {
                self.symbols.insert(id, text);
            }
        }
    }

    fn load_class(&mut self, serial: u32, id: u64, name_id: u64) {
        if self.pass == Pass::Objects {
            return;
        }
        // The objects before it were read without the class.
        self.late |= self.layout.is_some();
        let classes = &mut self.classes;
        let idx = *self.class_by_id.entry(id).or_insert_with(|| classes.add(id));
        self.unnamed.push((idx, name_id));
        self.class_by_serial.insert(serial, idx);
    }

    fn frame(&mut self, frame: Frame) {
        self.frames.insert(frame.id, frame);
    }

    fn trace(&mut self, serial: u32, _thread_serial: u32, frames: &[u64]) {
        self.traces.insert(serial, dump::Trace { frames: frames.to_vec() });
    }

    fn root(&mut self, root: Root) {
        if self.pass != Pass::Objects {
            self.roots.push(root);
        }
    }

    fn class(&mut self, class: &ClassDump) {
        if self.pass == Pass::Objects {
            return;
        }
        self.late |= self.layout.is_some();
        self.class_index(class.id);
        let ClassDumps { list, fields, statics } = &mut self.class_dumps;
        fields.extend(&class.fields);
        statics.extend(&class.statics);
        let &ClassDump { id, super_id, loader_id, .. } = class;
        list.push(Declared { id, super_id, loader_id, fields: fields.len(), statics: statics.len() });
    }

    fn instance(&mut self, id: u64, class_id: u64, body: Body) -> io::Result<()> {
        if self.pass == Pass::Classes {
            self.class_index(class_id);
        }
        self.builder().map_or(Ok(()), |(layout, builder)| builder.instance(layout, id, class_id, body))
    }

    fn object_array(&mut self, id: u64, class_id: u64, len: u32, body: Body) -> io::Result<()> {
        if self.pass == Pass::Classes {
            self.class_index(class_id);
        }
        self.builder()
            .map_or(Ok(()), |(layout, builder)| builder.object_array(layout, id, class_id, len, body))
    }

    fn primitive_array(&mut self, id: u64, ty: Ty, len: u32, body: Body) -> io::Result<()> {
        if self.pass == Pass::Classes {
            self.primitive_array_class(ty);
        }
        self.builder().map_or(Ok(()), |(layout, builder)| builder.primitive_array(layout, id, ty, len, body))
    }
}

impl Indexer {
    /// Read what comes before the first object of the heap, whose first segment the reader is at: the class
    /// dumps and roots, which fix the layouts. `None` when there is no object.
    fn prelude(
        &mut self,
        reader: &mut Reader,
        heap: Heap,
        walked: &mut Walked,
    ) -> std::result::Result<Option<First>, Unread> {
        let known = heap == Heap::Around;
        let found =
            hprof::time_at(reader).and_then(|time| Ok((time, hprof::prelude(reader, known, self, walked)?)));
        match found {
            Ok((time, first)) => Ok(first.map(|(object, end)| First { time, object, end })),
            Err(_) if walked.others => Err(Unread::Unlisted),
            Err(_) => Err(Unread::Corrupt),
        }
    }

    /// Read the heap segments on the workers, from the first object on.
    fn read_heap(
        &mut self,
        view: &View,
        heap: Heap,
        first: &First,
        walked: &mut Walked,
        progress: &Arc<Progress>,
    ) -> std::result::Result<(), Unread> {
        // Some of the heap was walked in place, or only the first object of an id counts.
        if !walked.chunks.is_empty() || !self.repeated.is_empty() {
            return Err(Unread::Corrupt);
        }
        let segments = std::mem::take(&mut walked.segments);
        self.view = Some(view.clone());
        if self.layout.is_none() {
            self.freeze();
        }
        let Some(layout) = self.layout.clone() else { return Ok(()) };
        if parallel::threads() == 1 {
            self.label_fields();
        }
        let labelling = self.labelling();
        let len = view.len - first.object;
        progress.begin("indexing objects", len);
        let runs = Runs {
            view,
            layout: &layout,
            progress,
            first,
            step: (len / RUNS).clamp(SHORTEST_RUN, hprof::CHUNK_SIZE),
            segments: (heap == Heap::Around).then_some(&segments[..]),
            long: Mutex::default(),
        };
        let (read, labelled) = thread::scope(|scope| {
            let labelled = scope.spawn(labelling);
            let read = self.read_runs(&runs, walked);
            (read, labelled.join().expect("worker panicked"))
        });
        self.take_labels(labelled);
        read
    }

    /// Read all runs, and take what is in them in file order. Each has to start where the one before ends: a
    /// worker may have taken something else for the header of a segment, or have found none.
    fn read_runs(&mut self, runs: &Runs, walked: &mut Walked) -> std::result::Result<(), Unread> {
        let order: Vec<usize> = (0..runs.count()).collect();
        let (mut at, mut wrong, mut parts) = (runs.first.object, 0, ReaderParts::default());
        let mut unread = Ok(());
        let mut take = |run: usize, read: io::Result<Run>| {
            let mut read = read.map_err(|_| Unread::Corrupt)?;
            if at >= read.until {
                return Ok(ControlFlow::Continue(()));
            }
            if read.start != Some(at) {
                wrong += 1;
                if wrong > MOST_WRONG && runs.segments.is_none() {
                    return Err(Unread::Unlisted);
                }
                read = runs.read(run, Some(at), &mut parts).map_err(|_| Unread::Corrupt)?;
            }
            if read.others {
                return Err(Unread::Unlisted);
            }
            at = read.end;
            let parsed = read.parsed.ok_or(Unread::Corrupt)?;
            let objects_only = self.pass == Pass::Objects;
            self.late |= parsed.late && !objects_only;
            if !objects_only {
                self.roots.extend(parsed.roots);
            }
            walked.truncated |= parsed.walked.truncated;
            walked.chunks.extend(parsed.walked.chunks);
            walked.pieces.extend(parsed.walked.pieces);
            self.taken.push(parsed.taken);
            Ok(if self.late { ControlFlow::Break(()) } else { ControlFlow::Continue(()) })
        };
        // All that is read stays, so the workers may go ahead while one has a long record.
        parallel::ordered(
            &order,
            order.len(),
            ReaderParts::default,
            |parts, &run| (run, runs.read(run, None, parts)),
            |(run, read)| match take(run, read) {
                Ok(flow) => flow.is_continue(),
                Err(why) => {
                    unread = Err(why);
                    false
                }
            },
        );
        unread
    }

    /// Number the objects and size the classes.
    fn assemble(&mut self, mode: SizeMode) -> Assembled {
        self.resolve_class_dumps();
        self.label_fields();
        let max_id = self.taken.iter().map(|taken| taken.max_id).max().unwrap_or(0);
        // Sizes depend on the address range.
        let sizing = Sizing::resolve(mode, self.id_size, max_id);
        size_classes(&mut self.classes, self.id_size, &sizing);
        let keys = self.layout.take().map(|layout| std::mem::take(&mut lock(&layout.shapes).keys));
        let twins: FastMap<u32, u32> =
            self.taken.iter().flat_map(|taken| taken.twins.iter().copied()).collect();
        let instance_of = |of: u32| twins[&of];
        let shapes =
            Shapes::new(&keys.unwrap_or_default(), &self.classes, instance_of, sizing, |key, labels| {
                match key.kind {
                    Kind::Instance => labels.extend(self.strong_labels(key.class)),
                    // A class object dumped as an instance: its own fields, then what `class_targets` has.
                    Kind::Class => {
                        let fields = self.strong_labels(instance_of(key.class));
                        labels.extend(fields.chain(static_labels(&self.classes, key.class)).chain([LOADER]));
                    }
                    Kind::ObjectArray | Kind::PrimitiveArray => {}
                }
            });
        let (mut parts, mut portions, mut extras, mut maps) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (run, taken) in self.taken.iter_mut().enumerate() {
            for (mut part, portion) in std::mem::take(&mut taken.parts) {
                part.map = part.map.map(|(_, map)| (run, map));
                parts.push(part);
                portions.push(Portion { run, ..portion });
            }
            maps.push(std::mem::take(&mut taken.extras.maps));
            extras.push(std::mem::take(&mut taken.extras));
        }
        let (objects, order) = Objects::new(parts, maps, shapes);
        let portions = order.into_iter().map(|at| portions[at].clone()).collect();
        let classes = &self.classes;
        let class_objects = parallel::some(classes.len(), |lo, hi| {
            let object = |class: &Class| if class.dumped { objects.lookup(class.id) } else { None };
            classes[lo..hi].iter().map(|class| object(class).unwrap_or(NONE)).collect::<Vec<u32>>()
        });
        Assembled { objects, sizing, class_objects: class_objects.concat(), extras, portions }
    }

    /// Whether some class object is among the objects without the statics and loader it should have.
    fn misses_twins(&self, assembled: &Assembled) -> bool {
        let known = self.taken.iter().map(|taken| taken.twins.len()).sum::<usize>();
        assembled.class_objects.iter().filter(|&&object| object != NONE).count() > known
    }

    /// The fields that hold references in an instance of `class`, its own first, then up the chain.
    fn slots(&self, class: u32) -> impl Iterator<Item = Slot> + '_ {
        self.classes.layout(self.id_size, class).filter_map(move |(place, offset)| {
            let field = self.classes.field_at(place);
            let weak = self.referent == Some(place);
            (field.ty == Ty::Object).then_some(Slot { offset, label: field.name, weak })
        })
    }

    /// The labels of a class's slots that the graph has edges for.
    fn strong_labels(&self, class: u32) -> impl Iterator<Item = u32> + '_ {
        let kept = self.policy.keeps(self.classes[class as usize].ref_kind.unwrap_or(RefKind::Weak));
        self.slots(class).filter(move |slot| kept || !slot.weak).map(|slot| slot.label)
    }

    /// Apply the class dumps read so far to their classes. Their fields get no labels yet.
    fn resolve_class_dumps(&mut self) {
        if !self.unlabelled.list.is_empty() {
            self.label_fields();
        }
        let dumps = std::mem::take(&mut self.class_dumps);
        let (mut field, mut fixed) = (0, 0);
        for declared in &dumps.list {
            let class = self.class_index(declared.id);
            let superclass = if declared.super_id == 0 { NONE } else { self.class_index(declared.super_id) };
            let own = &mut self.classes[class as usize];
            (own.superclass, own.loader, own.dumped) = (superclass, declared.loader_id, true);
            let fields = dumps.fields[field..declared.fields].iter();
            self.classes.set_fields(class, fields.map(|&(_, ty)| Field { name: NONE, ty }));
            let statics = dumps.statics[fixed..declared.statics].iter();
            self.classes.set_statics(class, statics.map(|&(_, ty, value)| Static::new(NONE, ty, value)));
            (field, fixed) = (declared.fields, declared.statics);
        }
        self.unlabelled = dumps;
        self.name_classes();
        mark_reference_kinds(&mut self.classes);
        self.referent = self.classes.first_named("java.lang.ref.Reference").and_then(|reference| {
            self.classes.field_places(reference).find(|&place| self.is_field(place, "referent"))
        });
    }

    /// Add the class objects, resolve every reference, and look up the roots.
    fn finish(
        mut self,
        name: &str,
        reader: Reader,
        header: Header,
        walked: Walked,
        assembled: Assembled,
    ) -> Result<(Index, Reader)> {
        let (value_label, name_label) = (self.interner.label_of("value"), self.interner.label_of("name"));
        let mut names = std::mem::take(&mut self.interner).names;
        names.shrink();
        let Assembled { mut objects, sizing, mut class_objects, mut extras, mut portions } = assembled;
        let class_class = self.class_or_new("java.lang.Class");
        self.classes.shrink();
        class_objects.resize(self.classes.len(), NONE);
        self.push_class_objects(&mut objects, class_class, &mut class_objects, &mut extras, &mut portions);

        // u32 indices keep NONE free and the graph root one past the objects; labels stay below LOADER.
        let counts = [
            ("objects", objects.len(), NONE as usize - 1),
            ("classes", self.classes.len(), classes::MAX_CLASSES - 1),
            ("field names", names.len(), LOADER as usize),
            ("object shapes", objects.shapes().len(), super::blocks::MAX_SHAPES),
        ];
        for (what, count, limit) in counts {
            if count > limit {
                return Err(Error::Dump(format!("too many {what} for midden ({count}, limit {limit})")));
            }
        }
        let mut resolved = resolve(&mut objects, &extras, &portions);
        objects.drop_maps();
        let hashes = ArrayHashes::new(
            extras.into_iter().map(|extras| extras.hashes).collect(),
            portions.into_iter().map(|portion| (portion.run, portion.hashes)).collect(),
        );
        // A loader the dump lacks is no dangling reference, whoever has it.
        for &(of, _) in self.taken.iter().flat_map(|taken| &taken.twins) {
            let loader = self.classes[of as usize].loader;
            resolved.dangling -= u64::from(loader != 0 && objects.lookup(loader).is_none());
        }
        objects.find_oversized();
        let boxed = boxed::add_up(
            std::mem::take(&mut self.taken).into_iter().flat_map(|taken| taken.boxed).collect(),
        );
        let string_class = self.classes.first_named("java.lang.String").unwrap_or(NONE);
        let mut dump = Dump {
            path: name.to_string(),
            file_size: reader.file_size,
            gzip: reader.gzip,
            member: reader.member.clone(),
            header,
            truncated: walked.truncated,
            sizing,
            chunks: walked.chunks,
            pieces: walked.pieces,
            names,
            symbols: self.symbols,
            classes: self.classes,
            class_objects,
            objects,
            boxed,
            roots: Vec::new(),
            dangling_roots: 0,
            marked_unreachable: 0,
            threads: Vec::new(),
            traces: self.traces,
            frames: self.frames,
            class_by_serial: self.class_by_serial,
            class_class,
            string_class,
            value_label,
            name_label,
        };
        resolve_roots(&mut dump, self.roots);
        let graph = Graph::new(&dump, resolved.weak, resolved.dangling);
        Ok((Index { dump, graph, hashes }, reader))
    }

    /// Put the class objects in blocks of their own after the rest: statics are edges, and sticky-class
    /// roots point at them. One whose id another object has is that object. Fills up `class_objects`.
    fn push_class_objects(
        &self,
        objects: &mut Objects,
        class_class: u32,
        class_objects: &mut [u32],
        extras: &mut Vec<Extras>,
        portions: &mut Vec<Portion>,
    ) {
        let classes = &self.classes;
        let new = (0u32..).zip(classes.iter()).zip(&*class_objects);
        let mut new: Vec<(u64, u32)> = new
            .filter(|&((_, class), &object)| class.dumped && object == NONE)
            .map(|((idx, class), _)| (class.id, idx))
            .collect();
        new.sort_unstable();
        // Every class object is a shape of its own: its statics' labels, then the loader's.
        let first_shape = objects.shapes().len() as u32;
        for (object, &(_, idx)) in (objects.len() as u32..).zip(&new) {
            class_objects[idx as usize] = object;
            let labels = static_labels(classes, idx).chain([LOADER]);
            let statics = classes.statics(idx).iter().map(|field| field.ty);
            objects.shapes_mut().push_class_object(class_class, statics, labels);
        }
        let is_object =
            |id: u64| new.binary_search_by_key(&id, |&(id, _)| id).is_ok() || objects.lookup(id).is_some();
        let table = Mutex::default();
        let some: Vec<(u32, &[(u64, u32)])> =
            (first_shape..).step_by(CLASS_BLOCK).zip(new.chunks(CLASS_BLOCK)).collect();
        let encoded = parallel::items(&some, |&(first_shape, some)| {
            let (mut encoder, mut own, mut targets) = (Encoder::new(), Extras::default(), Vec::new());
            let mut known = (0, false);
            for (shape, &(id, idx)) in (first_shape..).zip(some) {
                targets.clear();
                targets.extend(targets_of(classes, idx));
                // A loader the dump lacks is no edge, and no dangling one.
                let loader = targets.last_mut().expect("the loader");
                if known.0 != *loader {
                    known = (*loader, is_object(*loader));
                }
                *loader = if known.1 { *loader } else { 0 };
                for eight in targets.chunks(8) {
                    let mask = (0..).zip(eight).fold(0, |mask, (slot, &id)| mask | u8::from(id != 0) << slot);
                    encoder.masks.push(mask);
                }
                encoder.references.extend(targets.iter().copied().filter(|&id| id != 0));
                encoder.add_shaped(id, shape, targets.len() as u32);
            }
            let ids_of: Vec<u64> = some.iter().map(|&(id, _)| id).collect();
            let span = Span::of(&ids_of);
            let (block, ids) = encoder.finish(span, &table, &mut own.far_ids);
            let map = span.map(|span| (0, own.maps.add(&ids_of, span)));
            (Part { block, ids, map }, own)
        });
        for (part, mut own) in encoded {
            portions.push(Portion { run: extras.len(), ..own.next_portion(None) });
            objects.push_class_block(part, std::mem::take(&mut own.maps));
            extras.push(own);
        }
    }
}

/// A class's statics that hold references, in order.
fn reference_statics(classes: &Classes, class: u32) -> impl Iterator<Item = &Static> {
    classes.statics(class).iter().filter(|field| field.ty == Ty::Object)
}

fn static_labels(classes: &Classes, class: u32) -> impl Iterator<Item = u32> + '_ {
    reference_statics(classes, class).map(|field| field.name)
}

/// The ids a class's object references: its statics', then its loader's. Nothing for a class with no dump.
fn targets_of(classes: &Classes, class: u32) -> impl Iterator<Item = u64> + '_ {
    let &Class { dumped, loader, .. } = &classes[class as usize];
    let statics = reference_statics(classes, class).map(|field| field.value().bits());
    statics.chain([loader]).filter(move |_| dumped)
}

/// What resolving the references found besides their targets.
struct Resolved {
    /// Referents left out of the graph, by reference.
    weak: Vec<(u32, u32)>,
    /// References to ids the dump does not contain.
    dangling: u64,
}

/// Turn every block's far ids into objects, and the weak referents' too.
fn resolve(objects: &mut Objects, extras: &[Extras], portions: &[Portion]) -> Resolved {
    let (blocks, finder, shapes) = objects.resolver();
    let work: Vec<_> = blocks.iter_mut().zip(portions).map(Mutex::new).collect();
    let parts = parallel::items_with(&work, Decoded::default, |decoded, work| {
        let (block, Portion { run, far_ids, weak, .. }) = &mut *lock(work);
        let (far_ids, weak) = (&extras[*run].far_ids[far_ids.clone()], &extras[*run].weak[weak.clone()]);
        block.resolve(shapes, far_ids, |id| finder.lookup(id), decoded);
        // References to missing ids are counted and left out.
        let mut dangling = u64::from(block.gone());
        let mut referents = Vec::with_capacity(weak.len());
        for &(place, id) in weak {
            match finder.lookup(id) {
                Some(referent) => referents.push((block.first + place, referent)),
                None => dangling += 1,
            }
        }
        (referents, dangling)
    });
    let mut resolved = Resolved { weak: Vec::new(), dangling: 0 };
    for (referents, dangling) in parts {
        resolved.weak.extend(referents);
        resolved.dangling += dangling;
    }
    resolved
}

/// Resolve the roots against the object table and list each thread once.
fn resolve_roots(dump: &mut Dump, roots: Vec<Root>) {
    for root in roots {
        if root.kind == RootKind::Unreachable {
            dump.marked_unreachable += 1;
            continue;
        }
        match dump.lookup(root.id) {
            Some(idx) => dump.roots.push((idx, root)),
            None => dump.dangling_roots += 1,
        }
    }
    let mut seen_threads = HashSet::new();
    for &(object, root) in &dump.roots {
        if root.kind == RootKind::ThreadObject && seen_threads.insert(root.thread_serial) {
            let (serial, trace_serial) = (root.thread_serial, root.trace_serial);
            dump.threads.push(dump::Thread { object, serial, trace_serial });
        }
    }
    dump.threads.sort_by_key(|thread| thread.serial);
}

/// The shallow size of every class's instances.
fn size_classes(classes: &mut Classes, id_size: u32, sizing: &Sizing) {
    let sizes = parallel::some(classes.len(), |lo, hi| {
        let size = |class| {
            let fields =
                classes.field_layout(id_size, class).map(|(_, ty, _)| u64::from(sizing.field_size(ty)));
            sizing.instance_size(fields.sum())
        };
        (lo as u32..hi as u32).map(size).collect::<Vec<u32>>()
    });
    for (class, size) in classes.iter_mut().zip(sizes.into_iter().flatten()) {
        class.shallow = size;
    }
}

/// Tag every `Reference` subclass with its family.
fn mark_reference_kinds(classes: &mut Classes) {
    let bases: Vec<(u32, RefKind)> = RefKind::ALL
        .iter()
        .filter_map(|&kind| classes.first_named(kind.class_name()).map(|i| (i, kind)))
        .collect();
    let reference = classes.first_named("java.lang.ref.Reference");
    if bases.is_empty() && reference.is_none() {
        return;
    }
    for i in 0..classes.len() {
        let mut current = i as u32;
        let mut kind = None;
        for _ in 0..MAX_CLASS_DEPTH {
            if current == NONE {
                break;
            }
            if let Some(&(_, base_kind)) = bases.iter().find(|(base, _)| *base == current) {
                kind = Some(base_kind);
                break;
            }
            if Some(current) == reference && current != i as u32 {
                kind = Some(RefKind::Weak);
                break;
            }
            current = classes[current as usize].superclass;
        }
        classes[i].ref_kind = kind;
    }
}
