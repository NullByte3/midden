//! The classes of the dump: their names, fields, statics and sizes.

use std::io;
use std::ops::{Deref, DerefMut, Range};

use super::cache::{Reader, Writer, pair, split};
use super::dump::NONE;
use super::hprof::{Ty, Value};

/// Class indices kept free for flags and `NONE`.
pub const MAX_CLASSES: usize = 1 << 30;

/// Superclass walks stop at this depth, so a cycle in a corrupt dump cannot loop.
pub const MAX_CLASS_DEPTH: usize = 64;

/// A declared instance field, by its interned name.
#[derive(Clone, Copy)]
pub struct Field {
    pub name: u32,
    pub ty: Ty,
}

pub struct Static {
    bits: u64,
    pub name: u32,
    pub ty: Ty,
}

impl Static {
    pub fn new(name: u32, ty: Ty, value: Value) -> Static {
        Static { bits: value.bits(), name, ty }
    }

    pub fn value(&self) -> Value {
        Value::from_bits(self.ty, self.bits)
    }
}

/// The `java.lang.ref.Reference` family a class belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RefKind {
    Soft,
    Weak,
    Phantom,
    Final,
}

impl RefKind {
    pub const ALL: [RefKind; 4] = [RefKind::Soft, RefKind::Weak, RefKind::Phantom, RefKind::Final];

    pub fn label(self) -> &'static str {
        match self {
            RefKind::Soft => "soft",
            RefKind::Weak => "weak",
            RefKind::Phantom => "phantom",
            RefKind::Final => "final",
        }
    }

    pub fn class_name(self) -> &'static str {
        match self {
            RefKind::Soft => "java.lang.ref.SoftReference",
            RefKind::Weak => "java.lang.ref.WeakReference",
            RefKind::Phantom => "java.lang.ref.PhantomReference",
            RefKind::Final => "java.lang.ref.FinalReference",
        }
    }
}

#[derive(Default)]
pub struct Class {
    pub id: u64,
    pub loader: u64,
    pub superclass: u32,
    /// Shallow size of one instance; arrays are sized per object.
    pub shallow: u32,
    name: Share,
    fields: Share,
    statics: Share,
    /// Element type of an array class.
    pub element_type: Option<Ty>,
    /// Had a class dump record, so its layout is known.
    pub dumped: bool,
    /// Set on `java.lang.ref.Reference` subclasses.
    pub ref_kind: Option<RefKind>,
}

/// Interned field names, by label.
#[derive(Default)]
pub struct Names {
    text: String,
    /// Where each ends.
    ends: Vec<u32>,
}

impl Names {
    pub fn get(&self, label: u32) -> &str {
        let label = label as usize;
        let start = if label == 0 { 0 } else { self.ends[label - 1] };
        &self.text[start as usize..self.ends[label] as usize]
    }

    pub fn push(&mut self, name: &str) -> u32 {
        self.text.push_str(name);
        self.ends.push(u32::try_from(self.text.len()).expect("less than 4 GB of field names"));
        self.ends.len() as u32 - 1
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn find(&self, name: &str) -> Option<u32> {
        (0..self.len() as u32).find(|&label| self.get(label) == name)
    }

    pub fn shrink(&mut self) {
        self.text.shrink_to_fit();
        self.ends.shrink_to_fit();
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        out.text(&self.text)?;
        out.list(&self.ends)
    }

    pub fn read(input: &mut Reader) -> io::Result<Names> {
        Ok(Names { text: input.text()?, ends: input.list()? })
    }
}

/// One class's part of a list that all of them share.
#[derive(Clone, Copy, Default)]
struct Share {
    start: u32,
    end: u32,
}

impl Share {
    /// Add to the list what `extend` does.
    fn add<L>(list: &mut L, len: impl Fn(&L) -> usize, extend: impl FnOnce(&mut L)) -> Share {
        let start = len(list) as u32;
        extend(list);
        Share { start, end: u32::try_from(len(list)).expect("less than 4 GB of class data") }
    }

    fn of(self) -> Range<usize> {
        self.start as usize..self.end as usize
    }
}

/// Written for a class that is no Reference.
const NO_KIND: u8 = u8::MAX;

/// All classes, by index. What a class has several of is in lists for all of them: there can be a hundred
/// thousand classes, each with little.
#[derive(Default)]
pub struct Classes {
    list: Vec<Class>,
    names: String,
    fields: Vec<Field>,
    statics: Vec<Static>,
}

impl Deref for Classes {
    type Target = [Class];

    fn deref(&self) -> &[Class] {
        &self.list
    }
}

impl DerefMut for Classes {
    fn deref_mut(&mut self) -> &mut [Class] {
        &mut self.list
    }
}

impl Classes {
    /// Add a class of which nothing is known yet beyond its id; its index.
    pub fn add(&mut self, id: u64) -> u32 {
        self.list.push(Class { id, superclass: NONE, ..Class::default() });
        self.list.len() as u32 - 1
    }

    pub fn set_name(&mut self, class: u32, name: &str) {
        self.list[class as usize].name =
            Share::add(&mut self.names, String::len, |names| names.push_str(name));
    }

    /// Give the last fields and statics that were added these labels.
    pub fn set_labels(&mut self, fields: &[u32], statics: &[u32]) {
        let (labelled, fixed) = (self.fields.len() - fields.len(), self.statics.len() - statics.len());
        self.fields[labelled..].iter_mut().zip(fields).for_each(|(field, &label)| field.name = label);
        self.statics[fixed..].iter_mut().zip(statics).for_each(|(field, &label)| field.name = label);
    }

    /// The instance fields the class itself declares, in layout order.
    pub fn set_fields(&mut self, class: u32, fields: impl Iterator<Item = Field>) {
        self.list[class as usize].fields = Share::add(&mut self.fields, Vec::len, |all| all.extend(fields));
    }

    pub fn set_statics(&mut self, class: u32, statics: impl Iterator<Item = Static>) {
        self.list[class as usize].statics =
            Share::add(&mut self.statics, Vec::len, |all| all.extend(statics));
    }

    pub fn shrink(&mut self) {
        self.list.shrink_to_fit();
        self.names.shrink_to_fit();
        self.fields.shrink_to_fit();
        self.statics.shrink_to_fit();
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        out.rows(self.list.iter().map(|class| {
            let &Class {
                id,
                loader,
                superclass,
                shallow,
                name,
                fields,
                statics,
                element_type,
                dumped,
                ref_kind,
            } = class;
            let kind = ref_kind.map_or(NO_KIND, |kind| kind as u8);
            let bytes = u32::from_ne_bytes([element_type.map_or(0, Ty::tag), u8::from(dumped), kind, 0]);
            let share = |share: Share| pair(share.start, share.end);
            [
                id,
                loader,
                pair(superclass, shallow),
                share(name),
                share(fields),
                share(statics),
                u64::from(bytes),
            ]
        }))?;
        out.text(&self.names)?;
        out.rows(self.fields.iter().map(|field| [pair(field.name, u32::from(field.ty.tag()))]))?;
        out.rows(self.statics.iter().map(|field| [field.bits, pair(field.name, u32::from(field.ty.tag()))]))
    }

    pub fn read(input: &mut Reader) -> io::Result<Classes> {
        let share = |share| {
            let (start, end) = split(share);
            Share { start, end }
        };
        let list = input.rows()?.into_iter().map(|[id, loader, sizes, name, fields, statics, bytes]| {
            let (superclass, shallow) = split(sizes);
            let [ty, dumped, kind, _] = (bytes as u32).to_ne_bytes();
            Class {
                id,
                loader,
                superclass,
                shallow,
                name: share(name),
                fields: share(fields),
                statics: share(statics),
                element_type: Ty::from_tag(ty),
                dumped: dumped != 0,
                ref_kind: RefKind::ALL.get(usize::from(kind)).copied(),
            }
        });
        let list = list.collect();
        let field = |field| {
            let (name, ty) = split(field);
            Ok(Field { name, ty: Ty::from_tag(ty as u8).ok_or(io::ErrorKind::InvalidData)? })
        };
        let names = input.text()?;
        let fields = input.rows()?.into_iter().map(|[own]| field(own)).collect::<io::Result<_>>()?;
        let fixed = |[bits, own]: [u64; 2]| field(own).map(|Field { name, ty }| Static { bits, name, ty });
        let statics = input.rows()?.into_iter().map(fixed).collect::<io::Result<_>>()?;
        Ok(Classes { list, names, fields, statics })
    }

    pub fn name(&self, class: u32) -> &str {
        &self.names[self[class as usize].name.of()]
    }

    /// The instance fields the class itself declares, in layout order.
    pub fn fields(&self, class: u32) -> &[Field] {
        &self.fields[self[class as usize].fields.of()]
    }

    /// Where those are in the list of all, which [`Classes::field_at`] reads.
    pub fn field_places(&self, class: u32) -> Range<usize> {
        self[class as usize].fields.of()
    }

    pub fn field_at(&self, place: usize) -> &Field {
        &self.fields[place]
    }

    pub fn field_count(&self) -> usize {
        self.fields.len()
    }

    pub fn statics(&self, class: u32) -> &[Static] {
        &self.statics[self[class as usize].statics.of()]
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.list.iter().map(|class| &self.names[class.name.of()])
    }

    /// The first class with this name.
    pub fn first_named(&self, name: &str) -> Option<u32> {
        self.names().position(|own| own == name).map(|class| class as u32)
    }

    /// The class with exactly this name that has a layout, else any with the name.
    pub fn named(&self, name: &str) -> Option<u32> {
        let mut classes = (0u32..).zip(&self.list).zip(self.names()).filter(|&(_, own)| own == name);
        let ((first, class), _) = classes.next()?;
        if class.dumped {
            return Some(first);
        }
        Some(classes.find(|((_, class), _)| class.dumped).map_or(first, |((dumped, _), _)| dumped))
    }

    /// A class and its superclasses, nearest first.
    pub fn ancestry(&self, class: u32) -> impl Iterator<Item = u32> + '_ {
        let known = |class: u32| (class != NONE).then_some(class);
        std::iter::successors(known(class), move |&current| known(self[current as usize].superclass))
            .take(MAX_CLASS_DEPTH)
    }

    /// The fields of an instance of `class`, its own first, then up the chain: where each is in the list of
    /// all, and its offset.
    pub fn layout(&self, id_size: u32, class: u32) -> impl Iterator<Item = (usize, u32)> + '_ {
        self.ancestry(class).flat_map(|ancestor| self.field_places(ancestor)).scan(0u32, move |end, place| {
            let offset = *end;
            *end += self.fields[place].ty.size(id_size);
            Some((place, offset))
        })
    }

    /// Instance field layout for `class`: `(name, type, offset)` up the chain, own fields first.
    pub fn field_layout(&self, id_size: u32, class: u32) -> impl Iterator<Item = (u32, Ty, u32)> + '_ {
        self.layout(id_size, class)
            .map(|(place, offset)| (self.fields[place].name, self.fields[place].ty, offset))
    }

    /// Offset and type of the first instance field of `class` that `wanted` accepts by its place.
    pub fn field_offset(
        &self,
        id_size: u32,
        class: u32,
        wanted: impl Fn(usize) -> bool,
    ) -> Option<(u32, Ty)> {
        let (place, offset) = self.layout(id_size, class).find(|&(place, _)| wanted(place))?;
        Some((offset, self.fields[place].ty))
    }
}

/// Add `java/util/Map$Entry`, `[I` or `[Ljava/lang/String;` to `out` as source spells them.
pub fn push_pretty_name(raw: &str, out: &mut String) {
    let base = raw.trim_start_matches('[');
    let dims = raw.len() - base.len();
    let mut push_dotted = |name: &str| {
        for (nth, part) in name.split('/').enumerate() {
            out.push_str(if nth == 0 { "" } else { "." });
            out.push_str(part);
        }
    };
    match (dims, base.as_bytes().first().copied()) {
        (0, _) => push_dotted(raw),
        (_, Some(b'L')) => push_dotted(base[1..].trim_end_matches(';')),
        (_, first) => out.push_str(first.and_then(Ty::from_descriptor).map_or("?", Ty::name)),
    }
    (0..dims).for_each(|_| out.push_str("[]"));
}

/// The element type an array class holds, from either name form.
pub fn array_element_type(raw: &str, pretty: &str) -> Option<Ty> {
    if let Some(rest) = raw.strip_prefix('[') {
        return Some(match rest.as_bytes().first() {
            Some(b'[' | b'L') => Ty::Object,
            Some(&descriptor) => Ty::from_descriptor(descriptor)?,
            None => return None,
        });
    }
    let base = pretty.strip_suffix("[]")?;
    if base.ends_with("[]") {
        return Some(Ty::Object);
    }
    Some(
        [Ty::Bool, Ty::Char, Ty::Float, Ty::Double, Ty::Byte, Ty::Short, Ty::Int, Ty::Long]
            .into_iter()
            .find(|ty| ty.name() == base)
            .unwrap_or(Ty::Object),
    )
}

/// The package part of a class name; arrays and default-package classes give "".
pub fn package_of(name: &str) -> &str {
    let base = name.trim_end_matches("[]");
    base.rfind('.').map_or("", |i| &base[..i])
}
