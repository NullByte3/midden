//! The heap's objects and references in blocks of up to 65,534 objects, in the order the file has them.
//! A block keeps a byte per object for its shape (the class, which references are set, and which one is the
//! object right after), and a byte per reference: near the object, or one of the block's repeated targets, or
//! a code for a longer one. About four bytes an object in all, read in one sweep or an object at a time.

use std::cmp::Reverse;
use std::hash::{Hash, Hasher};
use std::io;
use std::sync::{Mutex, PoisonError};

use super::cache::{Reader, Writer, one_of, pair, split};
use super::classes::Class;
use super::dump::{FastMap, Kind};
use super::graph::ARRAY_ELEMENT;
use super::hash::GOLDEN_RATIO;
use super::hprof::{Ty, be_uint};
use super::ids::{ArrayLayout, Extent, Ids, Span};
use super::objects::ByClass;
use super::parallel;
use super::sizes::Sizing;
use zerocopy::{FromBytes, FromZeros, IntoBytes};

/// Objects per block at most: a place in a block fits two bytes, with two values to spare.
pub const BLOCK_LEN: usize = (1 << 16) - 2;
/// Objects per entry of the index that finds one object's bytes.
pub const GROUP_LEN: usize = 64;

/// Shape codes a block has: the last stands for a shape written out with the object.
const SHAPE_CODES: usize = 255;
const ESCAPE: u8 = SHAPE_CODES as u8;
/// Bytes of a shape written out, and so the most shapes there can be.
const ESCAPED_LEN: usize = 3;
pub const MAX_SHAPES: usize = 1 << (8 * ESCAPED_LEN);

// A reference is one byte, from `LOCAL` on with a payload among the extra bytes.
/// Below this: a place near the object, from `NEAR_BEFORE` before it.
const NEAR_CODES: u8 = 0x80;
const NEAR_BEFORE: u32 = 40;
/// From here: one of the block's first repeated far targets.
const REPEAT: u8 = NEAR_CODES;
/// The next far target not used before.
const NEW: u8 = 0xef;
/// From here, with a byte: a place up to `LOCAL_BEFORE` before the object, or as far after.
const LOCAL: u8 = 0xf0;
const LOCAL_BEFORE: u32 = 1024;
/// From here, with a byte: one of the next repeated far targets.
const REPEAT_MORE: u8 = 0xf8;
/// With two bytes: a place in the block.
const PLACE: u8 = 0xfd;
/// With two or four bytes: a far target used before, by its slot.
const SLOT: u8 = 0xfe;
const WIDE_SLOT: u8 = 0xff;

/// Repeated far targets with a one-byte code, and with any.
const SHORT_REPEATS: usize = (NEW - REPEAT) as usize;
const MAX_REPEATS: usize = SHORT_REPEATS + 256 * (PLACE - REPEAT_MORE) as usize;

/// Decoded targets below this are places in the block; from here on they are the slots of its far targets.
pub const FAR: u32 = 1 << 16;
/// A far target the dump does not contain.
pub const GONE: u32 = u32::MAX;

/// How an object's references are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Form {
    /// The shape says which are set.
    Fixed,
    /// A mask with the object says which of the shape's are set.
    Masked,
    /// An object array: its length and a mask with the object.
    Elements,
    /// A primitive array: only a length.
    Data,
}

impl Form {
    const ALL: [Form; 4] = [Form::Fixed, Form::Masked, Form::Elements, Form::Data];
}

/// No reference of the shape is the object right after.
const NO_NEXT: u8 = u8::MAX;

/// What a shape code stands for.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub class: u32,
    /// Shallow bytes of an instance or class object; an array's element bytes.
    size: u32,
    /// Where its labels start among all labels.
    labels: u32,
    /// References set, or for a masked form the ones it could have.
    edges: u16,
    /// Of a fixed form's: how many are written, and which one is the object right after, which is not.
    written: u8,
    next: u8,
    pub kind: Kind,
    form: Form,
}

/// What tells shapes apart while the file is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeKey {
    pub class: u32,
    /// Bits of the strong slots that are set, for a fixed form.
    pub mask: u32,
    next: u8,
    pub kind: Kind,
    pub form: Form,
}

impl ShapeKey {
    pub fn new(class: u32, kind: Kind, form: Form, mask: u32) -> ShapeKey {
        ShapeKey { class, mask, next: NO_NEXT, kind, form }
    }

    /// The key as two numbers.
    #[inline]
    fn packed(&self) -> (u64, u32) {
        let rest = u32::from_le_bytes([self.next, self.kind as u8, self.form as u8, 0]);
        (u64::from(self.mask) << 32 | u64::from(self.class), rest)
    }
}

impl Hash for ShapeKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (words, rest) = self.packed();
        state.write_u64(words);
        state.write_u32(rest);
    }
}

/// Slots a fixed shape's mask has room for; a class with more writes a mask per object.
pub const FIXED_SLOTS: usize = u32::BITS as usize;

/// Every shape in the dump, and the labels of their references.
pub struct Shapes {
    list: Vec<Shape>,
    labels: Vec<u32>,
    sizing: Sizing,
}

impl Shape {
    /// What [`Block::book`] has for a shape that is written out.
    const NONE: Shape = Shape {
        class: 0,
        size: 0,
        labels: 0,
        edges: 0,
        written: 0,
        next: NO_NEXT,
        kind: Kind::Instance,
        form: Form::Fixed,
    };

    pub fn is_array(&self) -> bool {
        matches!(self.form, Form::Elements | Form::Data)
    }

    /// Only a mask with the object says which references are set.
    pub fn is_masked(&self) -> bool {
        self.form == Form::Masked
    }

    /// The shallow size when all with this shape have the same.
    pub fn instance_size(&self) -> Option<u32> {
        (!self.is_array()).then_some(self.size)
    }

    /// A primitive array, which references nothing.
    pub fn is_data(&self) -> bool {
        self.form == Form::Data
    }
}

impl Shapes {
    /// The shapes behind `keys`. `slots` gives the labels of what a shape could reference, in order, and
    /// `instance_of` the class that the class object of another was dumped as an instance of.
    pub fn new(
        keys: &[ShapeKey],
        classes: &[Class],
        instance_of: impl Fn(u32) -> u32 + Sync,
        sizing: Sizing,
        slots: impl Fn(&ShapeKey, &mut Vec<u32>) + Sync,
    ) -> Shapes {
        let some = |lo, hi| Shapes::of(&keys[lo..hi], classes, &instance_of, sizing, &slots);
        let mut parts = parallel::some(keys.len(), some).into_iter();
        let mut all = parts.next().expect("one at least");
        for part in parts {
            let by = all.labels.len() as u32;
            all.labels.extend(part.labels);
            all.list.extend(part.list.into_iter().map(|shape| Shape { labels: shape.labels + by, ..shape }));
        }
        all
    }

    fn of(
        keys: &[ShapeKey],
        classes: &[Class],
        instance_of: impl Fn(u32) -> u32,
        sizing: Sizing,
        slots: impl Fn(&ShapeKey, &mut Vec<u32>),
    ) -> Shapes {
        let mut shapes = Shapes { list: Vec::with_capacity(keys.len()), labels: Vec::new(), sizing };
        let mut labels = Vec::new();
        for key in keys {
            let (class_index, kind) = match key.kind {
                Kind::Class => (instance_of(key.class), Kind::Instance),
                kind => (key.class, kind),
            };
            let class = &classes[class_index as usize];
            let first = shapes.labels.len();
            let size = match kind {
                Kind::Instance | Kind::Class => class.shallow,
                Kind::ObjectArray => sizing.ref_size,
                Kind::PrimitiveArray => class.element_type.map_or(1, |ty| sizing.field_size(ty)),
            };
            labels.clear();
            slots(key, &mut labels);
            let set = labels.iter().enumerate();
            let set = set.filter(|&(slot, _)| key.form == Form::Masked || key.mask >> slot & 1 != 0);
            shapes.labels.extend(set.map(|(_, label)| label));
            let edges = (shapes.labels.len() - first) as u16;
            shapes.list.push(Shape {
                class: class_index,
                size,
                labels: first as u32,
                edges,
                written: if key.form == Form::Fixed {
                    edges as u8 - u8::from(key.next != NO_NEXT)
                } else {
                    0
                },
                next: key.next,
                kind,
                form: key.form,
            });
        }
        shapes
    }

    /// Add the shape of one class object, given the types of its statics, and the labels of its references.
    pub fn push_class_object(
        &mut self,
        class: u32,
        statics: impl Iterator<Item = Ty>,
        labels: impl Iterator<Item = u32>,
    ) {
        let size = self.sizing.instance_size(statics.map(|ty| u64::from(self.sizing.field_size(ty))).sum());
        let first = self.labels.len();
        self.labels.extend(labels);
        let edges = (self.labels.len() - first) as u16;
        let (kind, form, labels) = (Kind::Class, Form::Masked, first as u32);
        self.list.push(Shape { class, size, labels, edges, kind, form, ..Shape::NONE });
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn list(&self) -> &[Shape] {
        &self.list
    }

    fn labels_of(&self, shape: &Shape) -> &[u32] {
        &self.labels[shape.labels as usize..][..usize::from(shape.edges)]
    }

    /// The labels of a shape's references as [`Decoded`] has them: those written, one for all of an array's,
    /// then that of the one to the object right after. None when only a mask says which are set.
    pub fn labels_in_order(&self, shape: &Shape) -> Option<(impl Iterator<Item = u32> + '_, Option<u32>)> {
        let labels = match shape.form {
            Form::Masked => return None,
            Form::Elements | Form::Data => &[ARRAY_ELEMENT],
            Form::Fixed => self.labels_of(shape),
        };
        let next = (shape.next != NO_NEXT).then_some(usize::from(shape.next));
        let written = labels.iter().enumerate().filter(move |&(slot, _)| Some(slot) != next);
        Some((written.map(|(_, &label)| label), next.map(|slot| labels[slot])))
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        out.rows(self.list.iter().map(|shape| {
            let &Shape { class, size, labels, edges, written, next, kind, form } = shape;
            let bytes = u32::from_ne_bytes([written, next, kind as u8, form as u8]);
            [pair(class, size), pair(labels, u32::from(edges)), u64::from(bytes)]
        }))?;
        out.list(&self.labels)
    }

    pub fn read(input: &mut Reader, sizing: Sizing) -> io::Result<Shapes> {
        let shape = |[first, second, bytes]: [u64; 3]| {
            let ((class, size), (labels, edges)) = (split(first), split(second));
            let [written, next, kind, form] = (bytes as u32).to_ne_bytes();
            let (kind, form) = (one_of(&Kind::ALL, kind)?, one_of(&Form::ALL, form)?);
            Ok(Shape { class, size, labels, edges: edges as u16, written, next, kind, form })
        };
        let list = input.rows()?.into_iter().map(shape).collect::<io::Result<_>>()?;
        Ok(Shapes { list, labels: input.list()?, sizing })
    }

    /// An object's shallow size from its shape and, for an array, its length.
    #[inline]
    pub fn shallow(&self, shape: &Shape, len: u32) -> u32 {
        match shape.form {
            Form::Fixed | Form::Masked => shape.size,
            Form::Elements | Form::Data => self.sizing.array_size(u64::from(len), shape.size),
        }
    }
}

/// Up to [`BLOCK_LEN`] objects in file order.
pub struct Block {
    /// Its first object's index.
    pub first: u32,
    len: u32,
    /// All that there is some of for every object or reference, in one piece: that is big enough to be a
    /// mapping of its own, which takes no more room than it needs. First a shape code per object. The places
    /// of the parts below are in bytes; those of four-byte numbers start at whole ones.
    data: Box<[u32]>,
    /// Then the cursor at the start of every group of objects, as four numbers.
    groups: usize,
    /// The objects of other blocks referenced from here, each once unless the block has a single object.
    far: usize,
    /// What some shapes leave open, object by object: escaped shapes, lengths, masks.
    heads: usize,
    /// A byte per reference, object by object, and the payloads of those that have one.
    references: usize,
    extra: usize,
    /// The shape behind each code.
    shapes: Box<[u32]>,
    /// By code: how many references the shape has written, or [`HEADED`] when only the object's head says.
    written: Box<[u8; SHAPE_CODES + 1]>,
    /// The slots of the far targets that have a repeat code.
    repeats: Box<[u32]>,
    /// References to objects the dump does not contain, whose far target is [`GONE`].
    gone: u32,
    /// References in all.
    edges: u32,
    long_arrays: bool,
}

/// No shorter array comes near four gigabytes.
const LONG_ARRAY: u32 = 1 << 28;

const HEADED: u8 = u8::MAX;

/// Room for decoded references that is kept from one block to the next.
const MOST_KEPT: usize = 1 << 19;

/// More far targets than this are looked up on several workers.
const MANY_FAR: usize = 1 << 20;

/// Sources written at a time while decoding.
const SPLAT: usize = 4;

/// Where decoding is in a block: the next head, reference and payload, and the next new far slot.
#[derive(Clone, Copy, Default)]
struct Cursor {
    head: usize,
    reference: usize,
    extra: usize,
    new: u32,
}

impl Cursor {
    /// A block's groups start below the limit of four bytes: see [`MOST_REFERENCES`].
    fn stored(self) -> [u32; 4] {
        [self.head as u32, self.reference as u32, self.extra as u32, self.new]
    }

    #[inline]
    fn from_stored([head, reference, extra, new]: [u32; 4]) -> Cursor {
        Cursor { head: head as usize, reference: reference as usize, extra: extra as usize, new }
    }
}

/// A block with this many references, or bytes of masks, gets no more objects.
const MOST_REFERENCES: usize = 1 << 28;

/// A block's references decoded, for passes that need all of them. They come as pairs, first those that are
/// written, an object's in the order of its slots, then every object's to the one right after it.
#[derive(Default)]
pub struct Decoded {
    /// Only the first `count` pairs are the block's.
    pub count: usize,
    /// How many of them are written.
    pub written: usize,
    sources: Vec<u16>,
    targets: Vec<u32>,
    shallow: Vec<u32>,
    /// The objects whose shape code does not tell the labels of their references.
    pub apart: Vec<Apart>,
}

/// An object with a shape that is written out, or with a mask.
pub struct Apart {
    pub place: u16,
    shape: u32,
    /// Where its mask is among the heads.
    mask: u32,
    /// Its references among those written.
    first: u32,
    count: u32,
}

impl Decoded {
    /// Each reference: the place of the object that has it, and its target, a place in the block or from
    /// [`FAR`] on the slot of a far target.
    #[inline]
    pub fn pairs(&self) -> impl Iterator<Item = (u16, u32)> + '_ {
        self.sources[..self.count].iter().copied().zip(self.targets[..self.count].iter().copied())
    }

    /// The references written, and those to the object right after.
    #[inline]
    pub fn pairs_apart(
        &self,
    ) -> (impl Iterator<Item = (u16, u32)> + '_, impl Iterator<Item = (u16, u32)> + '_) {
        let part = |from: usize, to: usize| {
            self.sources[from..to].iter().copied().zip(self.targets[from..to].iter().copied())
        };
        (part(0, self.written), part(self.written, self.count))
    }

    /// The shallow size of each object.
    pub fn shallow(&self) -> &[u32] {
        &self.shallow
    }
}

/// What a reference code adds up to: a base, the object's place for one near it, the next new slot for a new
/// one, and a payload. All but the base are masks.
#[derive(Clone, Copy, Default)]
struct Meaning {
    base: u32,
    near: u32,
    new: u32,
    payload: u32,
    /// Bytes of payload.
    len: u32,
}

/// The codes' meanings, but for the repeats, which differ from block to block.
static MEANINGS: [Meaning; 256] = {
    let mut table = [Meaning { base: 0, near: 0, new: 0, payload: 0, len: 0 }; 256];
    let mut code = 0;
    while code < 256 {
        let len = payload(code as u8);
        let mut meaning = Meaning { base: FAR, near: 0, new: 0, payload: 0, len };
        match code as u8 {
            0..REPEAT => (meaning.base, meaning.near) = ((code as u32).wrapping_sub(NEAR_BEFORE), !0),
            // These take their slot from the block's list.
            REPEAT..NEW | REPEAT_MORE..PLACE => {}
            NEW => meaning.new = !0,
            LOCAL..REPEAT_MORE => {
                let high = (code as u32 - LOCAL as u32) << 8;
                (meaning.base, meaning.near, meaning.payload) = (high.wrapping_sub(LOCAL_BEFORE), !0, 0xff);
            }
            PLACE => (meaning.base, meaning.payload) = (0, 0xffff),
            SLOT => meaning.payload = 0xffff,
            WIDE_SLOT => meaning.payload = !0,
        }
        table[code] = meaning;
        code += 1;
    }
    table
};

/// By code, for stepping over references: the payload bytes, and whether it is a new slot from bit 32 on.
static STEPS: [u64; 256] = {
    let mut table = [0; 256];
    let mut code = 0;
    while code < 256 {
        table[code] = payload(code as u8) as u64 | ((code as u8 == NEW) as u64) << 32;
        code += 1;
    }
    table
};

/// Payload bytes of a reference code.
const fn payload(code: u8) -> u32 {
    match code {
        0..LOCAL => 0,
        LOCAL..PLACE => 1,
        PLACE..WIDE_SLOT => 2,
        WIDE_SLOT => 4,
    }
}

/// Bytes after the last payload, so that a word can be read at any.
const PADDING: usize = 3;

#[inline]
fn varint(bytes: &[u8], at: &mut usize) -> u32 {
    let (mut value, mut shift) = (0, 0);
    loop {
        let byte = bytes[*at];
        *at += 1;
        value |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return value;
        }
        shift += 7;
    }
}

fn push_varint(bytes: &mut Vec<u8>, mut value: u32) {
    while value >= 0x80 {
        bytes.push(value as u8 | 0x80);
        value >>= 7;
    }
    bytes.push(value as u8);
}

/// Set bits of a mask.
#[inline]
fn ones(mask: &[u8]) -> u32 {
    let (words, rest) = mask.as_chunks::<8>();
    let whole: u32 = words.iter().map(|&word| u64::from_le_bytes(word).count_ones()).sum();
    rest.iter().fold(whole, |ones, &byte| ones + u32::from(ONES[usize::from(byte)]))
}

/// How many bits of a byte are set.
static ONES: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut value = 0;
    while value < 256 {
        table[value] = (value as u8).count_ones() as u8;
        value += 1;
    }
    table
};

impl Block {
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether it has one object alone, all of whose references go to its far targets, but for any to itself.
    pub fn is_single(&self) -> bool {
        self.len == 1 && self.gone == 0
    }

    /// The shape of each object: its code, for [`Block::by_code`].
    #[inline]
    pub fn codes(&self) -> &[u8] {
        &self.data.as_bytes()[..self.len as usize]
    }

    fn groups(&self) -> &[[u32; 4]] {
        <[[u32; 4]]>::ref_from_bytes(&self.data.as_bytes()[self.groups..self.far]).expect("aligned")
    }

    /// The objects of other blocks referenced from here, each once, or [`GONE`] for one the dump lacks.
    pub fn far(&self) -> &[u32] {
        <[u32]>::ref_from_bytes(&self.data.as_bytes()[self.far..self.heads]).expect("aligned")
    }

    fn head_bytes(&self) -> &[u8] {
        &self.data.as_bytes()[self.heads..self.references]
    }

    fn references(&self) -> &[u8] {
        &self.data.as_bytes()[self.references..self.extra]
    }

    fn extra(&self) -> &[u8] {
        &self.data.as_bytes()[self.extra..]
    }

    /// References to objects the dump contains.
    pub fn edge_count(&self) -> u32 {
        self.edges - self.gone
    }

    /// References to objects it does not.
    pub fn gone(&self) -> u32 {
        self.gone
    }

    /// Fill in the objects behind the block's far ids: [`GONE`] for those the dump lacks. `far_ids` has the
    /// ids, unless they all fit the places of the objects.
    pub fn resolve(
        &mut self,
        shapes: &Shapes,
        far_ids: &[u64],
        find: impl Fn(u64) -> Option<u32> + Sync,
        decoded: &mut Decoded,
    ) {
        let far =
            <[u32]>::mut_from_bytes(&mut self.data.as_mut_bytes()[self.far..self.heads]).expect("aligned");
        let fill = |start: usize, some: &mut [u32]| {
            for (slot, far) in (start..).zip(some) {
                let id = far_ids.get(slot).copied().unwrap_or_else(|| wide(*far));
                *far = find(id).unwrap_or(GONE);
            }
        };
        if far.len() > MANY_FAR {
            parallel::chunks(far, fill);
        } else {
            fill(0, far);
        }
        if self.far().contains(&GONE) {
            self.decode_references(shapes, decoded);
            self.gone = decoded.pairs().filter(|&(_, target)| self.is_gone(target)).count() as u32;
        }
    }

    #[inline]
    fn is_gone(&self, target: u32) -> bool {
        target >= FAR && self.far()[(target - FAR) as usize] == GONE
    }

    /// The object behind a decoded target.
    #[inline]
    pub fn object_at(&self, target: u32) -> u32 {
        if target < FAR { self.first + target } else { self.far()[(target - FAR) as usize] }
    }

    /// The shapes behind the codes, all in one place. The last one stands for no shape: the objects with that
    /// code have theirs written out.
    fn book(&self, shapes: &Shapes) -> [Shape; SHAPE_CODES + 1] {
        self.by_code(shapes, |&shape| shape, Shape::NONE)
    }

    /// A value for each shape code, and one for the code of objects whose shape is written out.
    pub fn by_code<T: Copy>(
        &self,
        shapes: &Shapes,
        mut value: impl FnMut(&Shape) -> T,
        escaped: T,
    ) -> [T; SHAPE_CODES + 1] {
        let shape = |code: usize| self.shapes.get(code).map(|&shape| &shapes.list[shape as usize]);
        std::array::from_fn(|code| shape(code).map_or(escaped, &mut value))
    }

    /// The shape with this code, or the one written out at the start of the head.
    #[inline]
    fn shape_with<'s>(&self, shapes: &'s Shapes, code: u8, head: &mut usize) -> &'s Shape {
        if code == ESCAPE {
            *head += ESCAPED_LEN;
            return &shapes.list[self.escaped_shape(*head - ESCAPED_LEN) as usize];
        }
        &shapes.list[self.shapes[usize::from(code)] as usize]
    }

    /// The number of the shape written out at `head`.
    fn escaped_shape(&self, head: usize) -> u32 {
        let bytes = &self.head_bytes()[head..head + ESCAPED_LEN];
        u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
    }

    /// The mask of `slots` slots at `head`.
    #[inline]
    fn mask(&self, head: &mut usize, slots: u32) -> &[u8] {
        let start = *head;
        *head += slots.div_ceil(8) as usize;
        &self.head_bytes()[start..*head]
    }

    /// Read the rest of an object's head: an array's length, and the mask when it has one.
    #[inline]
    fn head(&self, shape: &Shape, head: &mut usize) -> (u32, &[u8]) {
        match shape.form {
            Form::Fixed => (0, &[]),
            Form::Masked => (0, self.mask(head, u32::from(shape.edges))),
            Form::Elements => {
                let len = varint(self.head_bytes(), head);
                (len, self.mask(head, len))
            }
            Form::Data => (varint(self.head_bytes(), head), &[]),
        }
    }

    /// The heads from the start of the block, for a sweep.
    fn heads<'b>(&'b self, shapes: &'b Shapes) -> Heads<'b> {
        Heads { block: self, shapes, book: self.book(shapes), at: 0 }
    }

    /// Step over the head of an object with this code; how many references it has written.
    fn pass_head(&self, shapes: &Shapes, code: u8, head: &mut usize) -> u32 {
        let shape = self.shape_with(shapes, code, head);
        let (_, mask) = self.head(shape, head);
        u32::from(shape.written) + ones(mask)
    }

    /// Step over `count` references.
    #[inline]
    fn skip(&self, cursor: &mut Cursor, count: u32) {
        let start = cursor.reference;
        let steps: u64 = self.references()[start..start + count as usize]
            .iter()
            .map(|&code| STEPS[usize::from(code)])
            .sum();
        cursor.reference += count as usize;
        cursor.extra += steps as u32 as usize;
        cursor.new += (steps >> 32) as u32;
    }

    /// The cursor at the head of the object at `place`, and how many references of its group come before the
    /// object's: those are left to [`Block::skip`].
    #[inline]
    fn seek(&self, shapes: &Shapes, place: u32) -> (Cursor, u32) {
        let group = place as usize / GROUP_LEN;
        let mut cursor = Cursor::from_stored(self.groups()[group]);
        let mut behind = 0;
        for &code in &self.codes()[group * GROUP_LEN..place as usize] {
            let written = self.written[usize::from(code)];
            behind += if written == HEADED {
                self.pass_head(shapes, code, &mut cursor.head)
            } else {
                u32::from(written)
            };
        }
        (cursor, behind)
    }

    /// The reference at the cursor, of the object at `place`.
    #[inline]
    fn target(&self, cursor: &mut Cursor, place: u32) -> u32 {
        let code = self.references()[cursor.reference];
        cursor.reference += 1;
        let meaning = &MEANINGS[usize::from(code)];
        let word = word_at(self.extra(), cursor.extra);
        cursor.extra += meaning.len as usize;
        if (REPEAT..NEW).contains(&code) || (REPEAT_MORE..PLACE).contains(&code) {
            return FAR + self.repeats[repeat_of(code, word)];
        }
        let slot = cursor.new & meaning.new;
        cursor.new += meaning.new & 1;
        let sum = meaning.base.wrapping_add(place & meaning.near).wrapping_add(slot);
        sum.wrapping_add(word & meaning.payload)
    }

    /// The shape of the object at `place`, and its length when it is an array.
    pub fn object<'s>(&self, shapes: &'s Shapes, place: u32) -> (&'s Shape, u32) {
        let code = self.codes()[place as usize];
        if self.written[usize::from(code)] != HEADED {
            return (&shapes.list[self.shapes[usize::from(code)] as usize], 0);
        }
        let group = place as usize / GROUP_LEN;
        let mut head = Cursor::from_stored(self.groups()[group]).head;
        for &code in &self.codes()[group * GROUP_LEN..place as usize] {
            if self.written[usize::from(code)] == HEADED {
                self.pass_head(shapes, code, &mut head);
            }
        }
        let shape = self.shape_with(shapes, code, &mut head);
        let len = if shape.is_array() { varint(self.head_bytes(), &mut head) } else { 0 };
        (shape, len)
    }

    /// The shape of the object at `place`: no search through the heads but for an escaped one.
    #[inline]
    pub fn shape<'s>(&self, shapes: &'s Shapes, place: u32) -> &'s Shape {
        match self.codes()[place as usize] {
            ESCAPE => self.object(shapes, place).0,
            code => &shapes.list[self.shapes[usize::from(code)] as usize],
        }
    }

    /// The number of the shape of the object at `place`, unless it is written out.
    #[inline]
    pub fn shape_id(&self, place: u32) -> Option<u32> {
        self.shapes.get(usize::from(self.codes()[place as usize])).copied()
    }

    pub fn shallow(&self, shapes: &Shapes, place: u32) -> u32 {
        let (shape, len) = self.object(shapes, place);
        shapes.shallow(shape, len)
    }

    /// The references of the object at `place`.
    pub fn edges<'a>(&'a self, shapes: &'a Shapes, place: u32) -> Edges<'a> {
        let (mut cursor, behind) = self.seek(shapes, place);
        let shape = self.shape_with(shapes, self.codes()[place as usize], &mut cursor.head);
        let (_, mask) = self.head(shape, &mut cursor.head);
        let fixed = shape.form == Form::Fixed;
        let left = if fixed { u32::from(shape.edges) } else { ones(mask) };
        if left > 0 {
            self.skip(&mut cursor, behind);
        }
        let labels = if shape.form == Form::Elements { &[][..] } else { shapes.labels_of(shape) };
        let next = if shape.next == NO_NEXT { usize::MAX } else { usize::from(shape.next) };
        Edges { block: self, place, cursor, labels, mask: (!fixed).then_some(mask), next, slot: 0, left }
    }

    /// The object that the one at `place` references by `label`, the first of its slots with it that is set
    /// and comes before any with the label `until`. The shape alone settles it for most.
    pub fn field(&self, shapes: &Shapes, place: u32, label: u32, until: Option<u32>) -> Option<u32> {
        let shape = self.shape(shapes, place);
        let one_by_one = || {
            let mut edges = self.edges(shapes, place).take_while(|&(_, other)| Some(other) != until);
            edges.find(|&(_, other)| other == label).map(|(target, _)| target)
        };
        if shape.form != Form::Fixed {
            return one_by_one();
        }
        let labels = shapes.labels_of(shape);
        let end =
            until.and_then(|until| labels.iter().position(|&other| other == until)).unwrap_or(labels.len());
        let Some(slot) = labels[..end].iter().position(|&other| other == label) else {
            // The one with the label `until` does not count when it references what the dump lacks.
            return if self.gone > 0 && end < labels.len() { one_by_one() } else { None };
        };
        let next = usize::from(shape.next);
        if slot == next {
            return Some(self.first + place + 1);
        }
        let (mut cursor, behind) = self.seek(shapes, place);
        self.skip(&mut cursor, behind + (slot - usize::from(slot > next)) as u32);
        match self.object_at(self.target(&mut cursor, place)) {
            // Another slot may have the same label.
            GONE => one_by_one(),
            target => Some(target),
        }
    }

    /// How many references the object at `place` has.
    pub fn degree(&self, shapes: &Shapes, place: u32) -> usize {
        let shape = self.shape(shapes, place);
        match shape.form {
            _ if self.gone > 0 => self.edges(shapes, place).count(),
            Form::Fixed => usize::from(shape.edges),
            Form::Data => 0,
            Form::Masked | Form::Elements => self.edges(shapes, place).left as usize,
        }
    }

    /// Visit the objects of the shapes `wanted` accepts, in order.
    pub fn places_of(&self, shapes: &Shapes, wanted: impl Fn(&Shape) -> bool, mut visit: impl FnMut(u32)) {
        let take = self.by_code(shapes, &wanted, self.shapes.len() == SHAPE_CODES);
        if !take.contains(&true) {
            return;
        }
        for (place, &code) in (0u32..).zip(self.codes()) {
            if take[usize::from(code)] && (code != ESCAPE || wanted(self.shape(shapes, place))) {
                visit(place);
            }
        }
    }

    /// Visit every object in order: its place, shape and length.
    pub fn each_object(&self, shapes: &Shapes, mut visit: impl FnMut(u32, &Shape, u32)) {
        let mut heads = self.heads(shapes);
        for (place, &code) in (0u32..).zip(self.codes()) {
            if self.written[usize::from(code)] == HEADED {
                let Head { shape, len, .. } = heads.next(code);
                visit(place, &shape, len);
            } else {
                visit(place, &heads.book[usize::from(code)], 0);
            }
        }
    }

    /// Visit the objects of a group in order, as far as their sizes go, until `visit` says no.
    pub fn each_of_group(&self, shapes: &Shapes, group: usize, mut visit: impl FnMut(u16, Extent) -> bool) {
        let mut head = Cursor::from_stored(self.groups()[group]).head;
        let first = group * GROUP_LEN;
        for (place, &code) in (first as u16..).zip(self.codes()[first..].iter().take(GROUP_LEN)) {
            let (mut element, mut len) = (None, 0);
            if self.written[usize::from(code)] == HEADED {
                let shape = self.shape_with(shapes, code, &mut head);
                (len, _) = self.head(shape, &mut head);
                element = match shape.form {
                    Form::Elements => Some(0),
                    Form::Data => Some(shape.size as u8),
                    Form::Fixed | Form::Masked => None,
                };
            }
            if !visit(place, Extent { code, element, len }) {
                return;
            }
        }
    }

    /// Whether each object is of `class`, by place.
    pub fn is_of<'b>(&'b self, shapes: &'b Shapes, class: u32) -> impl Fn(u16) -> bool + 'b {
        let by_code = self.by_code(shapes, |shape| shape.class == class, false);
        move |place| match self.codes()[usize::from(place)] {
            ESCAPE => self.object(shapes, u32::from(place)).0.class == class,
            code => by_code[usize::from(code)],
        }
    }

    /// The objects `picked` accepts by place, by class.
    pub fn tally(&self, shapes: &Shapes, picked: impl Fn(u32) -> bool) -> ByClass {
        let mut heads = self.heads(shapes);
        // Arrays differ in size: theirs are added up, the others' follow from how many there are.
        let mut sums = [(0u64, 0u64); SHAPE_CODES + 1];
        let mut tally = ByClass::default();
        let mut add = |class: u32, count: u64, bytes: u64| {
            if count > 0 {
                let sums = tally.entry(class).or_default();
                *sums = (sums.0 + count, sums.1 + bytes);
            }
        };
        for (place, &code) in (0u32..).zip(self.codes()) {
            let (mut bytes, picked) = (0, picked(place));
            if self.written[usize::from(code)] == HEADED {
                let Head { shape, len, .. } = heads.next(code);
                bytes = u64::from(shapes.shallow(&shape, len));
                if code == ESCAPE {
                    add(shape.class, u64::from(picked), bytes);
                    continue;
                }
            }
            let sums = &mut sums[usize::from(code)];
            sums.0 += u64::from(picked);
            sums.1 += if picked { bytes } else { 0 };
        }
        for (shape, (count, bytes)) in heads.book.iter().zip(sums) {
            add(shape.class, count, if shape.is_array() { bytes } else { count * u64::from(shape.size) });
        }
        tally
    }

    /// The shallow size of every object.
    pub fn sizes(&self, shapes: &Shapes, out: &mut Vec<u32>) {
        let mut heads = self.heads(shapes);
        out.clear();
        out.extend(self.codes().iter().map(|&code| {
            if self.written[usize::from(code)] == HEADED {
                let Head { shape, len, .. } = heads.next(code);
                shapes.shallow(&shape, len)
            } else {
                heads.book[usize::from(code)].size
            }
        }));
    }

    /// Whether some array is so long that its size may be at the limit of four bytes.
    pub fn has_long_arrays(&self) -> bool {
        self.long_arrays
    }

    /// Visit the object arrays in order: the place, the length, and how many elements are set.
    pub fn each_array(&self, shapes: &Shapes, mut visit: impl FnMut(u32, u32, u32)) {
        let mut heads = self.heads(shapes);
        for (place, &code) in (0u32..).zip(self.codes()) {
            if self.written[usize::from(code)] == HEADED {
                let Head { shape, len, mask } = heads.next(code);
                if shape.form == Form::Elements {
                    visit(place, len, ones(mask));
                }
            }
        }
    }

    /// Every reference and every object's shallow size.
    pub fn decode(&self, shapes: &Shapes, out: &mut Decoded) {
        self.sizes(shapes, &mut out.shallow);
        self.decode_references(shapes, out);
    }

    /// Every reference.
    pub fn decode_references(&self, shapes: &Shapes, out: &mut Decoded) {
        // Room is made once and kept, unless a block took far more than others: only what is written here is
        // read.
        let room = self.edges as usize + SPLAT;
        if out.targets.len() > MOST_KEPT && room <= MOST_KEPT {
            (out.sources, out.targets) = (Vec::new(), Vec::new());
        }
        out.sources.resize(out.sources.len().max(room), 0);
        out.targets.resize(out.targets.len().max(room), 0);
        (out.written, out.count) = (self.references().len(), self.edges as usize);
        out.apart.clear();
        self.decode_sources(shapes, out);
        self.decode_targets(out);
        if self.gone > 0 {
            self.drop_gone(out);
        }
    }

    /// The source of each reference, and the references to the object right after.
    fn decode_sources(&self, shapes: &Shapes, out: &mut Decoded) {
        let mut heads = self.heads(shapes);
        let (sources, next_sources) = out.sources.split_at_mut(out.written);
        let next_targets = &mut out.targets[out.written..];
        let (mut count, mut next) = (0, 0);
        for (place, &code) in (0u16..).zip(self.codes()) {
            let shape = &heads.book[usize::from(code)];
            let mut written = usize::from(shape.written);
            let mut has_next = shape.next != NO_NEXT;
            if self.written[usize::from(code)] == HEADED {
                let start = heads.at;
                let head = heads.next(code);
                written = head.written();
                has_next = head.shape.next != NO_NEXT;
                if code == ESCAPE || head.shape.form == Form::Masked {
                    let (shape, mask) = match code {
                        ESCAPE => (self.escaped_shape(start), start + ESCAPED_LEN),
                        code => (self.shapes[usize::from(code)], start),
                    };
                    let (first, count) = (count as u32, written as u32);
                    out.apart.push(Apart { place, shape, mask: mask as u32, first, count });
                }
            }
            // Most objects have few references: writing some too many is quicker than counting.
            match sources.get_mut(count..count + SPLAT) {
                Some(few) if written <= SPLAT => few.copy_from_slice(&[place; SPLAT]),
                _ => sources[count..count + written].fill(place),
            }
            count += written;
            next_sources[next] = place;
            next_targets[next] = u32::from(place) + 1;
            next += usize::from(has_next);
        }
    }

    /// The references of an object set apart in the decoded block, with their labels: one for all of an
    /// array's. Not for a block with references to objects the dump lacks.
    pub fn labelled<'d>(
        &'d self,
        shapes: &'d Shapes,
        decoded: &'d Decoded,
        apart: &Apart,
    ) -> (&'d Shape, impl Iterator<Item = (u32, u32)> + 'd) {
        let &Apart { place, shape, mask, first, count } = apart;
        let shape = &shapes.list[shape as usize];
        let (labels, mask) = (shapes.labels_of(shape), &self.head_bytes()[mask as usize..]);
        let next = (shape.next != NO_NEXT).then_some(usize::from(shape.next));
        let is_written = move |slot: usize| match shape.form {
            Form::Masked => mask[slot / 8] >> (slot % 8) & 1 != 0,
            _ => Some(slot) != next,
        };
        let mut slot = 0;
        let written = decoded.targets[first as usize..][..count as usize].iter().map(move |&target| {
            if shape.is_array() {
                return (target, ARRAY_ELEMENT);
            }
            while !is_written(slot) {
                slot += 1;
            }
            slot += 1;
            (target, labels[slot - 1])
        });
        (shape, written.chain(next.map(|slot| (u32::from(place) + 1, labels[slot]))))
    }

    /// The targets of the references written.
    fn decode_targets(&self, out: &mut Decoded) {
        let mut meanings = MEANINGS;
        for (meaning, slot) in meanings[usize::from(REPEAT)..usize::from(NEW)].iter_mut().zip(&self.repeats) {
            meaning.base += slot;
        }
        let (mut extra, mut new) = (0, 0);
        let extras = self.extra();
        for ((target, &source), &code) in out.targets.iter_mut().zip(&out.sources).zip(self.references()) {
            let meaning = &meanings[usize::from(code)];
            let word = word_at(extras, extra);
            extra += meaning.len as usize;
            *target = if (REPEAT_MORE..PLACE).contains(&code) {
                FAR + self.repeats[repeat_of(code, word)]
            } else {
                let slot = new & meaning.new;
                new += meaning.new & 1;
                let sum = meaning.base.wrapping_add(u32::from(source) & meaning.near).wrapping_add(slot);
                sum.wrapping_add(word & meaning.payload)
            };
        }
    }

    /// Take the references to objects the dump does not contain out of a decoded block.
    fn drop_gone(&self, out: &mut Decoded) {
        let (mut kept, mut written) = (0, out.written);
        for at in 0..out.count {
            let target = out.targets[at];
            if self.is_gone(target) {
                written -= usize::from(at < out.written);
            } else {
                (out.sources[kept], out.targets[kept]) = (out.sources[at], target);
                kept += 1;
            }
        }
        (out.count, out.written) = (kept, written);
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        let places = [self.groups, self.far, self.heads, self.references, self.extra];
        out.list(&places.map(|place| place as u64))?;
        out.list(&[self.first, self.len, self.gone, self.edges, u32::from(self.long_arrays)])?;
        out.list(&self.data)?;
        out.list(&self.shapes)?;
        out.list(&*self.written)?;
        out.list(&self.repeats)
    }

    pub fn read(input: &mut Reader) -> io::Result<Block> {
        let [groups, far, heads, references, extra] = input.numbers()?.map(|place: u64| place as usize);
        let [first, len, gone, edges, long_arrays] = input.numbers()?;
        let (data, shapes) = (input.list()?.into(), input.list()?.into());
        let written = Box::new(input.numbers()?);
        let (repeats, long_arrays) = (input.list()?.into(), long_arrays != 0);
        Ok(Block {
            first,
            len,
            data,
            groups,
            far,
            heads,
            references,
            extra,
            shapes,
            written,
            repeats,
            gone,
            edges,
            long_arrays,
        })
    }
}

/// The heads of a block in order.
struct Heads<'b> {
    block: &'b Block,
    shapes: &'b Shapes,
    /// The shapes behind the codes, all in one place.
    book: [Shape; SHAPE_CODES + 1],
    at: usize,
}

/// What an object's head says.
struct Head<'b> {
    shape: Shape,
    /// The length of an array.
    len: u32,
    /// Which references are set, when the shape leaves that open.
    mask: &'b [u8],
}

impl<'b> Heads<'b> {
    /// The head of the next object that has one, whose code this is.
    #[inline]
    fn next(&mut self, code: u8) -> Head<'b> {
        let block = self.block;
        let shape = if code == ESCAPE {
            *block.shape_with(self.shapes, code, &mut self.at)
        } else {
            self.book[usize::from(code)]
        };
        let len =
            if shape.is_array() { varint(block.head_bytes(), &mut self.at) } else { u32::from(shape.edges) };
        let masked = matches!(shape.form, Form::Elements | Form::Masked);
        let mask = if masked { block.mask(&mut self.at, len) } else { &[] };
        Head { shape, len: if shape.is_array() { len } else { 0 }, mask }
    }
}

impl Head<'_> {
    /// How many references are written.
    #[inline]
    fn written(&self) -> usize {
        usize::from(self.shape.written) + ones(self.mask) as usize
    }
}

/// Ids that are addresses of objects below 32 GB take four bytes, in steps of eight.
fn narrow(id: u64) -> Option<u32> {
    if id.is_multiple_of(8) { u32::try_from(id / 8).ok() } else { None }
}

fn wide(id: u32) -> u64 {
    u64::from(id) * 8
}

/// The four bytes at `at`.
#[inline]
fn word_at(bytes: &[u8], at: usize) -> u32 {
    bytes[at..].first_chunk().map_or(0, |&word| u32::from_le_bytes(word))
}

/// Which repeat a code stands for; `word` starts with its payload.
#[inline]
fn repeat_of(code: u8, word: u32) -> usize {
    if code < NEW {
        usize::from(code - REPEAT)
    } else {
        SHORT_REPEATS + (usize::from(code - REPEAT_MORE) << 8 | (word & 0xff) as usize)
    }
}

/// One object's references in slot order, as `(object, label)`.
#[derive(Clone)]
pub struct Edges<'a> {
    block: &'a Block,
    place: u32,
    cursor: Cursor,
    /// Labels by slot; empty for an object array, whose labels are its indices.
    labels: &'a [u32],
    mask: Option<&'a [u8]>,
    /// The slot of the reference to the object right after.
    next: usize,
    slot: usize,
    left: u32,
}

/// References of a big array that a worker takes at a time.
const EDGES_AT_ONCE: u32 = 1 << 16;

impl<'a> Edges<'a> {
    /// Whether they are worth several workers.
    pub fn are_many(&self) -> bool {
        self.left > EDGES_AT_ONCE
    }

    /// The same in parts, for the workers: more than one when they are many.
    pub fn parts(mut self) -> Vec<Edges<'a>> {
        let mut parts = Vec::new();
        while let Some(mask) = self.mask.filter(|_| self.are_many()) {
            parts.push(Edges { left: EDGES_AT_ONCE, ..self.clone() });
            self.block.skip(&mut self.cursor, EDGES_AT_ONCE);
            self.left -= EDGES_AT_ONCE;
            // Behind the slots of those.
            let mut passed = 0;
            while passed < EDGES_AT_ONCE {
                let rest = mask[self.slot / 8] >> (self.slot % 8);
                let ones = u32::from(ONES[usize::from(rest)]);
                if passed + ones <= EDGES_AT_ONCE {
                    passed += ones;
                    self.slot = (self.slot / 8 + 1) * 8;
                } else {
                    passed += u32::from(rest & 1);
                    self.slot += 1;
                }
            }
        }
        parts.push(self);
        parts
    }
}

impl Iterator for Edges<'_> {
    type Item = (u32, u32);

    fn next(&mut self) -> Option<(u32, u32)> {
        while self.left > 0 {
            self.left -= 1;
            if let Some(mask) = self.mask {
                while mask[self.slot / 8] >> (self.slot % 8) & 1 == 0 {
                    // Skip a clear byte whole.
                    self.slot = if mask[self.slot / 8] >> (self.slot % 8) == 0 {
                        (self.slot / 8 + 1) * 8
                    } else {
                        self.slot + 1
                    };
                }
            }
            let target = if self.slot == self.next {
                self.place + 1
            } else {
                self.block.target(&mut self.cursor, self.place)
            };
            let label = self.labels.get(self.slot).copied().unwrap_or(ARRAY_ELEMENT | self.slot as u32);
            self.slot += 1;
            let object = self.block.object_at(target);
            if object != GONE {
                return Some((object, label));
            }
        }
        None
    }
}

/// The shapes met so far, shared by the workers.
#[derive(Default)]
pub struct ShapeTable {
    ids: FastMap<ShapeKey, u32>,
    pub keys: Vec<ShapeKey>,
}

impl ShapeTable {
    pub fn id(&mut self, key: ShapeKey) -> u32 {
        let next = self.keys.len() as u32;
        *self.ids.entry(key).or_insert_with(|| {
            self.keys.push(key);
            next
        })
    }
}

/// One object as it was read. Its references are the next ones among the block's.
#[derive(Clone, Copy)]
struct Read {
    shape: u32,
    /// An array's length, or the slots of a masked form.
    info: u32,
    /// How many references it has, and which is the object right after.
    set: u32,
    next: u8,
    form: Form,
    /// Bytes of a primitive array's elements.
    element: u8,
}

/// A far target met while a block is built: its slot, and its repeat code once it has one.
#[derive(Clone, Copy)]
struct FarUse {
    /// Zero for a free entry: nothing has that id.
    id: u64,
    slot: u32,
    repeat: u32,
}
/// Used once so far.
const ONCE: u32 = u32::MAX;
/// Used more than once with every repeat code taken.
const NO_CODE: u32 = u32::MAX - 1;

/// The far targets of the block being built, by id: a table where one that finds its entry taken goes to the
/// next.
struct FarTable {
    entries: Vec<FarUse>,
    used: usize,
}

/// Entries at least, a power of two.
const FAR_ENTRIES: usize = 1 << 15;
const FREE: FarUse = FarUse { id: 0, slot: 0, repeat: ONCE };

impl FarTable {
    /// Start over, with room for as many as the last block had.
    fn clear(&mut self) {
        let room = (self.used * 2 + 1).next_power_of_two().max(FAR_ENTRIES);
        self.entries.clear();
        self.entries.resize(room, FREE);
        self.used = 0;
    }

    /// The entry of `id`, or the free one it goes to.
    #[inline]
    fn find(&mut self, id: u64) -> &mut FarUse {
        let last = self.entries.len() - 1;
        let mut at = (id.wrapping_mul(GOLDEN_RATIO) >> 32) as usize & last;
        while self.entries[at].id != id && self.entries[at].id != 0 {
            at = (at + 1) & last;
        }
        &mut self.entries[at]
    }

    /// Note that an entry was taken: once half of them are, there is room for twice as many.
    fn count(&mut self) {
        self.used += 1;
        if self.used * 2 > self.entries.len() {
            let more = vec![FREE; self.entries.len() * 2];
            for entry in std::mem::replace(&mut self.entries, more) {
                if entry.id != 0 {
                    *self.find(entry.id) = entry;
                }
            }
        }
    }
}

/// Shapes a worker keeps at hand, by their hash.
const RECENT: usize = 1 << 11;

/// One of them: its packed key and its id.
#[derive(Clone, Copy)]
struct Recent {
    words: u64,
    rest: u32,
    shape: u32,
}

/// Turns the objects of one block into its bytes. Kept by a worker from block to block.
pub struct Encoder {
    /// The block so far: its ids, its objects, the ids of every set reference in order, and the bytes of the
    /// masks of those that write one.
    pub ids: Vec<u64>,
    objects: Vec<Read>,
    pub references: Vec<u64>,
    pub masks: Vec<u8>,
    /// References and mask bytes of the objects added; any more belong to the one being read.
    taken: (usize, usize),
    /// The key of the last object, while its shape waits for the id of the one after.
    open: Option<ShapeKey>,
    /// Shape ids by key, a copy of what this worker used of the shared table, and those used last.
    known: FastMap<ShapeKey, u32>,
    recent: Vec<Recent>,
    /// By shape id: how many objects of the block have the shape. While it is written, the shape's code.
    uses: Vec<u32>,
    /// The shapes in use.
    used: Vec<u32>,
    far: FarTable,
    cells: Vec<u32>,
    /// The block as it is written: copied out at the end, so that each keeps only what it needs.
    codes: Vec<u8>,
    heads: Vec<u8>,
    written: Written,
    /// How the arrays of the last block were laid out.
    layout: ArrayLayout,
}

impl Encoder {
    pub fn new() -> Encoder {
        Encoder {
            ids: Vec::with_capacity(BLOCK_LEN),
            objects: Vec::with_capacity(BLOCK_LEN),
            references: Vec::new(),
            masks: Vec::new(),
            taken: (0, 0),
            open: None,
            known: FastMap::default(),
            recent: vec![Recent { words: u64::MAX, rest: u32::MAX, shape: 0 }; RECENT],
            uses: Vec::new(),
            used: Vec::new(),
            far: FarTable { entries: Vec::new(), used: 0 },
            cells: Vec::new(),
            codes: Vec::with_capacity(BLOCK_LEN),
            heads: Vec::new(),
            written: Written::default(),
            layout: ArrayLayout::default(),
        }
    }

    /// Whether the block has so many references that it gets no more objects.
    #[inline]
    pub fn is_heavy(&self) -> bool {
        self.references.len().max(self.masks.len()) >= MOST_REFERENCES
    }

    /// Forget the references of the object being read.
    pub fn take_back(&mut self) {
        self.references.truncate(self.taken.0);
        self.masks.truncate(self.taken.1);
    }

    /// Add an object with the references pushed since the last one. `info` is an array's length, the slots of
    /// a masked form, or nothing, and `element` the bytes of a primitive array's elements.
    #[inline]
    pub fn add(&mut self, id: u64, key: ShapeKey, info: u32, element: u8, table: &Mutex<ShapeTable>) {
        self.close_last(Some(id), table);
        self.open = Some(key);
        self.push(id, 0, key.form, info, element);
    }

    /// [`Encoder::add`] for an object whose shape has an id of its own.
    pub fn add_shaped(&mut self, id: u64, shape: u32, info: u32) {
        self.push(id, shape, Form::Masked, info, 0);
        self.count(shape);
    }

    #[inline]
    fn push(&mut self, id: u64, shape: u32, form: Form, info: u32, element: u8) {
        let set = (self.references.len() - self.taken.0) as u32;
        self.ids.push(id);
        self.objects.push(Read { shape, info, set, next: NO_NEXT, form, element });
        self.taken = (self.references.len(), self.masks.len());
    }

    /// Settle the shape of the last object, now that the id of the one after is known.
    #[inline]
    fn close_last(&mut self, after: Option<u64>, table: &Mutex<ShapeTable>) {
        let Some(mut key) = self.open.take() else { return };
        let last = self.objects.last_mut().expect("the open one");
        if key.form == Form::Fixed
            && let Some(after) = after
        {
            let set = &self.references[self.taken.0 - last.set as usize..self.taken.0];
            if let Some(slot) = set.iter().position(|&id| id == after) {
                key.next = slot as u8;
            }
        }
        let (words, rest) = key.packed();
        let hash = (words ^ u64::from(rest) << 24).wrapping_mul(GOLDEN_RATIO);
        let recent = &mut self.recent[(hash >> (u64::BITS - RECENT.trailing_zeros())) as usize];
        if (recent.words ^ words) | u64::from(recent.rest ^ rest) != 0 {
            let id = || table.lock().unwrap_or_else(PoisonError::into_inner).id(key);
            *recent = Recent { words, rest, shape: *self.known.entry(key).or_insert_with(id) };
        }
        let shape = recent.shape;
        (last.shape, last.next) = (shape, key.next);
        self.count(shape);
    }

    #[inline]
    fn count(&mut self, shape: u32) {
        if self.uses.len() <= shape as usize {
            self.uses.resize(shape as usize + 1, 0);
        }
        let uses = &mut self.uses[shape as usize];
        if *uses == 0 {
            self.used.push(shape);
        }
        *uses += 1;
    }

    /// Give a code to each of the most used shapes: their ids by code.
    fn choose_codes(&mut self) -> Box<[u32]> {
        let used = &mut self.used;
        if used.len() > SHAPE_CODES {
            used.select_nth_unstable_by_key(SHAPE_CODES, |&shape| Reverse(self.uses[shape as usize]));
            for &shape in &used[SHAPE_CODES..] {
                self.uses[shape as usize] = u32::from(ESCAPE);
            }
        }
        for (code, &shape) in (0..).zip(used.iter().take(SHAPE_CODES)) {
            self.uses[shape as usize] = code;
        }
        used[..used.len().min(SHAPE_CODES)].into()
    }

    /// Build the block of the objects added, and start over. Its far targets are still ids: where they do not
    /// fit the places of the objects, see [`narrow`], they go to `far_ids` after those of other blocks.
    pub fn finish(
        &mut self,
        span: Option<Span>,
        table: &Mutex<ShapeTable>,
        far_ids: &mut Vec<u64>,
    ) -> (Block, Ids) {
        self.close_last(None, table);
        let shapes = self.choose_codes();
        let local = Local::new(&self.ids, span, &mut self.cells);
        let count = self.objects.len();
        let (codes, heads, out) = (&mut self.codes, &mut self.heads, &mut self.written);
        codes.clear();
        heads.clear();
        out.clear();
        let mut groups = Vec::with_capacity(count.div_ceil(GROUP_LEN));
        let (mut references, mut masks) = (&self.references[..], &self.masks[..]);
        self.far.clear();
        for (place, object) in (0u32..).zip(&self.objects) {
            if (place as usize).is_multiple_of(GROUP_LEN) {
                let (reference, extra) = (out.references.len(), out.extra.len());
                let cursor = Cursor { head: heads.len(), reference, extra, new: out.far_ids.len() as u32 };
                groups.push(cursor.stored());
            }
            let code = self.uses[object.shape as usize] as u8;
            codes.push(code);
            if code == ESCAPE {
                heads.extend_from_slice(&object.shape.to_le_bytes()[..ESCAPED_LEN]);
            }
            if matches!(object.form, Form::Elements | Form::Data) {
                push_varint(heads, object.info);
            }
            if matches!(object.form, Form::Elements | Form::Masked) {
                let (mask, rest) = masks.split_at((object.info as usize).div_ceil(8));
                heads.extend_from_slice(mask);
                masks = rest;
            }
            let (set, rest) = references.split_at(object.set as usize);
            references = rest;
            let next = if object.next == NO_NEXT { usize::MAX } else { usize::from(object.next) };
            for (slot, &id) in set.iter().enumerate() {
                if slot == next {
                    continue;
                }
                match local.place(id) {
                    Some(target) => out.push_place(place, target),
                    None => out.push_far(&mut self.far, id),
                }
            }
        }
        // The forms by code, as the first object with each has them.
        let mut written = Box::new([HEADED; SHAPE_CODES + 1]);
        for (object, &code) in self.objects.iter().zip(&*codes) {
            if object.form == Form::Fixed && code != ESCAPE {
                written[usize::from(code)] = object.set as u8 - u8::from(object.next != NO_NEXT);
            }
        }
        out.extra.extend_from_slice(&[0; PADDING + 1]);
        let groups_at = codes.len().next_multiple_of(4);
        let far = groups_at + size_of_val(&groups[..]);
        let heads_at = far + size_of::<u32>() * out.far_ids.len();
        let references = heads_at + heads.len();
        let extra = references + out.references.len();
        let len = (extra + out.extra.len()).div_ceil(size_of::<u32>());
        let mut data = <[u32]>::new_box_zeroed_with_elems(len).expect("room for a block");
        let bytes = data.as_mut_bytes();
        bytes[..codes.len()].copy_from_slice(codes);
        bytes[groups_at..far].copy_from_slice(groups.as_bytes());
        if out.far_ids.iter().all(|&id| narrow(id).is_some()) {
            let slots = bytes[far..heads_at].as_chunks_mut::<4>().0;
            let ids = out.far_ids.iter().filter_map(|&id| narrow(id));
            slots.iter_mut().zip(ids).for_each(|(slot, id)| *slot = id.to_ne_bytes());
        } else {
            far_ids.extend_from_slice(&out.far_ids);
        }
        bytes[heads_at..references].copy_from_slice(heads);
        bytes[references..extra].copy_from_slice(&out.references);
        bytes[extra..extra + out.extra.len()].copy_from_slice(&out.extra);
        let block = Block {
            first: 0,
            len: codes.len() as u32,
            data,
            groups: groups_at,
            far,
            heads: heads_at,
            references,
            extra,
            shapes,
            written,
            repeats: out.repeats[..].into(),
            gone: 0,
            edges: self.references.len() as u32,
            long_arrays: self.objects.iter().any(|object| object.info >= LONG_ARRAY),
        };
        let extents = self.objects.iter().zip(&*codes).map(|(object, &code)| Extent {
            code,
            element: matches!(object.form, Form::Elements | Form::Data).then_some(object.element),
            len: object.info,
        });
        let ids = Ids::new(&self.ids, span, &extents, &mut self.layout);
        for shape in self.used.drain(..) {
            self.uses[shape as usize] = 0;
        }
        self.ids.clear();
        self.objects.clear();
        self.references.clear();
        self.masks.clear();
        self.taken = (0, 0);
        (block, ids)
    }
}

/// Elements of an array in a row, as many as fill the bytes of the mask: that has a bit for each, whether it is
/// set, and `ids` what those are that are.
#[derive(Default)]
pub struct Elements {
    pub mask: Vec<u8>,
    pub ids: Vec<u64>,
}

impl Elements {
    /// Add those in `bytes`, which are ids of `width` bytes.
    #[inline]
    pub fn read(bytes: &[u8], width: usize, mask: &mut Vec<u8>, ids: &mut Vec<u64>) {
        for eight in bytes.chunks(8 * width) {
            let mut set = 0;
            for (slot, element) in eight.chunks_exact(width).enumerate() {
                let target = be_uint(element);
                if target != 0 {
                    set |= 1 << slot;
                    ids.push(target);
                }
            }
            mask.push(set);
        }
    }
}

/// The block of one array of objects with a great many of them, put together by the workers. Its shape is
/// `shape`, and none of its elements is itself. As in [`Encoder::finish`], ids that do not fit the block go to
/// `far_ids`.
pub fn array_block(
    (id, shape, len): (u64, u32, u32),
    span: Option<Span>,
    parts: Vec<Elements>,
    far_ids: &mut Vec<u64>,
) -> (Block, Ids) {
    let (masks, targets): (Vec<Vec<u8>>, Vec<Vec<u64>>) =
        parts.into_iter().map(|part| (part.mask, part.ids)).unzip();
    let edges: usize = targets.iter().map(Vec::len).sum();
    let mut head = Vec::new();
    push_varint(&mut head, len);
    let groups = size_of::<u32>();
    let far = groups + size_of_val(&Cursor::default().stored());
    let heads = far + size_of::<u32>() * edges;
    let mask = heads + head.len();
    let references = mask + masks.iter().map(Vec::len).sum::<usize>();
    let extra = references + edges;
    let len_of_data = (extra + PADDING + 1).div_ceil(size_of::<u32>());
    let mut data = <[u32]>::new_box_zeroed_with_elems(len_of_data).expect("room for a block");
    let bytes = data.as_mut_bytes();
    parallel::gather(masks, &mut bytes[mask..references]);
    // Every one is a target not used before.
    parallel::chunks(&mut bytes[references..extra], |_, part| part.fill(NEW));
    bytes[heads..mask].copy_from_slice(&head);
    let narrowed = parallel::items(&targets, |ids| {
        let narrowed: Vec<u32> = ids.iter().filter_map(|&id| narrow(id)).collect();
        (narrowed.len() == ids.len()).then_some(narrowed)
    });
    if let Some(narrowed) = narrowed.into_iter().collect::<Option<Vec<_>>>() {
        let slots = <[u32]>::mut_from_bytes(&mut bytes[far..heads]).expect("aligned");
        parallel::gather(narrowed, slots);
    } else {
        far_ids.extend(targets.into_iter().flatten());
    }
    let block = Block {
        first: 0,
        len: 1,
        data,
        groups,
        far,
        heads,
        references,
        extra,
        shapes: [shape].into(),
        written: Box::new([HEADED; SHAPE_CODES + 1]),
        repeats: Box::default(),
        gone: 0,
        edges: edges as u32,
        long_arrays: len >= LONG_ARRAY,
    };
    let extent = std::iter::once(Extent { code: 0, element: Some(0), len });
    (block, Ids::new(&[id], span, &extent, &mut ArrayLayout::default()))
}

/// The references of a block as they are written.
#[derive(Default)]
struct Written {
    references: Vec<u8>,
    extra: Vec<u8>,
    far_ids: Vec<u64>,
    repeats: Vec<u32>,
}

impl Written {
    fn clear(&mut self) {
        self.references.clear();
        self.extra.clear();
        self.far_ids.clear();
        self.repeats.clear();
    }

    /// Write a reference from `place` to another place of the block.
    #[inline]
    fn push_place(&mut self, place: u32, target: u32) {
        let near = target.wrapping_sub(place).wrapping_add(NEAR_BEFORE);
        let local = target.wrapping_sub(place).wrapping_add(LOCAL_BEFORE);
        if near < u32::from(NEAR_CODES) {
            self.references.push(near as u8);
        } else if local < 2 * LOCAL_BEFORE {
            self.references.push(LOCAL + (local >> 8) as u8);
            self.extra.push(local as u8);
        } else {
            self.references.push(PLACE);
            self.extra.extend_from_slice(&(target as u16).to_le_bytes());
        }
    }

    /// Write a reference to an object outside the block.
    #[inline]
    fn push_far(&mut self, far: &mut FarTable, id: u64) {
        let used = far.find(id);
        if used.id == 0 {
            *used = FarUse { id, slot: self.far_ids.len() as u32, repeat: ONCE };
            self.far_ids.push(id);
            self.references.push(NEW);
            far.count();
            return;
        }
        if used.repeat == ONCE {
            used.repeat = if self.repeats.len() < MAX_REPEATS { self.repeats.len() as u32 } else { NO_CODE };
            if used.repeat != NO_CODE {
                self.repeats.push(used.slot);
            }
        }
        let FarUse { slot, repeat, .. } = *used;
        if (repeat as usize) < SHORT_REPEATS {
            self.references.push(REPEAT + repeat as u8);
        } else if repeat != NO_CODE {
            let more = repeat - SHORT_REPEATS as u32;
            self.references.push(REPEAT_MORE + (more >> 8) as u8);
            self.extra.push(more as u8);
        } else if let Ok(slot) = u16::try_from(slot) {
            self.references.push(SLOT);
            self.extra.extend_from_slice(&slot.to_le_bytes());
        } else {
            self.references.push(WIDE_SLOT);
            self.extra.extend_from_slice(&slot.to_le_bytes());
        }
    }
}

/// Finds the place of an id among a block's own while it is built.
enum Local<'c> {
    /// Ascending ids close together: per eight steps of `1 << shift` bytes from `base`, the objects before
    /// them over a bit for each step.
    Cells { base: u64, cells: &'c [u32], shift: u32 },
    /// Any other ids.
    Map(FastMap<u64, u32>),
}

/// Steps per cell of [`Local::Cells`].
const CELL_STEPS: u64 = 8;
/// Ids this many steps apart on average, or closer, get cells.
const MAX_STEPS_PER_OBJECT: u64 = 128;

impl<'c> Local<'c> {
    /// `cells` is room to use.
    fn new(ids: &[u64], span: Option<Span>, cells: &'c mut Vec<u32>) -> Local<'c> {
        let close = |span: &Span| span.steps() <= MAX_STEPS_PER_OBJECT * ids.len() as u64;
        let Some(span) = span.filter(close) else {
            return Local::Map(ids.iter().copied().zip(0..).collect());
        };
        let (Span { base, shift, .. }, steps) = (span, span.steps());
        cells.clear();
        cells.resize(steps.div_ceil(CELL_STEPS) as usize, 0);
        for id in ids {
            let step = (id - base) >> shift;
            cells[(step / CELL_STEPS) as usize] |= 1 << (step % CELL_STEPS);
        }
        let mut before = 0;
        for cell in cells.iter_mut() {
            let here = u32::from(ONES[*cell as usize]);
            *cell |= before << CELL_STEPS;
            before += here;
        }
        Local::Cells { base, cells, shift }
    }

    #[inline]
    fn place(&self, id: u64) -> Option<u32> {
        match self {
            Local::Cells { base, cells, shift } => {
                let distance = id.wrapping_sub(*base);
                let step = distance >> shift;
                let cell = *cells.get(usize::try_from(step / CELL_STEPS).ok()?)?;
                let bit = 1u32 << (step % CELL_STEPS);
                if cell & bit == 0 || distance & ((1 << shift) - 1) != 0 {
                    return None;
                }
                Some((cell >> CELL_STEPS) + u32::from(ONES[(cell & (bit - 1)) as usize]))
            }
            Local::Map(map) => map.get(&id).copied(),
        }
    }
}
