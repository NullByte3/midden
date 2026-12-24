//! Wasted copies: Strings with equal contents, primitive arrays with equal
//! contents, and boxed primitives holding the same value.

use std::sync::atomic::Ordering::Relaxed;

use super::Heap;
use crate::blocks::Shape;
use crate::boxed::Tally;
use crate::classes::Classes;
use crate::dom::DominatorTree;
use crate::dump::{self, ArrayHashes, BlockHashes, Dump};
use crate::hprof::Ty;
use crate::objects::Objects;
use crate::parallel::{self, Lists};
use crate::store::Bits;
use crate::strings::string_array;

/// Primitive arrays sharing one content.
pub struct DuplicateGroup {
    /// The first of them, and its String when they are the arrays of Strings.
    pub array: u32,
    pub string: u32,
    pub hash: u64,
    pub count: u64,
    pub wasted: u64,
}

pub struct Duplicates {
    /// The groups that waste most, as many as were asked for, and how many there are.
    pub groups: Vec<DuplicateGroup>,
    pub repeated: u64,
    /// The bytes all of them waste.
    pub wasted: u64,
    /// Arrays in all, and different contents.
    pub arrays: u64,
    pub distinct: u64,
}

/// One boxed class and how often its values repeat.
pub struct BoxedRow {
    pub class: u32,
    pub instances: u64,
    pub distinct: u64,
    pub wasted: u64,
    /// `(value bits, instances)`, most repeated first.
    pub top: Vec<(u64, u64)>,
}

/// Primitive arrays with less data than this are not hashed for duplicates.
pub const MIN_ARRAY_DATA_BYTES: u32 = 16;
/// Data that never comes to [`MIN_ARRAY_DATA_BYTES`] with the padding of any size convention.
pub const MAX_UNHASHED_BYTES: u64 = 8;

const BOXED: [(&str, Ty); 8] = [
    ("java.lang.Integer", Ty::Int),
    ("java.lang.Long", Ty::Long),
    ("java.lang.Short", Ty::Short),
    ("java.lang.Byte", Ty::Byte),
    ("java.lang.Character", Ty::Char),
    ("java.lang.Boolean", Ty::Bool),
    ("java.lang.Float", Ty::Float),
    ("java.lang.Double", Ty::Double),
];

/// The boxed classes among `classes`: `(class, class id, value offset, type)`. The index pass tallies
/// their values with this too. `is_value` tells a field called `value` by its place.
pub fn boxed_classes(
    classes: &Classes,
    id_size: u32,
    is_value: impl Fn(usize) -> bool,
) -> Vec<(u32, u64, u32, Ty)> {
    let boxed = BOXED.iter().filter_map(|&(name, ty)| {
        let class = classes.named(name)?;
        let value = classes.field_offset(id_size, class, &is_value);
        let (offset, field_ty) = value.filter(|field| field.1 == ty)?;
        Some((class, classes[class as usize].id, offset, field_ty))
    });
    boxed.collect()
}

/// An array under the hash of its content, and the String it belongs to when it is one's.
#[derive(Clone, Copy, Default)]
struct Hashed {
    hash: u64,
    array: u32,
    string: u32,
}

/// Lists that arrays are spread over by hash: equal ones meet in one, and each is sorted on its own.
const LISTS: usize = 256;

fn list_of(hash: u64) -> usize {
    (hash >> 32) as usize % LISTS
}

/// Group the arrays by content and keep the `keep` groups that waste most. `size` is what one copy takes.
fn group(
    objects: &Objects,
    lists: &Lists<Hashed>,
    keep: usize,
    size: impl Fn(&Hashed) -> u64 + Sync,
) -> Duplicates {
    let most_first = |a: &DuplicateGroup, b: &DuplicateGroup| {
        b.wasted.cmp(&a.wasted).then_with(|| objects.order(a.array, b.array))
    };
    let cut = |groups: &mut Vec<DuplicateGroup>| {
        if groups.len() > keep {
            groups.select_nth_unstable_by(keep, most_first);
            groups.truncate(keep);
            groups.shrink_to_fit();
        }
    };
    let none = || Duplicates { groups: Vec::new(), repeated: 0, wasted: 0, arrays: 0, distinct: 0 };
    let all: Vec<usize> = (0..lists.len()).collect();
    let parts = parallel::items_with(&all, Vec::new, |hashed: &mut Vec<Hashed>, &list| {
        lists.copy(list, hashed);
        hashed.sort_unstable_by_key(|hashed| (hashed.hash, hashed.array));
        let mut part = none();
        for same in hashed.chunk_by(|a, b| a.hash == b.hash) {
            // Strings may share an array: it counts once.
            let count = same.chunk_by(|a, b| a.array == b.array).count() as u64;
            part.arrays += count;
            part.distinct += 1;
            if count > 1 {
                let order = |a: &&Hashed, b: &&Hashed| {
                    objects.order(a.array, b.array).then_with(|| objects.order(a.string, b.string))
                };
                let first = same.iter().min_by(order).expect("one at least");
                let wasted = (count - 1) * size(first);
                part.repeated += 1;
                part.wasted += wasted;
                let &Hashed { hash, array, string } = first;
                part.groups.push(DuplicateGroup { array, string, hash, count, wasted });
            }
        }
        cut(&mut part.groups);
        part
    });
    let mut all = none();
    for part in parts {
        all.repeated += part.repeated;
        all.wasted += part.wasted;
        all.arrays += part.arrays;
        all.distinct += part.distinct;
        all.groups.extend(part.groups);
    }
    cut(&mut all.groups);
    parallel::sort_by(&mut all.groups, most_first);
    all
}

/// The Strings by the hashes of their arrays. They are sorted out before the dominators are looked for, which
/// needs the room: only the hashes of arrays that belong to no String are kept.
pub struct Texts<'d> {
    objects: &'d Objects,
    hashes: &'d ArrayHashes,
    /// The arrays that belong to a String.
    owned: Bits,
    lists: Lists<Hashed>,
    /// Strings and their arrays whose String hash the index pass left out.
    left_out: Vec<(u32, u32)>,
}

impl<'d> Texts<'d> {
    /// Look at every String. With a baseline their arrays have a String hash, which is the one to group by.
    pub fn new(dump: &'d Dump, hashes: &'d ArrayHashes) -> Texts<'d> {
        let (objects, lists) = (&dump.objects, Lists::new(LISTS));
        let mut owned = Bits::new(objects.len());
        let marks = owned.atomics();
        let is_string = |shape: &Shape| shape.class == dump.string_class;
        let baseline = hashes.has_strings();
        let list = |at: usize| {
            let BlockHashes { places, contents, strings } = hashes.of(at);
            (places, if baseline { strings } else { contents })
        };
        let parts = objects.each_block(
            || (lists.sender(), Vec::new()),
            |(sender, near), at, block| {
                // Where the hash of each array of this block is, by place: most Strings are next to theirs.
                near.clear();
                near.resize(block.len(), usize::MAX);
                let (places, own) = list(at);
                (0..).zip(places).for_each(|(index, &place)| near[usize::from(place)] = index);
                let mut left_out = Vec::new();
                block.places_of(objects.shapes(), is_string, |place| {
                    let string = block.first + place;
                    let Some(array) = string_array(dump, string) else { return };
                    marks[array as usize / 64].fetch_or(1 << (array % 64), Relaxed);
                    let hash = if let Some(&index) = near.get(array.wrapping_sub(block.first) as usize) {
                        own.get(index).copied()
                    } else {
                        let other = objects.block_of(array);
                        let place = (array - objects.blocks()[other].first) as u16;
                        let (places, hashes) = list(other);
                        places.binary_search(&place).ok().map(|index| hashes[index])
                    };
                    match hash {
                        None | Some(0) => left_out.push((string, array)),
                        Some(hash) => sender.send(list_of(hash), Hashed { hash, array, string }),
                    }
                });
                left_out
            },
        );
        Texts { objects, hashes, owned, lists, left_out: parts.concat() }
    }

    /// The ids of the arrays whose String hash was left out.
    pub fn left_out(&self) -> Vec<u64> {
        self.left_out.iter().map(|&(_, array)| self.objects.id(array as usize)).collect()
    }

    /// The arrays that belong to a String, by object.
    pub fn into_owned(self) -> Bits {
        self.owned
    }

    /// Group the Strings, given the String hash and the grouping one of those left out by the array's id, and
    /// keep the `keep` biggest groups.
    pub fn duplicates(&mut self, keep: usize, hashes_of: impl Fn(u64) -> Option<[u64; 2]>) -> Duplicates {
        let objects = self.objects;
        {
            let mut sender = self.lists.sender();
            for &(string, array) in &self.left_out {
                if let Some([shown, content]) = hashes_of(objects.id(array as usize)) {
                    let hash = if self.hashes.has_strings() { shown } else { content };
                    sender.send(list_of(hash), Hashed { hash, array, string });
                }
            }
        }
        let bytes = |object: u32| u64::from(objects.shallow(object as usize));
        group(objects, &self.lists, keep, |hashed| bytes(hashed.array) + bytes(hashed.string))
    }
}

/// Group the live primitive arrays that are big enough by content, given the hashes of those that belong to
/// no String, and keep the `keep` biggest groups. Smaller arrays have no hash.
pub fn arrays(dump: &Dump, tree: &DominatorTree, hashes: &ArrayHashes, keep: usize) -> Duplicates {
    let (objects, lists) = (&dump.objects, Lists::new(LISTS));
    let least = dump.sizing.array_header + MIN_ARRAY_DATA_BYTES;
    objects.each_block(
        || (lists.sender(), Vec::new()),
        |(sender, sizes), at, block| {
            block.sizes(objects.shapes(), sizes);
            let hashes = hashes.of(at);
            for (&place, &hash) in hashes.places.iter().zip(hashes.contents) {
                if tree.is_live(at, u32::from(place)) && sizes[usize::from(place)] >= least {
                    let array = block.first + u32::from(place);
                    sender.send(list_of(hash), Hashed { hash, array, string: dump::NONE });
                }
            }
        },
    );
    group(objects, &lists, keep, |hashed| u64::from(objects.shallow(hashed.array as usize)))
}

impl Heap<'_> {
    /// The boxed classes present: `(class, class id, value offset, type)`.
    pub fn boxed_classes(&self) -> Vec<(u32, u64, u32, Ty)> {
        let Dump { classes, value_label, header, .. } = self.dump;
        boxed_classes(classes, header.id_size, |place| classes.field_at(place).name == *value_label)
    }

    /// The boxed classes with values that repeat, those that waste most first.
    pub fn boxed(&self) -> Vec<BoxedRow> {
        let rows = self.dump.boxed.iter().map(|tally| {
            // Every instance but one of each value is a copy.
            let shallow = u64::from(self.dump.classes[tally.class as usize].shallow);
            let &Tally { class, instances, distinct, ref top } = tally;
            BoxedRow {
                class,
                instances,
                distinct,
                wasted: (instances - distinct) * shallow,
                top: top.clone(),
            }
        });
        let mut rows: Vec<BoxedRow> = rows.filter(|row| row.wasted > 0).collect();
        rows.sort_by(|a, b| b.wasted.cmp(&a.wasted).then(a.class.cmp(&b.class)));
        rows
    }
}
