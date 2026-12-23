//! One sweep over the live objects for the classes that hold much of the heap: what references their
//! instances, and which classes dominate those.

use std::sync::atomic::Ordering::Relaxed;

use super::{Heap, Referrer};
use crate::blocks::{Block, Decoded, FAR, Shape};
use crate::dom::NO_PLACE;
use crate::dump::{FastMap, NONE};
use crate::graph::ARRAY_ELEMENT;
use crate::parallel;
use crate::store::{Bits, prefetch};

/// What a survey finds about one class.
#[derive(Default)]
pub struct Surveyed {
    /// Who references its instances, most references first.
    pub referrers: Vec<Referrer>,
    /// Its live instances by the class of what dominates each, `NONE` for the roots: how many, and the bytes
    /// they retain.
    pub dominators: ByOwner,
}

/// Instances by the class of what dominates them: how many, and the bytes they retain.
pub type ByOwner = FastMap<u32, (u64, u64)>;

/// The dominator classes up from some objects: `(class or NONE for the roots, bytes, bytes considered)`.
pub type Owners = Vec<(u32, u64, u64)>;

/// Up to this many classes have a counter for each reference of each shape; more share a map.
const MAX_COUNTED: u32 = 64;
/// Steps up the dominator tree that owners are followed at most.
const MAX_OWNERS: usize = 6;

/// The code of an object that is dead, or whose references are looked up one by one.
const APART: u8 = u8::MAX;

/// The counters of one shape's references.
#[derive(Clone, Copy, Default)]
struct Rows {
    /// The first reference's, and how much further each next one's is.
    first: u32,
    step: u32,
    /// That of the reference to the object right after.
    next: u32,
}

/// A worker's arrays, kept from block to block.
#[derive(Default)]
struct Scratch {
    decoded: Decoded,
    /// By target: which of the classes its object is of, or how many there are for none of them.
    slot: Vec<u32>,
    /// By place: the shape code of a live object, or [`APART`].
    code: Vec<u8>,
    counts: Vec<u32>,
    /// By class asked for, then the shape code of the dominator: instances, and the bytes they retain.
    near: Vec<[(u64, u64); 256]>,
}

/// References by the class asked for, the source's class and the label.
type References = FastMap<(u32, u32, u32), u64>;
/// Instances by the class asked for and the dominator's class: how many, and the bytes they retain.
type Dominators = FastMap<(u32, u32), (u64, u64)>;

/// The classes a sweep asks for.
struct Asked<'h, 'a> {
    heap: &'h Heap<'a>,
    /// By class: its number among those asked for, or `count`.
    slot_of: Vec<u32>,
    count: u32,
    /// The same by block and shape code, `NONE` for the code of shapes written out.
    slot_by_code: Vec<[u32; 256]>,
}

impl Heap<'_> {
    /// Look at every live instance of these classes and every reference to one.
    pub fn survey(&self, classes: &[u32]) -> Vec<Surveyed> {
        let dominators = self.dominators_of_classes(classes);
        let found = self.referrers_of_classes(classes).into_iter().zip(dominators);
        found.map(|(referrers, dominators)| Surveyed { referrers, dominators }).collect()
    }

    /// The live instances of each of these classes by the class of what dominates them, as
    /// [`Surveyed::dominators`] has it.
    pub fn dominators_of_classes(&self, classes: &[u32]) -> Vec<ByOwner> {
        let mut out: Vec<ByOwner> = classes.iter().map(|_| ByOwner::default()).collect();
        for part in self.sweep(classes, |asked, scratch, at, block, found: &mut Dominators| {
            asked.dominators(at, block, scratch, found);
        }) {
            for ((slot, class), (count, bytes)) in part {
                let sums = out[slot as usize].entry(class).or_default();
                *sums = (sums.0 + count, sums.1 + bytes);
            }
        }
        out
    }

    /// Who references the live instances of each of these classes, most references first.
    pub fn referrers_of_classes(&self, classes: &[u32]) -> Vec<Vec<Referrer>> {
        let mut references = References::default();
        for part in self.sweep(classes, |asked, scratch, at, block, found: &mut References| {
            asked.references(at, block, scratch, found);
        }) {
            for (key, count) in part {
                *references.entry(key).or_default() += count;
            }
        }
        let mut out: Vec<Vec<Referrer>> = classes.iter().map(|_| Vec::new()).collect();
        for ((slot, class, label), count) in references {
            out[slot as usize].push(Referrer { class, label, count });
        }
        for referrers in &mut out {
            Referrer::sort(referrers);
        }
        out
    }

    /// Have `look` go over every block for these classes; what each worker found.
    fn sweep<T: Default + Send>(
        &self,
        classes: &[u32],
        look: impl Fn(&Asked, &mut Scratch, usize, &Block, &mut T) + Sync,
    ) -> Vec<T> {
        if classes.is_empty() {
            return Vec::new();
        }
        let (asked, objects) = (Asked::new(self, classes), &self.dump.objects);
        let start = || (Scratch::default(), T::default());
        let parts = parallel::fold(&objects.places(), start, |(scratch, found), &at| {
            look(&asked, scratch, at, &objects.blocks()[at], found);
        });
        parts.into_iter().map(|(_, found)| found).collect()
    }

    /// Walk up the dominator tree from the instances of each of these classes, keeping the class that owns
    /// the most bytes per level. Instances dominated by their own class are skipped: "Object[] ←
    /// `ArrayList`", not "Node ← Node".
    pub fn owners_of(&self, classes: &[(u32, &ByOwner)]) -> Vec<Owners> {
        // The first level is known.
        let mut out: Vec<Owners> = classes
            .iter()
            .map(|(class, dominators)| {
                let others = dominators.iter().filter(|&(above, _)| above != class);
                heaviest(others.map(|(&above, &(_, bytes))| (above, bytes))).into_iter().collect()
            })
            .collect();
        let first: Vec<(u32, u32)> = classes
            .iter()
            .zip(&out)
            .map(|((class, _), owners)| (*class, owners.first().map_or(NONE, |own| own.0)))
            .collect();
        let mut listed = Bits::new(self.dump.objects.len());
        for (owners, current) in out.iter_mut().zip(self.dominators_among(&first, &mut listed)) {
            self.follow_owners(owners, current, &mut listed);
        }
        out
    }

    /// For each class and dominator class: the live instances of the one that dominate an instance of the
    /// other, each once.
    fn dominators_among(&self, classes: &[(u32, u32)], listed: &mut Bits) -> Vec<Vec<u32>> {
        let objects = &self.dump.objects;
        let shapes = objects.shapes();
        let wanted: FastMap<u32, usize> = classes
            .iter()
            .enumerate()
            .filter(|(_, (_, above))| *above != NONE)
            .map(|(slot, &(class, _))| (class, slot))
            .collect();
        if wanted.is_empty() {
            return vec![Vec::new(); classes.len()];
        }
        let parts = objects.each_of(
            |shape| wanted.contains_key(&shape.class),
            || vec![Vec::new(); classes.len()],
            |found: &mut Vec<Vec<u32>>, at, object| {
                let block = &objects.blocks()[at];
                let slot = wanted[&block.shape(shapes, object - block.first).class];
                let above = self.dominators.above_in(at, block.first, object);
                // One dominator often has many of them in a row.
                if above < self.graph.root
                    && found[slot].last() != Some(&above)
                    && self.class(above) == classes[slot].1
                {
                    found[slot].push(above);
                }
            },
        );
        let mut parts = parts;
        (0..classes.len())
            .map(|slot| {
                let lists: Vec<Vec<u32>> =
                    parts.iter_mut().map(|part| std::mem::take(&mut part[slot])).collect();
                each_once(&lists, listed)
            })
            .collect()
    }

    /// Go on up the dominator tree from `current`, the objects of the class `owners` has last.
    fn follow_owners(&self, owners: &mut Owners, mut current: Vec<u32>, listed: &mut Bits) {
        let class_of = |above: u32| if above == self.graph.root { NONE } else { self.class(above) };
        while !current.is_empty() && owners.len() < MAX_OWNERS {
            let parts = parallel::some(current.len(), |lo, hi| {
                let mut bytes: FastMap<u32, u64> = FastMap::default();
                let (mut last, mut class) = (NONE, NONE);
                let above = current[lo..hi].iter().map(|&object| {
                    let above = self.dominator(object);
                    if above != last {
                        (last, class) = (above, class_of(above));
                    }
                    *bytes.entry(class).or_default() += self.retained(object);
                    (above, class)
                });
                (above.collect::<Vec<_>>(), bytes)
            });
            let mut bytes: FastMap<u32, u64> = FastMap::default();
            for (class, sum) in parts.iter().flat_map(|(_, bytes)| bytes) {
                *bytes.entry(*class).or_default() += sum;
            }
            let Some(owner) = heaviest(bytes.into_iter()) else { return };
            owners.push(owner);
            if owner.0 == NONE {
                return;
            }
            let above = parts.iter().flat_map(|(above, _)| above).filter(|&&(_, class)| class == owner.0);
            let above: Vec<u32> = above.map(|&(above, _)| above).collect();
            current = each_once(&[above], listed);
        }
    }
}

/// Objects a worker looks at in a row.
const LISTED: usize = 1 << 14;

/// The objects of these lists, each once. `listed` has a bit for every object, none of them set before or
/// after.
fn each_once(lists: &[Vec<u32>], listed: &mut Bits) -> Vec<u32> {
    let listed = listed.atomics();
    let some: Vec<&[u32]> = lists.iter().flat_map(|list| list.chunks(LISTED)).collect();
    let parts = parallel::items(&some, |objects| {
        let new = objects.iter().copied().filter(|&object| {
            let bit = 1 << (object % 64);
            listed[object as usize / 64].fetch_or(bit, Relaxed) & bit == 0
        });
        new.collect::<Vec<_>>()
    });
    let once = parts.concat();
    for &object in &once {
        listed[object as usize / 64].store(0, Relaxed);
    }
    once
}

/// The class with the most bytes, its bytes, and those of all.
fn heaviest(classes: impl Iterator<Item = (u32, u64)>) -> Option<(u32, u64, u64)> {
    let mut total = 0;
    let most = classes.inspect(|&(_, bytes)| total += bytes).max_by_key(|&(class, bytes)| (bytes, class));
    most.map(|(class, bytes)| (class, bytes, total))
}

impl<'h, 'a> Asked<'h, 'a> {
    fn new(heap: &'h Heap<'a>, classes: &[u32]) -> Asked<'h, 'a> {
        let (count, objects) = (classes.len() as u32, &heap.dump.objects);
        let mut slot_of = vec![count; heap.dump.classes.len()];
        for (slot, &class) in (0..).zip(classes) {
            slot_of[class as usize] = slot;
        }
        let by_code = |shape: &Shape| slot_of[shape.class as usize];
        let slot_by_code =
            objects.blocks().iter().map(|block| block.by_code(objects.shapes(), by_code, NONE)).collect();
        Asked { heap, slot_of, count, slot_by_code }
    }

    /// Fill `slot` for the objects of `block`, the one at `at`; whether one is of the classes.
    fn find_own_slots(&self, at: usize, block: &Block, slot: &mut Vec<u32>) -> bool {
        let (shapes, by_code) = (self.heap.dump.objects.shapes(), &self.slot_by_code[at]);
        slot.clear();
        if by_code.iter().all(|&slot| slot == self.count) {
            slot.resize(block.len(), self.count);
            return false;
        }
        slot.extend((0u32..).zip(block.codes()).map(|(place, &code)| match by_code[usize::from(code)] {
            NONE => self.slot_of[block.shape(shapes, place).class as usize],
            slot => slot,
        }));
        true
    }

    /// Fill `slot` for the targets of `block`, the one at `at`.
    fn find_slots(&self, at: usize, block: &Block, slot: &mut Vec<u32>) {
        self.find_own_slots(at, block, slot);
        slot.resize(FAR as usize, self.count);
        let blocks = self.heap.dump.objects.blocks();
        let touch = |at: usize, place: u32| prefetch(&blocks[at].codes()[place as usize]);
        let far = |at: usize, place| self.slot_at(at, place);
        self.heap.dump.objects.look_up_far(block.far(), self.count, touch, far, slot);
    }

    /// The number of the class of the object at `place` of the block at `at`.
    #[inline]
    fn slot_at(&self, at: usize, place: u32) -> u32 {
        let objects = &self.heap.dump.objects;
        let block = &objects.blocks()[at];
        match self.slot_by_code[at][usize::from(block.codes()[place as usize])] {
            NONE => self.slot_of[block.shape(objects.shapes(), place).class as usize],
            slot => slot,
        }
    }

    /// Add the references that live objects of `block` have to instances of the classes.
    fn references(&self, at: usize, block: &Block, scratch: &mut Scratch, found: &mut References) {
        let shapes = self.heap.dump.objects.shapes();
        let Scratch { decoded, slot, code, counts, .. } = scratch;
        self.find_slots(at, block, slot);
        if slot.iter().all(|&slot| slot == self.count) {
            return;
        }
        // The references of each shape have a row of counters each. The first row takes what is not counted.
        let mut labels: Vec<(u32, u32)> = vec![(NONE, NONE)];
        let whole = block.gone() == 0;
        let rows = block.by_code(
            shapes,
            |shape| {
                let (written, next) = shapes.labels_in_order(shape).filter(|_| whole)?;
                let first = labels.len() as u32;
                labels.extend(written.chain(next).map(|label| (shape.class, label)));
                let next = if next.is_some() { labels.len() as u32 - 1 } else { 0 };
                Some(Rows { first, step: u32::from(!shape.is_array()), next })
            },
            None,
        );
        let live = |place: u32| self.heap.dominators.is_live(at, place);
        code.clear();
        code.extend((0u32..).zip(block.codes()).map(|(place, &code)| {
            if rows[usize::from(code)].is_some() && live(place) { code } else { APART }
        }));
        block.decode_references(shapes, decoded);
        let rows = rows.map(Option::unwrap_or_default);
        let width = self.count + 1;
        let mut add = |counter: u32, count: u64| {
            let (row, slot) = ((counter / width) as usize, counter % width);
            if row != 0 && slot != self.count && count > 0 {
                let (class, label) = labels[row];
                *found.entry((slot, class, label)).or_default() += count;
            }
        };
        if self.count <= MAX_COUNTED {
            counts.clear();
            counts.resize(labels.len() * width as usize, 0);
            each_counter(decoded, code, &rows, slot, width, |counter| counts[counter as usize] += 1);
            (0..).zip(&*counts).for_each(|(counter, &count)| add(counter, u64::from(count)));
        } else {
            let mut counts: FastMap<u32, u64> = FastMap::default();
            each_counter(decoded, code, &rows, slot, width, |counter| {
                *counts.entry(counter).or_default() += 1;
            });
            for (counter, count) in counts {
                add(counter, count);
            }
        }
        // The rest one by one.
        let mut add = |source: (u32, u32), slot: u32, label: u32| {
            if slot != self.count {
                let label = if label & ARRAY_ELEMENT != 0 { ARRAY_ELEMENT } else { label | source.1 };
                *found.entry((slot, source.0, label)).or_default() += 1;
            }
        };
        if whole {
            for apart in decoded.apart.iter().filter(|apart| live(u32::from(apart.place))) {
                let (shape, references) = block.labelled(shapes, decoded, apart);
                let mut wanted =
                    references.filter(|&(target, _)| slot[target as usize] != self.count).peekable();
                if wanted.peek().is_some() {
                    let source = self.heap.source(block.first + u32::from(apart.place), shape);
                    wanted.for_each(|(target, label)| add(source, slot[target as usize], label));
                }
            }
            return;
        }
        let objects = &self.heap.dump.objects;
        for place in (0..block.len() as u32).filter(|&place| live(place)) {
            let source = self.heap.source(block.first + place, block.shape(shapes, place));
            for (target, label) in block.edges(shapes, place) {
                let at = objects.block_of(target);
                add(source, self.slot_at(at, target - objects.blocks()[at].first), label);
            }
        }
    }

    /// Add the live instances of the classes in `block`, by the class of what dominates them.
    fn dominators(&self, at: usize, block: &Block, scratch: &mut Scratch, found: &mut Dominators) {
        let (tree, objects) = (&self.heap.dominators, &self.heap.dump.objects);
        let (codes, Scratch { slot, near, .. }) = (block.codes(), scratch);
        if !self.find_own_slots(at, block, slot) {
            return;
        }
        let class_of = block.by_code(objects.shapes(), |shape| shape.class, NONE);
        let mut add = |slot: u32, class: u32, (count, bytes): (u64, u64)| {
            let sums = found.entry((slot, class)).or_default();
            *sums = (sums.0 + count, sums.1 + bytes);
        };
        // Most have their dominator in the block: those are summed up by its shape code.
        let dense = self.count <= MAX_COUNTED;
        near.clear();
        near.resize(if dense { self.count as usize } else { 0 }, [(0, 0); 256]);
        for (row, units) in tree.rows(at) {
            let slot = slot[usize::from(row.place)];
            if slot == self.count {
                continue;
            }
            let object = block.first + u32::from(row.place);
            let bytes = tree.bytes_of(objects, block, object, units);
            if row.above == NO_PLACE {
                let owner = tree.owner_of_root(at, row.place);
                add(
                    slot,
                    if owner == self.heap.graph.root { NONE } else { self.heap.class(owner) },
                    (1, bytes),
                );
                continue;
            }
            let code = usize::from(codes[usize::from(row.above)]);
            if dense && class_of[code] != NONE {
                let sums = &mut near[slot as usize][code];
                *sums = (sums.0 + 1, sums.1 + bytes);
            } else {
                add(slot, block.shape(objects.shapes(), u32::from(row.above)).class, (1, bytes));
            }
        }
        for (slot, sums) in (0..).zip(&*near) {
            for (&class, &sums) in class_of.iter().zip(sums).filter(|(_, sums)| sums.0 > 0) {
                add(slot, class, sums);
            }
        }
    }
}

/// Call `count` with the counter of each reference of a block.
#[inline]
fn each_counter(
    decoded: &Decoded,
    code: &[u8],
    rows: &[Rows; 256],
    slot: &[u32],
    width: u32,
    mut count: impl FnMut(u32),
) {
    let (written, nexts) = decoded.pairs_apart();
    // Which of its object's references each is.
    let (mut source, mut nth) = (u16::MAX, 0);
    for (from, to) in written {
        nth = if from == source { nth + 1 } else { 0 };
        source = from;
        let rows = rows[usize::from(code[usize::from(from)])];
        count((rows.first + nth * rows.step) * width + slot[to as usize]);
    }
    for (from, to) in nexts {
        let rows = rows[usize::from(code[usize::from(from)])];
        count(rows.next * width + slot[to as usize]);
    }
}
