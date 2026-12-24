//! One sweep over the live objects for what the report asks of every class: how many are alive, and the bytes
//! its instances retain, those under another instance left out. That is the shallow size of every object
//! that is of the class or has one above it.
//!
//! So each object needs to know the classes above it. Few combinations occur: each is kept once and has a
//! number, and an object's class turns the number for what is above it into the one for what is below.

use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;

use super::queries::Flow;
use super::{DominatorTree, NO_PLACE, NONE, ROOT};
use crate::blocks::Block;
use crate::dump::FastMap;
use crate::hash::GOLDEN_RATIO;
use crate::objects::Objects;
use crate::parallel;
use crate::store::Column;

/// Sets of classes, each once.
#[derive(Default)]
pub struct ClassSets {
    sets: Vec<Set>,
    /// The members of all sets, one after another: no set takes an allocation of its own.
    members: Vec<u32>,
    by_hash: FastMap<u64, u32>,
}

#[derive(Clone, Copy)]
struct Set {
    /// Where its members are, ascending.
    start: u32,
    len: u32,
    /// Does not depend on the order they were added in.
    hash: u64,
}

/// The number of the set without members.
pub const EMPTY: u32 = 0;

/// Spread a class over all 64 bits, for the hash of a set.
fn mix(class: u32) -> u64 {
    let mixed = (u64::from(class) + 1).wrapping_mul(GOLDEN_RATIO);
    let mixed = (mixed ^ mixed >> 32).wrapping_mul(GOLDEN_RATIO);
    mixed ^ mixed >> 29
}

impl ClassSets {
    /// Only the set without members.
    fn new() -> ClassSets {
        let mut sets = ClassSets::default();
        sets.close(0, 0, EMPTY);
        sets
    }

    fn members(&self, set: u32) -> &[u32] {
        let Set { start, len, .. } = self.sets[set as usize];
        &self.members[start as usize..][..len as usize]
    }

    /// The set `number`: the members added since there were `start`.
    fn close(&mut self, start: usize, hash: u64, number: u32) -> u32 {
        self.sets.push(Set { start: start as u32, len: (self.members.len() - start) as u32, hash });
        self.by_hash.insert(hash, number);
        number
    }

    /// The set of what is in either.
    fn union(&mut self, a: u32, b: u32) -> u32 {
        if a == b || b == EMPTY {
            return a;
        }
        let mut both = [self.members(a), self.members(b)].concat();
        both.sort_unstable();
        both.dedup();
        let hash = both.iter().fold(0, |hash, &class| hash ^ mix(class));
        if let Some(&set) = self.by_hash.get(&hash) {
            return set;
        }
        let start = self.members.len();
        self.members.extend_from_slice(&both);
        self.close(start, hash, self.sets.len() as u32)
    }
}

/// Turns the set above an object into the one below it.
pub trait Successors {
    /// The set with `class` in it, and whether it was there already.
    fn with(&mut self, set: u32, class: u32) -> (u32, bool);
}

/// The sets while the workers add to them.
pub struct Sets(Mutex<ClassSets>);

impl Sets {
    pub fn new() -> Sets {
        Sets(Mutex::new(ClassSets::new()))
    }

    pub fn finish(self) -> ClassSets {
        self.0.into_inner().expect("no panic with the sets")
    }
}

impl Successors for &Sets {
    fn with(&mut self, set: u32, class: u32) -> (u32, bool) {
        let mut sets = self.0.lock().expect("no panic with the sets");
        let Set { start, len, hash } = sets.sets[set as usize];
        let Err(at) = sets.members(set).binary_search(&class) else { return (set, true) };
        let hash = hash ^ mix(class);
        if let Some(&known) = sets.by_hash.get(&hash) {
            return (known, false);
        }
        let (from, start) = (start as usize, sets.members.len());
        sets.members.extend_from_within(from..from + at);
        sets.members.push(class);
        sets.members.extend_from_within(from + at..from + len as usize);
        let number = sets.sets.len() as u32;
        (sets.close(start, hash, number), false)
    }
}

/// The finished sets, and what one worker adds to them for itself.
struct Own<'a> {
    shared: &'a ClassSets,
    added: ClassSets,
}

impl Own<'_> {
    /// The set's place among those added, `None` for a shared one.
    fn added(&self, set: u32) -> Option<u32> {
        set.checked_sub(self.shared.sets.len() as u32)
    }

    fn members(&self, set: u32) -> &[u32] {
        self.added(set).map_or_else(|| self.shared.members(set), |set| self.added.members(set))
    }
}

impl Successors for Own<'_> {
    fn with(&mut self, set: u32, class: u32) -> (u32, bool) {
        let members = self.members(set);
        let Err(at) = members.binary_search(&class) else { return (set, true) };
        let sets = self.added(set).map_or(&self.shared.sets[..], |_| &self.added.sets);
        let hash = sets[self.added(set).unwrap_or(set) as usize].hash ^ mix(class);
        if let Some(&known) = self.shared.by_hash.get(&hash).or_else(|| self.added.by_hash.get(&hash)) {
            return (known, false);
        }
        let start = self.added.members.len();
        if let Some(set) = self.added(set) {
            let Set { start: from, len, .. } = self.added.sets[set as usize];
            let from = from as usize;
            self.added.members.extend_from_within(from..from + at);
            self.added.members.push(class);
            self.added.members.extend_from_within(from + at..from + len as usize);
        } else {
            let (before, after) = self.shared.members(set).split_at(at);
            self.added.members.extend_from_slice(before);
            self.added.members.push(class);
            self.added.members.extend_from_slice(after);
        }
        let number = (self.shared.sets.len() + self.added.sets.len()) as u32;
        (self.added.close(start, hash, number), false)
    }
}

/// Steps from one set to the next that a worker keeps at hand, by their hash, and all that it keeps before
/// starting over.
const RECENT: usize = 1 << 12;
const MOST_KNOWN: usize = 1 << 16;

fn key(set: u32, class: u32) -> u64 {
    u64::from(set) << 32 | u64::from(class)
}

/// Where a step is among the recent ones.
#[inline]
fn slot(key: u64) -> usize {
    (key.wrapping_mul(GOLDEN_RATIO) >> (u64::BITS - RECENT.trailing_zeros())) as usize
}

/// A worker's copy of the steps it took: from a set, by a class, to the set with the class.
pub struct Steps<S> {
    sets: S,
    recent: Vec<(u64, u32)>,
    known: FastMap<u64, u32>,
}

impl<S: Successors> Steps<S> {
    pub fn new(sets: S) -> Steps<S> {
        Steps { sets, recent: vec![(u64::MAX, 0); RECENT], known: FastMap::default() }
    }

    /// The set with `class` in it.
    #[inline]
    pub fn next(&mut self, set: u32, class: u32) -> u32 {
        let key = key(set, class);
        let recent = &mut self.recent[slot(key)];
        if recent.0 != key {
            if self.known.len() >= MOST_KNOWN {
                self.known.clear();
            }
            *recent = (key, *self.known.entry(key).or_insert_with(|| self.sets.with(set, class).0));
        }
        recent.1
    }
}

/// Classes put into groups: the group of each class, and how many there are.
#[derive(Clone, Copy)]
pub struct Grouping<'a> {
    pub of: &'a [u32],
    pub groups: usize,
}

/// What the live objects of each class add up to.
pub struct Census {
    /// By class: live instances, and the bytes retained by those not under another.
    pub live: Vec<u64>,
    pub retained: Vec<u64>,
    /// By grouping and group: the bytes retained by the instances of its classes not under another of them.
    pub grouped: Vec<Vec<u64>>,
}

/// The objects of one class right under one set of classes.
#[derive(Clone, Copy)]
struct Sums {
    key: u64,
    count: u64,
    bytes: u64,
}

/// A worker's share of the census.
struct Counter<'a> {
    groupings: &'a [Grouping<'a>],
    steps: Steps<Own<'a>>,
    flow: Flow<u32>,
    sizes: Vec<u32>,
    recent: Vec<Sums>,
    census: Census,
    /// By set: the bytes of the objects right under it.
    under: Vec<u64>,
}

/// What a flow of sets starts from.
const UNKNOWN: u32 = u32::MAX;

impl<'a> Counter<'a> {
    fn new(sets: &'a ClassSets, classes: usize, groupings: &'a [Grouping<'a>]) -> Counter<'a> {
        let zeroes = |groups| vec![0; groups];
        Counter {
            groupings,
            steps: Steps::new(Own { shared: sets, added: ClassSets::default() }),
            flow: Flow::default(),
            sizes: Vec::new(),
            recent: vec![Sums { key: u64::MAX, count: 0, bytes: 0 }; RECENT],
            census: Census {
                live: zeroes(classes),
                retained: zeroes(classes),
                grouped: groupings.iter().map(|grouping| zeroes(grouping.groups)).collect(),
            },
            under: Vec::new(),
        }
    }

    /// Count the live objects of the block at `at`.
    fn count(&mut self, tree: &DominatorTree, objects: &Objects, at: usize, block: &Block) {
        let shapes = objects.shapes();
        block.sizes(shapes, &mut self.sizes);
        let class_of = block.by_code(shapes, |shape| shape.class, NONE);
        let class_at = |place: u16| match class_of[usize::from(block.codes()[usize::from(place)])] {
            NONE => block.shape(shapes, u32::from(place)).class,
            class => class,
        };
        // Often many in a row have the same dominator.
        let (mut above, mut under) = (NO_PLACE, 0);
        let mut flow = std::mem::take(&mut self.flow);
        flow.run(
            tree,
            at,
            UNKNOWN,
            |number| tree.sets_above[number as usize],
            |row, set| {
                // `set` has the classes above the dominator, or above the object itself when it is a root.
                let set = if row.above == NO_PLACE {
                    set
                } else {
                    if row.above != above {
                        (above, under) = (row.above, self.steps.next(set, class_at(row.above)));
                    }
                    under
                };
                let key = key(set, class_at(row.place));
                let sums = &mut self.recent[slot(key)];
                if sums.key != key {
                    let done = std::mem::replace(sums, Sums { key, count: 0, bytes: 0 });
                    self.add(done);
                }
                let sums = &mut self.recent[slot(key)];
                sums.count += 1;
                sums.bytes += u64::from(self.sizes[usize::from(row.place)]);
                set
            },
        );
        self.flow = flow;
    }

    /// Take in the objects of a class under a set.
    fn add(&mut self, Sums { key, count, bytes }: Sums) {
        if count == 0 {
            return;
        }
        let (set, class) = ((key >> 32) as u32, key as u32);
        if self.under.len() <= set as usize {
            self.under.resize(set as usize + 1, 0);
        }
        self.under[set as usize] += bytes;
        self.census.live[class as usize] += count;
        // What the classes of the set retain of them comes with the rest under the set.
        let members = self.steps.sets.members(set);
        if members.binary_search(&class).is_err() {
            self.census.retained[class as usize] += bytes;
        }
        for (grouping, grouped) in self.groupings.iter().zip(&mut self.census.grouped) {
            let group = grouping.of[class as usize];
            if members.iter().all(|&class| grouping.of[class as usize] != group) {
                grouped[group as usize] += bytes;
            }
        }
    }

    /// Hand out what is under each set to its classes.
    fn finish(mut self) -> Census {
        for sums in std::mem::take(&mut self.recent) {
            self.add(sums);
        }
        let mut groups = Vec::new();
        for (set, bytes) in (0u32..).zip(&self.under).filter(|&(_, &bytes)| bytes > 0) {
            let members = self.steps.sets.members(set);
            for &class in members {
                self.census.retained[class as usize] += bytes;
            }
            for (grouping, grouped) in self.groupings.iter().zip(&mut self.census.grouped) {
                groups.clear();
                groups.extend(members.iter().map(|&class| grouping.of[class as usize]));
                groups.sort_unstable();
                groups.dedup();
                for &group in &groups {
                    grouped[group as usize] += bytes;
                }
            }
        }
        self.census
    }
}

impl DominatorTree {
    /// Count every live object.
    pub fn census(&self, objects: &Objects, classes: usize, groupings: &[Grouping]) -> Census {
        let counters = parallel::fold(
            &objects.places(),
            || Counter::new(&self.sets, classes, groupings),
            |counter, &at| counter.count(self, objects, at, &objects.blocks()[at]),
        );
        let add =
            |to: &mut Vec<u64>, from: Vec<u64>| to.iter_mut().zip(from).for_each(|(to, from)| *to += from);
        let mut parts = parallel::each(counters, Counter::finish).into_iter();
        let mut census = parts.next().expect("one worker at least");
        for part in parts {
            add(&mut census.live, part.live);
            add(&mut census.retained, part.retained);
            census.grouped.iter_mut().zip(part.grouped).for_each(|(to, from)| add(to, from));
        }
        census
    }

    /// Drop the classes above the trees: only the census needs them.
    pub fn drop_sets(&mut self) {
        self.sets_above = Column::default();
        self.sets = ClassSets::default();
    }
}

/// Turn the classes from each tree's owner up to the root of the owner's tree into everything above the
/// tree's root, by way of `above`.
pub fn complete(sets: &Sets, path_sets: &mut Column<u32>, above: &[u32]) {
    const DONE: u32 = 1 << 31;
    let entries = path_sets.atomics();
    parallel::ranges(entries.len(), |lo, hi| {
        let mut unions: FastMap<u64, u32> = FastMap::default();
        let mut path = Vec::new();
        for tree in lo as u32..hi as u32 {
            // Up to a tree that is done, or one only the roots dominate; then back down.
            let mut at = tree;
            let mut set = loop {
                let entry = entries[at as usize].load(Relaxed);
                if entry & DONE != 0 {
                    break entry & !DONE;
                }
                if above[at as usize] >= ROOT {
                    entries[at as usize].store(DONE | EMPTY, Relaxed);
                    break EMPTY;
                }
                path.push((at, entry));
                at = above[at as usize];
            };
            while let Some((at, own)) = path.pop() {
                set = *unions
                    .entry(u64::from(set) << 32 | u64::from(own))
                    .or_insert_with(|| sets.0.lock().expect("no panic with the sets").union(set, own));
                entries[at as usize].store(DONE | set, Relaxed);
            }
        }
    });
    parallel::chunks(path_sets, |_, part| part.iter_mut().for_each(|entry| *entry &= !DONE));
}
