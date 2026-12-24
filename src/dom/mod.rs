//! Liveness, retained sizes and the dominator tree. `d` dominates `o` when every root path to `o` passes
//! through `d`; the bytes under `d` are its retained size. Each block links its own objects into trees, the
//! trees are joined up by semi-NCA, and each block then finds which of its objects the others hang from.
//!
//! What a step needs is dropped before the next one: [`dominators`] finds the tree, [`DominatorTree::census`]
//! sums the classes up, and [`DominatorTree::weigh`] adds up what each object retains.

mod bytes;
mod census;
mod planting;
mod queries;
mod regions;
mod solver;
#[cfg(test)]
mod tests;
mod trees;

use std::cmp::{Ordering, Reverse};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use super::blocks::{Block, GONE};
use super::dump::{Dump, FastMap};
use super::graph::Graph;
use super::objects::Objects;
use super::parallel::{self, Lists};
use super::store::{Bits, Column};
use bytes::Bytes;
pub use census::{Census, Grouping};
use census::{ClassSets, EMPTY, Sets, Steps};
use planting::Trees;
use queries::Hooked;
pub use regions::Spare;
use regions::Units;
use trees::{Above, Finished, Kept, Outcome, Roots, Scales, Settled, UNIT, Weighed, Workspace};
pub use trees::{NO_PLACE, Row};

pub const NONE: u32 = u32::MAX;
/// The roots themselves, as what dominates a tree.
const ROOT: u32 = NONE - 1;

/// Dominator chains are cut at this length, so a corrupt tree cannot loop.
const MAX_CHAIN_LEN: usize = 50_000_000;

/// The dominator tree over the reachable objects, plus retained sizes.
pub struct DominatorTree {
    /// By object where its dominator is: see [`Settled`].
    ups: Bytes<u16>,
    /// By object what it retains, once they are weighed: see [`Kept`].
    keeps: Bytes<u32>,
    /// The first object of each block, then the end.
    firsts: Vec<usize>,
    /// By block: the roots of its trees.
    roots: Vec<Roots>,
    /// What dominates the root of each tree: an object, the graph root, or `NONE` if nothing reaches it.
    owners: Column<u32>,
    /// By tree: the units its root retains, until all objects are weighed.
    units: Units,
    hooked: OnceLock<Hooked>,
    /// By tree: which classes are above its root, as a number among `sets`, until the census is done.
    sets_above: Column<u32>,
    sets: ClassSets,
    /// Objects retaining more units than four bytes hold.
    huge: FastMap<u32, u64>,
    /// Objects dominating arrays too big for their size to be a whole number of units, and how many.
    odd: FastMap<u32, u32>,
    /// Objects dominated by the roots alone: the first [`TOP_SORTED`] by the bytes they retain, most first,
    /// then the rest.
    top_level: Vec<u32>,
    /// The same with all of them sorted, once a report asks for more.
    top_sorted: OnceLock<Vec<u32>>,
    /// The graph root's index.
    root: u32,
    /// Objects a root reaches, and their shallow bytes.
    pub reached: u64,
    pub reached_bytes: u64,
}

impl DominatorTree {
    /// The dominators of the objects of the block at `at`.
    #[inline]
    fn settled(&self, at: usize) -> Settled<'_> {
        Settled(self.ups.part(self.firsts[at], self.firsts[at + 1]))
    }

    /// What the objects of the block at `at` retain.
    #[inline]
    fn kept(&self, at: usize) -> Kept<'_> {
        Kept(self.keeps.part(self.firsts[at], self.firsts[at + 1]))
    }

    /// The dominator of an object: the graph root for a top-level one, `NONE` if unreachable.
    pub fn above(&self, objects: &Objects, object: u32) -> u32 {
        let block = objects.block_of(object);
        self.above_in(block, objects.blocks()[block].first, object)
    }

    /// [`DominatorTree::above`] for an object of the block at `block`, whose first object is `first`.
    #[inline]
    pub fn above_in(&self, block: usize, first: u32, object: u32) -> u32 {
        match self.settled(block).above(object - first) {
            Above::Nothing => NONE,
            Above::Place(place) => first + place,
            Above::Root => self.owner_of_root(block, (object - first) as u16),
        }
    }

    /// The dominator of the root of the tree at `place` of a block.
    pub fn owner_of_root(&self, at: usize, place: u16) -> u32 {
        self.owners[self.tree_at(at, place) as usize]
    }

    /// The number of the tree whose root is at `place` of a block.
    #[inline]
    fn tree_at(&self, at: usize, place: u16) -> u32 {
        self.roots[at].number(u32::from(place)).expect("a tree's root")
    }

    /// Whether a root reaches the object at `place` of the block at `at`.
    #[inline]
    pub fn is_live(&self, at: usize, place: u32) -> bool {
        self.settled(at).is_live(place)
    }

    /// The live objects of the block at `at` in order, each with [`DominatorTree::bytes_of`]'s units.
    pub fn rows(&self, at: usize) -> impl Iterator<Item = (Row, u32)> + '_ {
        // Both lists are read in step, so that neither is searched.
        let mut units = self.kept(at).each();
        let mut next = 0;
        self.settled(at).rows().map(move |row| {
            let skipped = usize::from(row.place) - next;
            next = usize::from(row.place) + 1;
            (row, units.nth(skipped).expect("one for each object"))
        })
    }

    /// The places of the objects of the block at `at` that nothing reaches.
    pub fn dead(&self, at: usize) -> impl Iterator<Item = u32> + '_ {
        self.settled(at).dead()
    }

    /// Whether a root reaches the object.
    pub fn reached(&self, objects: &Objects, object: u32) -> bool {
        let at = objects.block_of(object);
        self.is_live(at, object - objects.blocks()[at].first)
    }

    /// Shallow size plus everything dominated; an unreachable object has its shallow size.
    pub fn retained(&self, objects: &Objects, object: u32) -> u64 {
        let at = objects.block_of(object);
        let block = &objects.blocks()[at];
        self.bytes_of(objects, block, object, self.kept(at).units(object - block.first))
    }

    /// The bytes an object of `block` retains, given what is kept for it: the low four bytes of the units,
    /// zero when they are its shallow size.
    #[inline]
    pub fn bytes_of(&self, objects: &Objects, block: &Block, object: u32, units: u32) -> u64 {
        if units == 0 {
            return u64::from(block.shallow(objects.shapes(), object - block.first));
        }
        let huge = if self.huge.is_empty() { None } else { self.huge.get(&object).copied() };
        self.whole_bytes(object, huge.unwrap_or(u64::from(units)))
    }

    /// The bytes of this many units under `object`.
    #[inline]
    fn whole_bytes(&self, object: u32, units: u64) -> u64 {
        // An array at the size limit is a unit short of a byte.
        let odd = if self.odd.is_empty() { 0 } else { self.odd.get(&object).copied().unwrap_or(0) };
        units * u64::from(UNIT) + u64::from(odd * (UNIT - 1))
    }

    /// The first `count` of the objects dominated by the roots alone, biggest retained first.
    pub fn top_level(&self, objects: &Objects, count: usize) -> &[u32] {
        let count = count.min(self.top_level.len());
        if count <= TOP_SORTED {
            return &self.top_level[..count];
        }
        let sorted = self.top_sorted.get_or_init(|| {
            let mut top = parallel::some(self.top_level.len(), |lo, hi| {
                let some = self.top_level[lo..hi].iter();
                some.map(|&object| (self.retained(objects, object), object)).collect::<Vec<_>>()
            })
            .concat();
            parallel::sort_by(&mut top, |&a, &b| most_first(objects, a, b));
            top.into_iter().map(|(_, object)| object).collect()
        });
        &sorted[..count]
    }

    /// How many objects are dominated by the roots alone.
    pub fn top_level_count(&self) -> usize {
        self.top_level.len()
    }

    /// The dominators above `object`, nearest first, stopping before the root.
    pub fn dominators_of(&self, objects: &Objects, mut object: u32) -> Vec<u32> {
        let mut out = Vec::new();
        loop {
            object = self.above(objects, object);
            if object == NONE || object == self.root || out.len() > MAX_CHAIN_LEN {
                return out;
            }
            out.push(object);
        }
    }

    /// Add up what every object retains; from here on it can be asked for. Returns the biggest instance of
    /// each class with its bytes, the first by id among equals, `NONE` for a class without live ones.
    pub fn weigh(&mut self, objects: &Objects, classes: usize) -> Vec<(u64, u32)> {
        let hanging = self.hooked(objects);
        let mut keeps = Column::<u8>::zeroed(objects.len());
        let shares = share_out(&mut keeps, &self.firsts);
        let weighed = objects.each_block(Scales::default, |scales, at, block| {
            let hooked = hanging.of(at).iter().map(|&tree| {
                ((self.owners[tree as usize] - block.first) as u16, self.units.get(tree as usize))
            });
            let mut keeps = shares[at].lock().expect("no panic with the lists");
            let class_of = block.by_code(objects.shapes(), |shape| shape.class, NONE);
            let mut by_code = [(0, NONE); 256];
            let mut others: FastMap<u32, (u64, u32)> = FastMap::default();
            let settled = self.settled(at);
            let weighed =
                scales.weigh(objects.shapes(), block, settled, hooked, &mut keeps, |place, units| {
                    let code = usize::from(block.codes()[usize::from(place)]);
                    let object = block.first + u32::from(place);
                    let bytes = self.whole_bytes(object, units);
                    let most = match class_of[code] {
                        NONE => {
                            let class = block.shape(objects.shapes(), u32::from(place)).class;
                            others.entry(class).or_insert((0, NONE))
                        }
                        _ => &mut by_code[code],
                    };
                    bigger(objects, most, (bytes, object));
                });
            let biggest: Vec<(u32, (u64, u32))> = class_of
                .into_iter()
                .zip(by_code)
                .chain(others)
                .filter(|(_, (_, object))| *object != NONE)
                .collect();
            (weighed, biggest)
        });
        drop(shares);
        let mut biggest = vec![(0, NONE); classes];
        let mut longs = Vec::with_capacity(weighed.len());
        for (Weighed { more, huge }, some) in weighed {
            longs.push(more);
            self.huge.extend(huge);
            for (class, one) in some {
                bigger(objects, &mut biggest[class as usize], one);
            }
        }
        self.units = Units::Narrow(Column::zeroed(0));
        self.keeps = Bytes::new(keeps, longs);
        biggest
    }
}

/// A column's part for each block, given where they start and end, for the workers to fill.
fn share_out<'c, T>(column: &'c mut [T], firsts: &[usize]) -> Vec<Mutex<&'c mut [T]>> {
    let (mut rest, mut shares) = (column, Vec::with_capacity(firsts.len()));
    for pair in firsts.windows(2) {
        let (share, tail) = std::mem::take(&mut rest).split_at_mut(pair[1] - pair[0]);
        shares.push(Mutex::new(share));
        rest = tail;
    }
    shares
}

/// Keep the bigger of two objects with their bytes, the first by id of equal ones.
#[inline]
fn bigger(objects: &Objects, most: &mut (u64, u32), other: (u64, u32)) {
    if most.1 == NONE
        || other.0 > most.0
        || (other.0 == most.0 && objects.order(other.1, most.1) == Ordering::Less)
    {
        *most = other;
    }
}

/// Find the dominator tree. The `spare` work is done on the way.
pub fn dominators(graph: &Graph, dump: &Dump, spare: &Spare) -> DominatorTree {
    let objects = &dump.objects;
    let (blocks, shapes, root) = (objects.blocks(), objects.shapes(), objects.len() as u32);

    // Something outside its block leads to an object: a reference from another one, or a GC root.
    let mut entered = Bits::new(objects.len());
    for &object in &graph.roots {
        entered.set(object as usize);
    }
    {
        let entered = entered.atomics();
        let far = blocks.iter().flat_map(|block| block.far().chunks(ENTERED));
        parallel::items(&far.collect::<Vec<_>>(), |far| {
            for &object in far.iter().filter(|&&object| object != GONE) {
                let (word, bit) = (&entered[object as usize / 64], 1 << (object % 64));
                if word.load(Relaxed) & bit == 0 {
                    word.fetch_or(bit, Relaxed);
                }
            }
        });
    }
    let Trees { roots, joined, units, graph: trees } = Trees::plant(objects, entered);
    let mut units = Units::new(units);
    let count = trees.starts.len() - 1;

    let root_trees: Vec<u32> = graph
        .roots
        .iter()
        .map(|&object| {
            let block = objects.block_of(object);
            roots[block].number(object - blocks[block].first).expect("a tree's root")
        })
        .collect();
    // By block: the roots under one of its trees that others lead to, and those others.
    let through = Lists::new(blocks.len());
    let block_of = |tree: u32| roots.partition_point(|roots: &Roots| roots.first() <= tree) - 1;
    let root_leads_to = |tree: u32| {
        let at = block_of(tree);
        let targets = objects.edges(blocks[at].first + roots[at].place(tree)).map(|(to, _)| to);
        let number = |object: u32| {
            let block = objects.block_of(object);
            roots[block].number(object - blocks[block].first)
        };
        targets.filter_map(number).collect()
    };
    let above = regions::solve(trees, &root_trees, &mut units, &through, block_of, root_leads_to, spare);
    let units = units.pack();

    // Each block hangs the roots its objects dominate, given what it needs to know about its own.
    let (mut owners, mut sets_above) = (parallel::filled(count, NONE), Column::<u32>::zeroed(count));
    let sets = Sets::new();
    let firsts: Vec<usize> = blocks.iter().map(|block| block.first as usize).chain([objects.len()]).collect();
    let mut ups = Column::<u8>::zeroed(objects.len());
    let mut settled = {
        let own_ups = share_out(&mut ups, &firsts);
        let (hooks, paths) = (owners.atomics(), sets_above.atomics());
        let scratch = || (Workspace::default(), Steps::new(&sets));
        // Those with the most to settle first, so that no worker is left with one at the end.
        let mut order = objects.places();
        order.sort_by_key(|&at| Reverse(through.count(at) / SETTLED_ALONG));
        parallel::items_with(&order, scratch, |(workspace, steps), &at| {
            let outcome = Outcome {
                roots: &roots[at],
                joined: &std::mem::take(&mut *joined[at].lock().expect("no panic with the lists")),
                all_roots: &roots,
                objects,
                above: &above,
                through: &through,
                block: at,
            };
            let mut ups = own_ups[at].lock().expect("no panic with the lists");
            let hook = |tree: u32, object, set| {
                hooks[tree as usize].store(object, Relaxed);
                paths[tree as usize].store(set, Relaxed);
            };
            let Finished { far, reached } =
                workspace.finish(shapes, &blocks[at], &outcome, steps, &mut ups, hook);
            (at, far, reached)
        })
    };
    settled.sort_by_key(|&(at, ..)| at);
    // What only the roots dominate is left, and what trees with one object do.
    {
        let (hooks, paths) = (owners.atomics(), sets_above.atomics());
        parallel::ranges(count, |lo, hi| {
            let (mut steps, mut last) = (Steps::new(&sets), (NONE, NONE, EMPTY));
            for ((&above, hook), path) in above[lo..hi].iter().zip(&hooks[lo..hi]).zip(&paths[lo..hi]) {
                if above == ROOT {
                    hook.store(root, Relaxed);
                } else if above != NONE && hook.load(Relaxed) == NONE {
                    if last.0 != above {
                        let at = block_of(above);
                        let place = roots[at].place(above);
                        let set = steps.next(EMPTY, blocks[at].shape(shapes, place).class);
                        last = (above, blocks[at].first + place, set);
                    }
                    hook.store(last.1, Relaxed);
                    path.store(last.2, Relaxed);
                }
            }
        });
    }
    census::complete(&sets, &mut sets_above, &above);
    drop(above);
    let mut tree = DominatorTree {
        reached: settled.iter().map(|&(.., reached)| reached).sum(),
        ups: Bytes::new(ups, settled.into_iter().map(|(_, far, _)| far).collect()),
        keeps: Bytes::default(),
        firsts,
        roots,
        owners,
        units,
        hooked: OnceLock::new(),
        sets_above,
        sets: sets.finish(),
        huge: FastMap::default(),
        odd: FastMap::default(),
        top_level: Vec::new(),
        top_sorted: OnceLock::new(),
        root,
        reached_bytes: 0,
    };
    count_odd(objects, &mut tree);
    (tree.top_level, tree.reached_bytes) = top_level(objects, &tree);
    tree
}

/// Far targets a worker marks at a time.
const ENTERED: usize = 1 << 16;
/// Trees leading to each other that a block settles in little more time than it takes anyway.
const SETTLED_ALONG: usize = 1 << 12;

/// Reports ask for no more of the biggest objects than this, as a rule.
const TOP_SORTED: usize = 1 << 13;
/// Blocks whose top-level objects a worker picks the biggest of at a time.
const TOP_BLOCKS: usize = 1 << 6;

/// Bytes and objects: most first, then by id.
fn most_first(objects: &Objects, a: (u64, u32), b: (u64, u32)) -> Ordering {
    b.0.cmp(&a.0).then_with(|| objects.order(a.1, b.1))
}

/// Objects dominated by the roots alone, the biggest of them sorted, and the bytes of all together.
fn top_level(objects: &Objects, tree: &DominatorTree) -> (Vec<u32>, u64) {
    let blocks = objects.blocks();
    // The `TOP_SORTED` biggest of some objects first.
    let select = |top: &mut Vec<(u64, u32)>| {
        if top.len() > TOP_SORTED {
            top.select_nth_unstable_by(TOP_SORTED, |&a, &b| most_first(objects, a, b));
        }
    };
    let parts = parallel::stretches(blocks.len(), TOP_BLOCKS, |lo, hi| {
        let mut top = Vec::new();
        for (block, roots) in blocks[lo..hi].iter().zip(&tree.roots[lo..hi]) {
            let own = roots.places().zip(roots.first()..);
            let own = own.filter(|&(_, number)| tree.owners[number as usize] == tree.root);
            top.extend(own.map(|(place, number)| {
                let object = block.first + place;
                (tree.whole_bytes(object, tree.units.get(number as usize)), object)
            }));
        }
        let bytes = top.iter().map(|&(bytes, _)| bytes).sum::<u64>();
        select(&mut top);
        let rest: Vec<u32> = top.iter().skip(TOP_SORTED).map(|&(_, object)| object).collect();
        top.truncate(TOP_SORTED);
        (bytes, top, rest)
    });
    let (mut bytes, mut top, mut rests) = (0, Vec::new(), Vec::with_capacity(parts.len() + 1));
    for (some, biggest, rest) in parts {
        bytes += some;
        top.extend(biggest);
        rests.push(rest);
    }
    select(&mut top);
    let sorted = top.len().min(TOP_SORTED);
    top[..sorted].sort_unstable_by(|&a, &b| most_first(objects, a, b));
    rests.insert(0, top.into_iter().map(|(_, object)| object).collect());
    (parallel::joined(rests).into_inner(), bytes)
}

/// Count the arrays at the size limit under everything that dominates one.
fn count_odd(objects: &Objects, tree: &mut DominatorTree) {
    for &array in objects.oversized() {
        let mut object = array;
        while object != NONE && object != tree.root {
            *tree.odd.entry(object).or_default() += 1;
            object = tree.above(objects, object);
        }
    }
}
