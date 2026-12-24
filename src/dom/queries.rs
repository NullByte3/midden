//! What the report asks of the dominator tree beyond one object's dominator: children, and everything under
//! an object or a class.

use std::sync::atomic::Ordering::Relaxed;

use super::trees::{Above, LastRoot, NO_PLACE, Row};
use super::{DominatorTree, NONE, share_out};
use crate::objects::{ByClass, Objects};
use crate::parallel;
use crate::store::{Bits, Column};

/// The trees that hang from an object, by that object.
pub struct Hooked {
    trees: Column<u32>,
    /// Where the trees that hang from the objects of each block start, then the end.
    starts: Vec<usize>,
}

impl Hooked {
    /// Those that hang from objects of the block at `at`, by owner.
    pub fn of(&self, at: usize) -> &[u32] {
        &self.trees[self.starts[at]..self.starts[at + 1]]
    }
}

/// Everything one object dominates, itself included.
pub struct Under {
    /// Trees that are under it whole.
    trees: Bits,
    /// The object, by its block and place.
    block: usize,
    place: u16,
}

/// Room for handing values down the trees of a block, kept from block to block.
#[derive(Default)]
pub struct Flow<T> {
    /// By place: what each live object got.
    pub values: Vec<T>,
    /// Objects that come before what they get theirs from, and where each is in that list, by place.
    late: Vec<Row>,
    late_at: Vec<u16>,
    path: Vec<u16>,
}

impl<T: Copy + PartialEq> Flow<T> {
    /// Hand values down the trees of the block at `at`. `root` gives the one for a tree's root by the tree's
    /// number, and `down` makes an object's own from the one above it: `down` is called once for each live
    /// object. Neither gives `unknown`.
    pub fn run(
        &mut self,
        tree: &DominatorTree,
        at: usize,
        unknown: T,
        root: impl Fn(u32) -> T,
        mut down: impl FnMut(Row, T) -> T,
    ) {
        let (settled, roots) = (tree.settled(at), &tree.roots[at]);
        let Flow { values, late, late_at, path } = self;
        values.clear();
        values.resize(settled.len(), unknown);
        late.clear();
        late_at.resize(late_at.len().max(settled.len()), 0);
        for row in settled.rows() {
            let above = match values.get(usize::from(row.above)) {
                Some(&value) => value,
                None => root(roots.number(u32::from(row.place)).expect("a tree's root")),
            };
            if above == unknown {
                late_at[usize::from(row.place)] = late.len() as u16;
                late.push(row);
            } else {
                values[usize::from(row.place)] = down(row, above);
            }
        }
        for first in 0..late.len() {
            let mut at = late[first].place;
            while values[usize::from(at)] == unknown {
                let index = late_at[usize::from(at)];
                path.push(index);
                at = late[usize::from(index)].above;
            }
            let mut value = values[usize::from(at)];
            while let Some(index) = path.pop() {
                let row = late[usize::from(index)];
                value = down(row, value);
                values[usize::from(row.place)] = value;
            }
        }
    }
}

/// A list with fewer entries than one for this many objects of its block is not worth counting them.
const FEW: usize = 16;

/// What a flow of yes and no starts from.
const UNKNOWN: u8 = 2;

impl DominatorTree {
    /// List the trees that hang from each object, for what asks for them later.
    pub fn hook(&self, objects: &Objects) {
        self.hooked(objects);
    }

    pub fn hooked(&self, objects: &Objects) -> &Hooked {
        self.hooked.get_or_init(|| {
            let blocks = objects.blocks().len();
            let owner = |tree: usize| Some(self.owners[tree]).filter(|&owner| owner < self.root);
            // Each worker counts its trees by block, and so knows where in each block's list they go.
            let counts = parallel::ranges(self.owners.len(), |lo, hi| {
                let mut counts = vec![0; blocks];
                (lo..hi).filter_map(owner).for_each(|owner| counts[objects.block_of(owner)] += 1);
                (lo, counts)
            });
            let mut starts = vec![0];
            let mut next: Vec<Vec<usize>> = vec![Vec::with_capacity(blocks); counts.len()];
            let mut end = 0;
            for at in 0..blocks {
                for ((_, counts), next) in counts.iter().zip(&mut next) {
                    next.push(end);
                    end += counts[at];
                }
                starts.push(end);
            }
            let mut trees = Column::<u32>::zeroed(end);
            {
                let slots = trees.atomics();
                parallel::ranges(self.owners.len(), |lo, hi| {
                    let worker = counts.iter().position(|&(first, _)| first == lo).expect("the same ranges");
                    let mut next = next[worker].clone();
                    for tree in lo..hi {
                        if let Some(owner) = owner(tree) {
                            let next = &mut next[objects.block_of(owner)];
                            slots[*next].store(tree as u32, Relaxed);
                            *next += 1;
                        }
                    }
                });
            }
            let lists = share_out(&mut trees, &starts);
            objects.each_block(
                || (Vec::new(), Vec::new()),
                |(starts, sorted), at, block| {
                    let mut list = lists[at].lock().expect("no panic with the lists");
                    // They come by number, and stay so among those with the same owner.
                    if list.len() < block.len() / FEW {
                        list.sort_by_key(|&tree| self.owners[tree as usize]);
                        return;
                    }
                    let place = |tree: u32| (self.owners[tree as usize] - block.first) as usize;
                    starts.clear();
                    starts.resize(block.len(), 0u32);
                    list.iter().for_each(|&tree| starts[place(tree)] += 1);
                    let mut end = 0;
                    for start in starts.iter_mut() {
                        end += std::mem::replace(start, end);
                    }
                    sorted.clear();
                    sorted.resize(list.len(), 0);
                    for &tree in list.iter() {
                        let next = &mut starts[place(tree)];
                        sorted[*next as usize] = tree;
                        *next += 1;
                    }
                    list.copy_from_slice(sorted);
                },
            );
            drop(lists);
            Hooked { trees, starts }
        })
    }

    /// The objects at the roots of these trees, which ascend.
    fn root_objects<'t>(&'t self, objects: &'t Objects, trees: &'t [u32]) -> impl Iterator<Item = u32> + 't {
        // Many in a row are of the same block.
        let (mut at, mut end, mut last) = (0, 0, LastRoot::default());
        trees.iter().map(move |&tree| {
            if tree >= end {
                at = self.roots.partition_point(|roots| roots.first() <= tree) - 1;
                end = self.roots[at].first() + self.roots[at].count();
                last = LastRoot::default();
            }
            objects.blocks()[at].first + self.roots[at].place_after(&mut last, tree)
        })
    }

    /// Hand the objects `object` immediately dominates, with the bytes each retains, to `add` with a value of
    /// the worker's; those come back in no particular order.
    pub fn fold_children<T: Send>(
        &self,
        objects: &Objects,
        object: u32,
        start: impl Fn() -> T + Sync,
        add: impl Fn(&mut T, u32, u64) + Sync,
    ) -> Vec<T> {
        let fold = |children: &mut dyn Iterator<Item = u32>| {
            let mut value = start();
            children.for_each(|child| add(&mut value, child, self.retained(objects, child)));
            value
        };
        if object == self.root {
            let top = &self.top_level;
            return parallel::some(top.len(), |lo, hi| fold(&mut top[lo..hi].iter().copied()));
        }
        let at = objects.block_of(object);
        let first = objects.blocks()[at].first;
        let near = fold(&mut self.settled(at).below(object - first).map(|place| first + place));
        let trees = self.hooked(objects).of(at);
        let from = trees.partition_point(|&tree| self.owners[tree as usize] < object);
        let to = trees.partition_point(|&tree| self.owners[tree as usize] <= object);
        let mut values = parallel::some(to - from, |lo, hi| {
            fold(&mut self.root_objects(objects, &trees[from + lo..from + hi]))
        });
        values.push(near);
        values
    }

    /// Mark everything `object` dominates; `None` when no root reaches it.
    pub fn under(&self, objects: &Objects, object: u32) -> Option<Under> {
        if !self.reached(objects, object) {
            return None;
        }
        let block = objects.block_of(object);
        let first = objects.blocks()[block].first;
        let place = (object - first) as u16;
        let mut flow = Flow::default();
        let down = |row: Row, over| u8::from(over == 1 || row.place == place);
        flow.run(self, block, UNKNOWN, |_| 0, down);
        // A tree is under the object when what is above it is.
        let trees =
            self.settle_trees(objects, |at, place| at == block && flow.values[usize::from(place)] == 1);
        Some(Under { trees, block, place })
    }

    /// The place of the root of the tree the object at `place` of a block is in. `tops` has those known so far.
    fn top_of(&self, at: usize, mut place: u16, tops: &mut [u16], path: &mut Vec<u16>) -> u16 {
        while tops[usize::from(place)] == NO_PLACE {
            if let Above::Place(above) = self.settled(at).above(u32::from(place)) {
                path.push(place);
                place = above as u16;
            } else {
                tops[usize::from(place)] = place;
            }
        }
        let top = tops[usize::from(place)];
        for passed in path.drain(..) {
            tops[usize::from(passed)] = top;
        }
        top
    }

    /// Whether something holds for each tree: for one whose owner `holds` accepts by block and place, and for
    /// every tree above which there is such a one.
    fn settle_trees(&self, objects: &Objects, holds: impl Fn(usize, u16) -> bool + Sync) -> Bits {
        const YES: u32 = NONE - 2;
        const NO: u32 = NONE - 3;
        // First the tree each owner is in, unless the owner settles it; then the answers by way of those.
        let mut state = parallel::filled(self.owners.len(), NO);
        {
            let entries = state.atomics();
            let hooked = self.hooked(objects);
            objects.each_block(
                || (Vec::new(), Vec::new()),
                |(tops, path), at, block| {
                    // By place: the root of the object's tree, as far as it was looked for. A block's trees can be
                    // as deep as the block is long.
                    tops.clear();
                    tops.resize(block.len(), NO_PLACE);
                    // Trees with the same owner come in a row.
                    let (mut last, mut above) = (NONE, NO);
                    for &tree in hooked.of(at) {
                        let owner = self.owners[tree as usize];
                        if owner != last {
                            last = owner;
                            let place = (owner - block.first) as u16;
                            above = if holds(at, place) {
                                YES
                            } else {
                                self.tree_at(at, self.top_of(at, place, tops, path))
                            };
                        }
                        entries[tree as usize].store(above, Relaxed);
                    }
                },
            );
            parallel::ranges(entries.len(), |lo, hi| {
                let mut path = Vec::new();
                for tree in lo as u32..hi as u32 {
                    let mut at = tree;
                    let answer = loop {
                        let entry = entries[at as usize].load(Relaxed);
                        if entry == YES || entry == NO {
                            break entry;
                        }
                        path.push(at);
                        at = entry;
                    };
                    path.drain(..).for_each(|at| entries[at as usize].store(answer, Relaxed));
                }
            });
        }
        parallel::bits(state.len(), |tree| state[tree] == YES)
    }

    /// The objects of `under` by class.
    pub fn tally_under(&self, objects: &Objects, under: &Under) -> ByClass {
        objects.tally_blocks(Flow::default, |flow, at, block| {
            let roots = &self.roots[at];
            let whole =
                (roots.first()..roots.first() + roots.count()).any(|tree| under.trees.get(tree as usize));
            let own = if at == under.block { under.place } else { NO_PLACE };
            if !whole && own == NO_PLACE {
                return ByClass::default();
            }
            let root = |tree: u32| u8::from(under.trees.get(tree as usize));
            flow.run(self, at, UNKNOWN, root, |row, over| u8::from(over == 1 || row.place == own));
            block.tally(objects.shapes(), |place| flow.values[place as usize] == 1)
        })
    }

    /// The objects that one of the class dominates, or is, by class.
    pub fn tally_kept(&self, objects: &Objects, class: u32) -> ByClass {
        let shapes = objects.shapes();
        // The objects with an instance above them in their own tree, or that are one.
        let mut over = Bits::new(objects.len());
        {
            let over = over.atomics();
            objects.each_block(Flow::default, |flow, at, block| {
                let is_one = block.is_of(shapes, class);
                flow.run(self, at, UNKNOWN, |_| 0, |row, over| u8::from(over == 1 || is_one(row.place)));
                for (object, _) in (block.first..).zip(&flow.values).filter(|&(_, &value)| value == 1) {
                    over[object as usize / 64].fetch_or(1 << (object % 64), Relaxed);
                }
            });
        }
        let blocks = objects.blocks();
        let trees =
            self.settle_trees(objects, |at, place| over.get(blocks[at].first as usize + usize::from(place)));
        objects.tally_blocks(Flow::default, |flow, at, block| {
            let is_one = block.is_of(shapes, class);
            let root = |tree: u32| u8::from(trees.get(tree as usize));
            flow.run(self, at, UNKNOWN, root, |row, over| u8::from(over == 1 || is_one(row.place)));
            block.tally(shapes, |place| flow.values[place as usize] == 1)
        })
    }
}
