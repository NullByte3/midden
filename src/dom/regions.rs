//! Which block-local tree dominates which. The trees reached from the roots form a forest, and a tree that
//! two different parts of it lead to is dominated by the roots alone. A few rounds of that find most such
//! trees; what hangs below each is a graph of its own, and the workers solve one each.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::bytes::{Bytes, LONG};
use super::solver::{Links, Solver};
use super::{NONE, ROOT};
use crate::parallel::{self, Lists};
use crate::store::{Bits, Column};

/// Set on a tree's entry while its region is solved: the rest is its number there.
const NUMBERED: u32 = 1 << 31;
/// Set on what is above a tree that was peeled off, until the regions are solved, and on the tree a giant
/// region was split under in the entries of those that one dominates.
const SETTLED: u32 = NUMBERED;
/// Trees the entries have room for.
pub const MAX_TREES: usize = (NUMBERED - 2) as usize;

/// A frontier this wide or wider is split over the workers.
const PARALLEL_FRONTIER: usize = if cfg!(test) { 2 } else { 1 << 12 };
/// Frontier trees, or regions, a worker takes at a time.
const BATCH: usize = 1 << 10;
/// Trees in a row a worker compares at a time.
const STRETCH: usize = 1 << 14;
/// Trees per one looked at to guess how big the regions are.
const SAMPLE_STEP: usize = 64;
/// A list with more references than this is split over the workers.
const LONG_LIST: usize = if cfg!(test) { 8 } else { 1 << 16 };
/// With a region of this many trees most of them are peeled off first, and the trees per one looked at to
/// tell.
const GIANT: usize = if cfg!(test) { 8 } else { 1 << 22 };
const GIANT_STEP: usize = if cfg!(test) { 1 } else { 1 << 10 };
/// Rounds at most, and when to stop sooner: a round that finds fewer than one in this many trees. Any the
/// rounds leave out are found when their region is solved.
const MAX_ROUNDS: usize = 12;
const LATE_SHARE: usize = if cfg!(test) { 4 } else { 256 };
/// Giant regions split at most, how many of those splits may leave most of it in one region, as a long list
/// does every time, and the rounds for each to be sure that nothing outside leads into it.
const MAX_SPLITS: usize = 32;
const MAX_IN_VAIN: usize = 3;
const MAX_CLOSING_ROUNDS: usize = 32;

/// Entries per base of [`Starts`].
const PER_BASE: usize = 64;
/// Entries a worker makes at a time: whole groups with a base.
const MADE: usize = PER_BASE << 9;

/// Ascending places in a big array, two bytes each above a base every so many.
#[derive(Default)]
pub struct Starts {
    /// The place of the first entry of each group, or with [`WIDE`] set, where in `wide` the places of a
    /// group too far apart are.
    bases: Vec<u64>,
    above: Column<u16>,
    wide: Vec<u64>,
}

const WIDE: u64 = 1 << 63;

impl Starts {
    /// As a degree, that the tree has this many references or more.
    pub const MANY: u16 = u16::MAX;

    /// The places of the lists of all trees one after another, given how long they are, then the end, for
    /// which `degrees` has a zero. `many` has the lengths of those too long to say so.
    pub fn of_degrees(mut degrees: Column<u16>, mut many: Vec<(u32, u32)>) -> Starts {
        many.sort_unstable();
        let many_from = |tree: usize| &many[many.partition_point(|&(other, _)| (other as usize) < tree)..];
        let parts = degrees.len().div_ceil(MADE);
        let sums = parallel::stretches(parts, 1, |part, _| {
            let first = part * MADE;
            let some = &degrees[first..degrees.len().min(first + MADE)];
            let short: u64 = some.iter().map(|&count| u64::from(count)).sum();
            let end = first + some.len();
            let more = many_from(first).iter().take_while(|&&(tree, _)| (tree as usize) < end);
            short + more.map(|&(_, count)| u64::from(count - u32::from(Starts::MANY))).sum::<u64>()
        });
        let before = |at: &mut u64, sum| Some(std::mem::replace(at, *at + sum));
        let starts: Vec<u64> = sums.into_iter().scan(0, before).collect();
        let made = parallel::batches(&mut degrees, MADE, |first, above| {
            let mut at = starts[first / MADE];
            let mut many = many_from(first).iter();
            let (mut bases, mut wide) = (Vec::with_capacity(above.len().div_ceil(PER_BASE)), Vec::new());
            for group in above.chunks_mut(PER_BASE) {
                let base = at;
                let mut places = [0; PER_BASE];
                for (place, above) in places.iter_mut().zip(&*group) {
                    *place = at;
                    at += match *above {
                        Starts::MANY => u64::from(many.next().expect("one for each").1),
                        count => u64::from(count),
                    };
                }
                let places = &places[..group.len()];
                if places.last().is_some_and(|last| u16::try_from(last - base).is_ok()) {
                    group.iter_mut().zip(places).for_each(|(above, place)| *above = (place - base) as u16);
                    bases.push(base);
                } else {
                    bases.push(WIDE | wide.len() as u64);
                    wide.extend_from_slice(places);
                }
            }
            (bases, wide)
        });
        let mut all = Starts { above: degrees, ..Starts::default() };
        for (bases, wide) in made {
            let before = all.wide.len() as u64;
            all.bases.extend(bases.iter().map(|base| if base & WIDE == 0 { *base } else { base + before }));
            all.wide.extend(wide);
        }
        all
    }

    #[inline]
    pub fn get(&self, i: usize) -> usize {
        let base = self.bases[i / PER_BASE];
        if base & WIDE == 0 {
            base as usize + usize::from(self.above[i])
        } else {
            self.wide[(base & !WIDE) as usize + i % PER_BASE] as usize
        }
    }

    pub fn len(&self) -> usize {
        self.above.len()
    }
}

/// The trees of all blocks and the references between them.
pub struct Graph {
    pub starts: Starts,
    /// The trees each references, `NONE` where a list was cut short.
    pub edges: Column<u32>,
    /// Whether each has more than one object.
    pub several: Bits,
}

impl Graph {
    /// Close the gaps in the lists that were cut short in several stretches. `NONE` follows what is left.
    fn close_gaps(&mut self) {
        let starts = &self.starts;
        let is_long = |&tree: &usize| starts.get(tree + 1) - starts.get(tree) > LONG_LIST;
        let long = parallel::stretches(starts.len() - 1, STRETCH, |lo, hi| {
            (lo..hi).filter(is_long).collect::<Vec<usize>>()
        });
        for tree in long.into_iter().flatten() {
            let list = &mut self.edges[starts.get(tree)..starts.get(tree + 1)];
            // What was in a stretch before is still there after its `NONE`.
            if !list.contains(&NONE) {
                continue;
            }
            let mut end = 0;
            for stretch in (0..list.len()).step_by(LONG_LIST) {
                for at in stretch..list.len().min(stretch + LONG_LIST) {
                    if list[at] == NONE {
                        break;
                    }
                    list[end] = list[at];
                    end += 1;
                }
            }
            if let Some(after) = list.get_mut(end) {
                *after = NONE;
            }
        }
    }
}

/// Units per tree: four bytes while all of the heap fits, else eight.
pub enum Units {
    Narrow(Column<u32>),
    Wide(Column<u64>),
    /// Four bytes, but for the many trees a byte is enough for. These do not change any more.
    Packed(Bytes<u32>),
}

impl Units {
    /// The units of each tree on its own, with room for the sums.
    pub fn new(units: Column<u32>) -> Units {
        let total: u64 = units.iter().map(|&units| u64::from(units)).sum();
        if u32::try_from(total).is_ok() {
            return Units::Narrow(units);
        }
        Units::Wide(units.iter().map(|&units| u64::from(units)).collect())
    }

    pub fn get(&self, tree: usize) -> u64 {
        match self {
            Units::Narrow(units) => u64::from(units[tree]),
            Units::Wide(units) => units[tree],
            Units::Packed(units) => u64::from(units.get(tree, u32::from)),
        }
    }

    /// Make them as small as they can be: they are final.
    pub fn pack(self) -> Units {
        let Units::Narrow(units) = self else { return self };
        let mut bytes = Column::<u8>::zeroed(units.len());
        let long = parallel::chunks(&mut bytes, |start, part| {
            let mut long = Vec::new();
            for (byte, &units) in part.iter_mut().zip(&units[start..]) {
                *byte = u8::try_from(units).unwrap_or(LONG);
                if *byte == LONG {
                    long.push(units);
                }
            }
            long
        });
        Units::Packed(Bytes::new(bytes, long))
    }

    fn shared(&mut self) -> SharedUnits<'_> {
        match self {
            Units::Narrow(units) => SharedUnits::Narrow(units.atomics()),
            Units::Wide(units) => SharedUnits::Wide(units.atomics()),
            Units::Packed(_) => unreachable!("packed when the sums are final"),
        }
    }
}

/// [`Units`] while workers add up their own regions' entries.
enum SharedUnits<'a> {
    Narrow(&'a [AtomicU32]),
    Wide(&'a [AtomicU64]),
}

impl SharedUnits<'_> {
    fn add(&self, to: u32, amount: u64) {
        match self {
            SharedUnits::Narrow(units) => units[to as usize].fetch_add(amount as u32, Relaxed).into(),
            SharedUnits::Wide(units) => units[to as usize].fetch_add(amount, Relaxed),
        };
    }

    fn get(&self, tree: u32) -> u64 {
        match self {
            SharedUnits::Narrow(units) => units[tree as usize].load(Relaxed).into(),
            SharedUnits::Wide(units) => units[tree as usize].load(Relaxed),
        }
    }

    /// Add `from`'s units to `to`'s. No other worker has either.
    fn pass_up(&self, from: u32, to: u32) {
        let (from, to) = (from as usize, to as usize);
        match self {
            SharedUnits::Narrow(units) => {
                units[to].store(units[to].load(Relaxed) + units[from].load(Relaxed), Relaxed);
            }
            SharedUnits::Wide(units) => {
                units[to].store(units[to].load(Relaxed) + units[from].load(Relaxed), Relaxed);
            }
        }
    }
}

/// Two trees that the same one dominates: one, and another that leads to it.
/// `NONE` for the other when the root object of the dominating tree leads there without going through
/// another object of its tree.
pub type Through = (u32, u32);

/// Work that has nothing to do with the dominators, in steps for any worker.
pub struct Spare<'a> {
    pub steps: usize,
    pub run: &'a (dyn Fn(usize) + Sync),
}

enum Work {
    /// The heads of some regions.
    Regions(Vec<u32>),
    Spare(usize),
}

/// The dominating tree of every tree: the one an object of which dominates its root, [`ROOT`] for the roots
/// alone, `NONE` when nothing reaches it. Sums `units` up along them, and lists in `through`, for the block
/// of each dominating tree in `several`, which of the trees it dominates lead to each other: a tree with one
/// object needs no telling which of its objects dominates them. `root_leads_to` tells which trees the root
/// object of one references. The regions differ so much in size that workers are left without one: those do
/// the `spare` work, which is a number of steps.
pub fn solve(
    mut graph: Graph,
    roots: &[u32],
    units: &mut Units,
    through: &Lists<Through>,
    block_of: impl Fn(u32) -> usize + Sync,
    root_leads_to: impl Fn(u32) -> Vec<u32>,
    spare: &Spare,
) -> Column<u32> {
    let trees = graph.starts.len() - 1;
    // The nearest tree above each that the roots alone dominate, itself for such a tree.
    let mut top = parallel::filled(trees, NONE);
    let mut parent = Column::<u32>::zeroed(trees);
    let (mut sure, mut shared) = (Bits::new(trees), Bits::new(trees));
    for &root in roots {
        sure.set(root as usize);
        top[root as usize] = root;
    }
    let mut split = Vec::new();
    {
        let walk = Walk {
            starts: &graph.starts,
            edges: graph.edges.atomics(),
            top: top.atomics(),
            parent: parent.atomics(),
            sure: sure.atomics(),
            shared: shared.atomics(),
        };
        let levels = walk.reach(roots, NONE);
        walk.settle();
        if walk.giant().is_some() {
            walk.peel(&levels, &units.shared());
        }
        // One object that all of a giant region hangs from hides how it falls apart below. Long lists do not
        // fall apart, and have so little on each level that one worker is as fast as all.
        let is_wide = levels.order.len() / levels.starts.len() >= PARALLEL_FRONTIER;
        drop(levels);
        let (mut before, mut in_vain) = (usize::MAX, 0);
        for _ in 0..if is_wide { MAX_SPLITS } else { 0 } {
            let Some((trees, head)) = walk.giant() else { break };
            in_vain += usize::from(before / 2 < trees);
            before = trees;
            if in_vain > MAX_IN_VAIN || split.contains(&head) || !walk.close(head) {
                break;
            }
            let several = graph.several.get(head as usize);
            let seeds = if several { root_leads_to(head) } else { walk.list(head).collect() };
            let straight: Vec<u32> = if several { walk.list(head).collect() } else { Vec::new() };
            if !walk.split(head, seeds) {
                break;
            }
            let mut through = through.sender();
            let settled = |&tree: &u32| walk.top[tree as usize].load(Relaxed) != head;
            for tree in straight.into_iter().filter(settled) {
                through.send(block_of(head), (tree, NONE));
            }
            split.push(head);
            walk.settle();
        }
    }
    drop(shared);
    if split.is_empty() {
        parent = Column::zeroed(0);
    }
    graph.close_gaps();
    {
        let entries = top.atomics();
        let work: Vec<Work> = batches(entries)
            .into_iter()
            .map(Work::Regions)
            .chain((0..spare.steps).map(Work::Spare))
            .collect();
        let (graph, sure, units, split) = (&graph, &sure, units.shared(), &split);
        // What dominates the head of a region, and any other tree in it that is led to from outside.
        let above_head = |head: u32| match parent.get(head as usize) {
            Some(&above) if above & SETTLED != 0 => above & !SETTLED,
            _ => ROOT,
        };
        parallel::items_with(
            &work,
            || (Solver::default(), through.sender()),
            |(solver, through), work| {
                let heads = match work {
                    Work::Regions(heads) => heads,
                    &Work::Spare(step) => return (spare.run)(step),
                };
                for &head in heads {
                    let outside = above_head(head);
                    // Others add to the head of what is left of a region that was split, which is not done yet.
                    let is_split = split.contains(&head);
                    let mut region = Region { graph, entries, sure, head };
                    solver.solve(&mut region, std::iter::once(head));
                    if solver.len() == 1 {
                        entries[head as usize].store(outside, Relaxed);
                        if outside != ROOT && !is_split {
                            units.add(outside, units.get(head));
                        }
                        continue;
                    }
                    let order = &solver.order;
                    for vertex in (1..order.len()).rev() {
                        let above = solver.dom[vertex] as usize;
                        if above != 0 && !is_split {
                            units.pass_up(order[vertex], order[above]);
                        } else if above != 0 {
                            units.add(order[above], units.get(order[vertex]));
                        } else if outside != ROOT && !is_split {
                            units.add(outside, units.get(order[vertex]));
                        }
                    }
                    let mut found = Vec::new();
                    let is_wanted = |tree: u32| graph.several.get(tree as usize);
                    solver.siblings(is_wanted, |above, other, root| found.push((above, root, other)));
                    let order = &solver.order;
                    for (above, root, other) in found {
                        let pair = (order[root as usize], order[other as usize]);
                        through.send(block_of(order[above as usize]), pair);
                    }
                    for vertex in 1..order.len() {
                        let above = match solver.dom[vertex] {
                            0 => outside,
                            above => order[above as usize],
                        };
                        entries[order[vertex] as usize].store(above, Relaxed);
                    }
                }
            },
        );
        for &head in split.iter().rev().filter(|&&head| above_head(head) != ROOT) {
            units.add(above_head(head), units.get(head));
        }
    }
    parallel::chunks(&mut top, |_, part| {
        for above in part.iter_mut().filter(|above| **above < ROOT) {
            *above &= !SETTLED;
        }
    });
    top
}

/// The regions with most trees and about how many those are, from a look at every `step`th tree.
fn largest(top: &[AtomicU32], step: usize) -> Vec<(usize, u32)> {
    let sampled = top.iter().step_by(step).map(|head| head.load(Relaxed));
    let mut sampled: Vec<u32> = sampled.filter(|&head| head & SETTLED == 0).collect();
    sampled.sort_unstable();
    let regions = sampled.chunk_by(|a, b| a == b).map(|same| (same.len() * step, same[0]));
    let mut regions: Vec<(usize, u32)> = regions.filter(|&(trees, _)| trees > BATCH.min(GIANT)).collect();
    regions.sort_unstable_by(|a, b| b.cmp(a));
    regions
}

/// The trees at the head of a region, in batches. The regions that look big come first and alone, so that no
/// worker is left with one at the end.
fn batches(top: &[AtomicU32]) -> Vec<Vec<u32>> {
    let big = largest(top, SAMPLE_STEP);
    let mut batches: Vec<Vec<u32>> = big.iter().map(|&(_, head)| vec![head]).collect();
    let mut alone: Vec<u32> = big.into_iter().map(|(_, head)| head).collect();
    alone.sort_unstable();
    let rest = parallel::ranges(top.len(), |lo, hi| {
        let heads = (lo as u32..hi as u32).filter(|&tree| top[tree as usize].load(Relaxed) == tree);
        heads.filter(|head| alone.binary_search(head).is_err()).collect::<Vec<_>>()
    });
    batches.extend(rest.iter().flat_map(|heads| heads.chunks(BATCH).map(<[u32]>::to_vec)));
    batches
}

/// The forest over the trees while it is walked and compared.
struct Walk<'a> {
    starts: &'a Starts,
    edges: &'a [AtomicU32],
    top: &'a [AtomicU32],
    parent: &'a [AtomicU32],
    /// The trees the roots alone dominate, as far as known.
    sure: &'a [AtomicU64],
    /// The trees that more than one other leads to.
    shared: &'a [AtomicU64],
}

/// The trees in the order they are reached in, and where each level of them starts, then the end.
struct Levels {
    order: Column<u32>,
    starts: Vec<usize>,
}

fn has(bits: &[AtomicU64], tree: u32) -> bool {
    bits[tree as usize / 64].load(Relaxed) >> (tree % 64) & 1 != 0
}

/// Set a bit; whether that is new.
fn set(bits: &[AtomicU64], tree: u32) -> bool {
    !has(bits, tree) && {
        let bit = 1 << (tree % 64);
        bits[tree as usize / 64].fetch_or(bit, Relaxed) & bit == 0
    }
}

/// Keep the references of a list that `stays` accepts, and `NONE` after them; how many those are.
#[inline]
fn keep(list: &[AtomicU32], mut stays: impl FnMut(u32) -> bool) -> usize {
    let mut kept = 0;
    for (at, edge) in list.iter().enumerate() {
        let target = edge.load(Relaxed);
        if target == NONE {
            break;
        }
        if stays(target) {
            if kept != at {
                list[kept].store(target, Relaxed);
            }
            kept += 1;
        }
    }
    if let Some(edge) = list.get(kept) {
        edge.store(NONE, Relaxed);
    }
    kept
}

impl Walk<'_> {
    /// Go through the lists of `count` trees on the workers, `step` trees at a time. `visit` makes what gets
    /// each reference of a tree with a value of the worker's, and says whether it stays in the list; then
    /// `done` gets the tree and how many stayed. The values come back in no particular order. A list too long
    /// for one worker is cut short in each of its stretches of [`LONG_LIST`].
    fn each_list<T: Send, V: FnMut(&mut T, u32) -> bool>(
        &self,
        (count, step): (usize, usize),
        tree_at: impl Fn(usize) -> u32 + Sync,
        start: impl Fn() -> T + Sync,
        visit: impl Fn(u32) -> V + Sync,
        done: impl Fn(&mut T, u32, usize) + Sync,
    ) -> Vec<T> {
        let list_of =
            |tree: u32| &self.edges[self.starts.get(tree as usize)..self.starts.get(tree as usize + 1)];
        let some = |lo: usize, hi: usize| {
            let (mut value, mut long) = (start(), Vec::new());
            for tree in (lo..hi).map(&tree_at) {
                let list = list_of(tree);
                if list.len() > LONG_LIST {
                    long.push(tree);
                    continue;
                }
                let mut stays = visit(tree);
                let kept = keep(list, |target| stays(&mut value, target));
                done(&mut value, tree, kept);
            }
            (value, long)
        };
        let parts = if count < PARALLEL_FRONTIER {
            vec![some(0, count)]
        } else {
            parallel::stretches(count, step, some)
        };
        let (mut values, long): (Vec<T>, Vec<Vec<u32>>) = parts.into_iter().unzip();
        for tree in long.into_iter().flatten() {
            let list = list_of(tree);
            let parts = parallel::stretches(list.len(), LONG_LIST, |lo, hi| {
                let (mut value, mut stays) = (start(), visit(tree));
                let kept = keep(&list[lo..hi], |target| stays(&mut value, target));
                (value, kept)
            });
            let (mut value, mut left) = (start(), 0);
            for (value, kept) in parts {
                left += kept;
                values.push(value);
            }
            done(&mut value, tree, left);
            values.push(value);
        }
        values
    }

    /// What a tree references that is not the head of a region.
    fn list(&self, tree: u32) -> impl Iterator<Item = u32> + '_ {
        let list = &self.edges[self.starts.get(tree as usize)..self.starts.get(tree as usize + 1)];
        // A long list is cut short in each of its stretches.
        let stretches = list.chunks(LONG_LIST);
        stretches.flat_map(|some| some.iter().map(|edge| edge.load(Relaxed)).take_while(|&edge| edge != NONE))
    }

    /// The biggest region when that is a giant: about how many trees it has, and its head.
    fn giant(&self) -> Option<(usize, u32)> {
        largest(self.top, GIANT_STEP).first().copied().filter(|&(trees, _)| trees >= GIANT)
    }

    /// A few rounds, as long as they find much.
    fn settle(&self) {
        for round in 1..=MAX_ROUNDS {
            self.regroup();
            let (found, _) = self.compare(NONE);
            if found == 0 || (round > 1 && found < self.top.len() / LATE_SHARE) {
                break;
            }
        }
    }

    /// Go on with the rounds until nothing outside the region of `head` leads into it but to `head`; whether
    /// it came to that.
    fn close(&self, head: u32) -> bool {
        (0..MAX_CLOSING_ROUNDS).any(|_| {
            self.regroup();
            self.compare(head).1 == 0
        })
    }

    /// Split the region of `head`: what is reached from `seeds`, trees its root object leads to, gets regions
    /// of its own, for the rounds to go on with. Nothing outside the region leads into it, so `head`
    /// dominates what two of those lead to. The rest of the region is only reached through other objects of
    /// `head`. False when there is nothing to start from.
    fn split(&self, head: u32, mut seeds: Vec<u32>) -> bool {
        seeds.retain(|&seed| seed != head && self.top[seed as usize].load(Relaxed) == head);
        seeds.sort_unstable();
        seeds.dedup();
        for &seed in &seeds {
            self.top[seed as usize].store(seed, Relaxed);
            set(self.sure, seed);
        }
        let Levels { order, .. } = self.reach(&seeds, head);
        parallel::ranges(order.len(), |lo, hi| {
            for &tree in order[lo..hi].iter().filter(|&&tree| has(self.sure, tree)) {
                self.parent[tree as usize].store(SETTLED | head, Relaxed);
            }
        });
        !seeds.is_empty()
    }

    /// Reach every tree that has `free` for its region from the roots, breadth first, each under the root it
    /// was first reached from.
    fn reach(&self, roots: &[u32], free: u32) -> Levels {
        let (mut order, mut starts) = (Column::zeroed(self.top.len()), vec![0]);
        order[..roots.len()].copy_from_slice(roots);
        let mut end = roots.len();
        while end > starts[starts.len() - 1] {
            let start = starts[starts.len() - 1];
            starts.push(end);
            let frontier: &[u32] = &order[start..end];
            let next = self.each_list(
                (frontier.len(), BATCH),
                |at| frontier[at],
                Vec::new,
                |tree| {
                    let group = self.top[tree as usize].load(Relaxed);
                    move |next: &mut Vec<u32>, target| {
                        let entry = &self.top[target as usize];
                        let seen = entry.load(Relaxed);
                        if seen == target {
                            return false;
                        }
                        if seen == free && entry.compare_exchange(free, group, Relaxed, Relaxed).is_ok() {
                            self.parent[target as usize].store(tree, Relaxed);
                            next.push(target);
                            return true;
                        }
                        set(self.shared, target);
                        if seen != free && seen != group {
                            set(self.sure, target);
                        }
                        true
                    }
                },
                |_, _, _| (),
            );
            let count = next.iter().map(Vec::len).sum::<usize>();
            parallel::gather(next, &mut order[end..end + count]);
            end += count;
        }
        order.truncate(end);
        Levels { order, starts }
    }

    /// Settle the trees that one other alone leads to, and that lead to none that is left: that one is what
    /// dominates them. In a leak those can be nearly all: the entries of a map, each led to by the one
    /// before. The rest of the references are dropped from the lists of what leads to them.
    fn peel(&self, Levels { order, starts }: &Levels, units: &SharedUnits) {
        let mut peeled = Bits::new(self.top.len());
        let peeled = peeled.atomics();
        // What leads to a tree alone was reached a level before it.
        for level in starts.windows(2).rev() {
            let level = &order[level[0]..level[1]];
            let sums = self.each_list(
                (level.len(), BATCH),
                |at| level[at],
                || (NONE, 0),
                |_| |_: &mut (u32, u64), target| !has(peeled, target),
                |sum, tree, left| {
                    if left > 0 || has(self.shared, tree) || has(self.sure, tree) {
                        return;
                    }
                    set(peeled, tree);
                    let above = self.parent[tree as usize].load(Relaxed);
                    self.top[tree as usize].store(SETTLED | above, Relaxed);
                    // Many in a row have the same above them.
                    if sum.0 != above {
                        let (before, amount) = std::mem::replace(sum, (above, 0));
                        if before != NONE {
                            units.add(before, amount);
                        }
                    }
                    sum.1 += units.get(tree);
                },
            );
            sums.into_iter()
                .filter(|&(above, _)| above != NONE)
                .for_each(|(above, sum)| units.add(above, sum));
        }
    }

    /// Point every reached tree at the nearest sure one above it, by way of its parents.
    fn regroup(&self) {
        parallel::ranges(self.top.len(), |lo, hi| {
            for tree in lo as u32..hi as u32 {
                let entry = &self.top[tree as usize];
                if entry.load(Relaxed) < SETTLED {
                    let above =
                        if has(self.sure, tree) { tree } else { self.parent[tree as usize].load(Relaxed) };
                    entry.store(above, Relaxed);
                }
            }
        });
        parallel::ranges(self.top.len(), |lo, hi| {
            for tree in lo as u32..hi as u32 {
                let mut head = self.top[tree as usize].load(Relaxed);
                if head >= SETTLED {
                    continue;
                }
                loop {
                    let above = self.top[head as usize].load(Relaxed);
                    if above == head {
                        break;
                    }
                    head = above;
                }
                // Every tree on the way gets the answer too.
                let mut at = tree;
                while at != head {
                    at = self.top[at as usize].swap(head, Relaxed);
                }
            }
        });
    }

    /// Compare both ends of every reference; how many trees turn out to be sure, and how many of those were in
    /// the region of `head`. Drops references to the head of a region: nothing more is to be learnt from them.
    fn compare(&self, head: u32) -> (usize, usize) {
        let found = self.each_list(
            (self.top.len(), STRETCH),
            |tree| tree as u32,
            || (0, 0),
            |tree| {
                let group = self.top[tree as usize].load(Relaxed);
                move |found: &mut (usize, usize), target| {
                    let seen = self.top[target as usize].load(Relaxed);
                    if group != NONE && seen != group && seen != target && set(self.sure, target) {
                        *found = (found.0 + 1, found.1 + usize::from(seen == head));
                        // What dominates the head of its region dominates it too.
                        let above = self.parent[seen as usize].load(Relaxed);
                        if above & SETTLED != 0 {
                            self.parent[target as usize].store(above, Relaxed);
                        }
                    }
                    seen != target
                }
            },
            |_, _, _| (),
        );
        found.into_iter().fold((0, 0), |all, some| (all.0 + some.0, all.1 + some.1))
    }
}

/// The trees under one head. A sure one among them is led to from outside too.
struct Region<'a> {
    graph: &'a Graph,
    /// A tree's head until it is numbered, then its number, then the tree above it.
    entries: &'a [AtomicU32],
    sure: &'a Bits,
    head: u32,
}

impl Links for Region<'_> {
    fn span(&self, node: u32) -> (usize, usize) {
        (self.graph.starts.get(node as usize), self.graph.starts.get(node as usize + 1))
    }

    fn target(&self, at: usize) -> u32 {
        self.graph.edges[at]
    }

    fn claim(&mut self, node: u32, number: u32) -> bool {
        let entry = &self.entries[node as usize];
        let free = entry.load(Relaxed) == self.head;
        if free {
            entry.store(NUMBERED | number, Relaxed);
        }
        free
    }

    fn number(&self, node: u32, order: &[u32]) -> Option<u32> {
        let entry = self.entries[node as usize].load(Relaxed);
        let number = entry & !NUMBERED;
        // Another region's trees have numbers of their own.
        (entry & NUMBERED != 0 && order.get(number as usize) == Some(&node)).then_some(number)
    }

    fn entered(&self, node: u32) -> bool {
        self.sure.get(node as usize)
    }
}
