//! Shortest root paths. Every path to an object goes through all of its dominators, so the shortest one is
//! made of the shortest from each dominator to the next, and each of those stays under the upper one. Only
//! the topmost dominator takes a walk over the heap from the roots, which goes no further than it is asked
//! to.

use super::dom::DominatorTree;
use super::dump::FastMap;
use super::graph::Graph;
use super::objects::Objects;
use super::parallel;
use super::store::Bits;
use super::sweep::{Sought, blocks_with, each_reference};

/// A level this wide or wider is split over the workers.
const PARALLEL_LEVEL: usize = 1 << 13;
/// Objects of a level a worker takes at a time.
const BATCH: usize = 1 << 11;
/// A level this wide or wider is worth a look from the other end: what leads to the object?
const WIDE_LEVEL: usize = 1 << 19;
/// Reading a block takes about as long as following the references of so many objects.
const OBJECTS_PER_BLOCK: usize = 1 << 12;

/// What a walk reads.
#[derive(Clone, Copy)]
pub struct Heap<'a> {
    pub objects: &'a Objects,
    pub graph: &'a Graph,
    pub tree: &'a DominatorTree,
}

/// A breadth-first walk, a level at a time. An object's parent is the first object, in the order they were
/// reached, with a reference to it.
struct Walk {
    /// Stay among the objects this one dominates; the roots' walk goes everywhere.
    under: u32,
    /// References to leave out.
    blocked: Vec<(u32, u32)>,
    seen: Bits,
    /// The objects reached last, whose references have not been followed.
    frontier: Vec<u32>,
    /// Parents that are not the object's dominator.
    differing: FastMap<u32, u32>,
}

/// The walk from the roots, shared by all paths.
#[derive(Default)]
pub struct RootWalk(Option<Walk>);

impl Walk {
    /// A walk from `under`, or from the roots when that is the graph root.
    fn new(heap: Heap, under: u32, blocked: Vec<(u32, u32)>) -> Walk {
        let mut seen = Bits::new(heap.objects.len());
        let frontier = if under == heap.graph.root { heap.graph.roots.clone() } else { vec![under] };
        for &object in &frontier {
            seen.set(object as usize);
        }
        Walk { under, blocked, seen, frontier, differing: FastMap::default() }
    }

    /// The path to `object` from where the walk starts, without the start itself unless that is a GC root.
    /// Empty when there is none.
    fn path(&mut self, heap: Heap, object: u32) -> Vec<u32> {
        // Levels of objects that lead to `object`: each references one of the level before.
        let mut behind = vec![Sought::new([object])];
        let mut known = Bits::new(0);
        loop {
            let last = behind.last().expect("the object itself");
            if last.any(|object| self.seen.get(object as usize)) {
                // The first of them in the order they were reached; none is of an earlier level but `object`.
                let from = self.frontier.iter().copied().find(|&object| last.has(object));
                return self.join(heap, from.unwrap_or(object), &behind);
            }
            if self.frontier.is_empty() || last.is_empty() {
                return Vec::new();
            }
            let wide = self.frontier.len() >= WIDE_LEVEL;
            let blocks = if wide { blocks_with(heap.objects, last) } else { Vec::new() };
            if !wide || blocks.len() * OBJECTS_PER_BLOCK > self.frontier.len() {
                self.advance(heap);
                continue;
            }
            if behind.len() == 1 {
                known = Bits::new(heap.objects.len());
                known.set(object as usize);
            }
            let heap = (heap.objects, heap.tree);
            let parts = each_reference(heap, &blocks, last, Vec::new, |next: &mut Vec<u32>, from, to, _| {
                if next.last() != Some(&from)
                    && !known.get(from as usize)
                    && !self.blocked.contains(&(from, to))
                {
                    next.push(from);
                }
            });
            let next = parts.concat();
            for &from in &next {
                known.set(from as usize);
            }
            behind.push(Sought::new(next));
        }
    }

    /// The path to `from`, which was reached, and on through the levels `behind`, whose last has it.
    fn join(&self, heap: Heap, from: u32, behind: &[Sought]) -> Vec<u32> {
        let mut path = Vec::new();
        let mut at = from;
        while at != self.under {
            path.push(at);
            at = self.differing.get(&at).copied().unwrap_or_else(|| heap.tree.above(heap.objects, at));
        }
        path.reverse();
        at = from;
        for level in behind.iter().rev().skip(1) {
            let leads = heap.objects.edges(at).filter(|&(to, _)| !self.blocked.contains(&(at, to)));
            at = leads.map(|(to, _)| to).find(|&to| level.has(to)).expect("it leads there");
            path.push(at);
        }
        path
    }

    /// Follow the references of every object reached last.
    fn advance(&mut self, heap: Heap) {
        // The workers list what is new to the level; the first of equal finds counts, in level order.
        let level = std::mem::take(&mut self.frontier);
        let batches: Vec<&[u32]> = level.chunks(BATCH).collect();
        let find = |batch: &&[u32]| {
            let mut found = Vec::new();
            for &from in *batch {
                found.extend(heap.objects.edges(from).filter_map(|(to, _)| self.follow(heap, from, to)));
            }
            found
        };
        let found = if level.len() < PARALLEL_LEVEL {
            batches.iter().map(find).collect()
        } else {
            parallel::items(&batches, find)
        };
        for Found { from, to, differs } in found.into_iter().flatten() {
            if self.seen.get(to as usize) {
                continue;
            }
            self.seen.set(to as usize);
            self.frontier.push(to);
            if differs {
                self.differing.insert(to, from);
            }
        }
    }

    /// What one reference leads to, when that is new to the walk.
    fn follow(&self, heap: Heap, from: u32, to: u32) -> Option<Found> {
        if self.seen.get(to as usize) || self.blocked.contains(&(from, to)) {
            return None;
        }
        let above = heap.tree.above(heap.objects, to);
        // What dominates an object under the start is met before the object.
        let inside = self.under == heap.graph.root
            || above == self.under
            || (above != heap.graph.root && self.seen.get(above as usize));
        inside.then_some(Found { from, to, differs: above != from })
    }
}

/// An object a walk reaches from another, and whether that is not its dominator.
struct Found {
    from: u32,
    to: u32,
    differs: bool,
}

/// The path from `above` to `object`, which it dominates, without `above`.
fn descend(heap: Heap, above: u32, object: u32, blocked: &[(u32, u32)]) -> Vec<u32> {
    if !blocked.contains(&(above, object)) && heap.objects.edges(above).any(|(to, _)| to == object) {
        return vec![object];
    }
    Walk::new(heap, above, blocked.to_vec()).path(heap, object)
}

/// Up to `limit` root paths to `object`, the root end first, that arrive through different referrers: each
/// search leaves out the last reference of the paths found so far. None when no root reaches it.
pub fn paths(heap: Heap, from_roots: &mut RootWalk, object: u32, limit: usize) -> Vec<Vec<u32>> {
    if !heap.tree.reached(heap.objects, object) {
        return Vec::new();
    }
    let walk = from_roots.0.get_or_insert_with(|| Walk::new(heap, heap.graph.root, Vec::new()));
    let mut above = heap.tree.dominators_of(heap.objects, object);
    above.reverse();
    // The way to the object's dominator is the same in all of them.
    let mut way = Vec::new();
    for (at, &dominator) in above.iter().enumerate() {
        let next =
            if at == 0 { walk.path(heap, dominator) } else { descend(heap, above[at - 1], dominator, &[]) };
        way.extend(next);
    }
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut blocked = Vec::new();
    while out.len() < limit.max(1) {
        let last = match above.last() {
            Some(&dominator) => descend(heap, dominator, object, &blocked),
            None if blocked.is_empty() => walk.path(heap, object),
            None => Walk::new(heap, heap.graph.root, blocked.clone()).path(heap, object),
        };
        if last.is_empty() {
            break;
        }
        let path = [&way[..], &last].concat();
        // A GC root has no other path worth a look.
        let Some(&[referrer, _]) = path.last_chunk() else { return vec![path] };
        blocked.push((referrer, object));
        out.push(path);
    }
    out
}
