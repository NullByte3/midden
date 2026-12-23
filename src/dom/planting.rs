//! Planting on all workers: each finds the trees of a block, and copies them into the tables that have those
//! of all blocks. Their place there is behind the trees of the blocks before, so a worker holds its own back
//! until it is known how many those have.

use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::regions::{self, Graph, Starts};
use super::trees::{Planted, Roots, Workspace, number_far};
use super::{NONE, share_out};
use crate::blocks::FAR;
use crate::objects::Objects;
use crate::parallel;
use crate::store::{Bits, Column};

/// Objects of a block with the one of it that dominates each: see [`Planted::joined`].
pub type Joined = Box<[(u16, u16)]>;

/// The trees of all blocks.
pub struct Trees {
    /// By block.
    pub roots: Vec<Roots>,
    pub joined: Vec<Mutex<Joined>>,
    /// By tree, its shallow units.
    pub units: Column<u32>,
    pub graph: Graph,
}

/// The tables while the workers fill them, with room for as many trees as there are objects: what is not
/// used of it takes no memory.
struct Tables<'t> {
    units: &'t [AtomicU32],
    several: &'t [AtomicU64],
    edges: &'t [AtomicU32],
    /// How many references to other trees each has, or [`Starts::MANY`] for the ones listed in `many`.
    degrees: &'t [AtomicU16],
    many: Mutex<Vec<(u32, u32)>>,
    /// By block, once its place is known.
    roots: Vec<OnceLock<(Roots, Joined)>>,
}

/// Where in the tables the blocks go.
struct Places {
    /// By block: its trees and their references, once they are counted.
    counts: Vec<Option<(usize, usize)>>,
    /// Where those of each block start, for the first blocks all of which are counted, and of the next.
    starts: Vec<(usize, usize)>,
}

impl Places {
    fn count(&mut self, at: usize, count: (usize, usize)) {
        self.counts[at] = Some(count);
        while let Some(Some((trees, edges))) = self.counts.get(self.starts.len() - 1) {
            let (tree, edge) = self.starts[self.starts.len() - 1];
            self.starts.push((tree + trees, edge + edges));
        }
    }

    fn of(&self, at: usize) -> Option<(usize, usize)> {
        self.starts[..self.starts.len() - 1].get(at).copied()
    }
}

impl Trees {
    /// Plant the trees of every block. `entered` has the objects something outside their block leads to.
    pub fn plant(objects: &Objects, entered: Bits) -> Trees {
        let (blocks, shapes) = (objects.blocks(), objects.shapes());
        let references = blocks.iter().map(|block| block.edge_count() as usize).sum();
        let mut units = Column::<u32>::zeroed(objects.len());
        let mut several = Bits::new(objects.len());
        let mut edges = Column::<u32>::zeroed(references);
        let mut degrees = Column::<u16>::zeroed(objects.len() + 1);
        let tables = Tables {
            units: units.atomics(),
            several: several.atomics(),
            edges: edges.atomics(),
            degrees: degrees.atomics(),
            many: Mutex::default(),
            roots: blocks.iter().map(|_| OnceLock::new()).collect(),
        };
        let places = Mutex::new(Places { counts: vec![None; blocks.len()], starts: vec![(0, 0)] });
        let place_of = |at: usize| places.lock().expect("no panic with the places").of(at);
        let held = parallel::fold(
            &objects.places(),
            || (Workspace::default(), Vec::<(usize, Planted)>::new()),
            |(workspace, held), &at| {
                let planted = workspace.plant(shapes, &blocks[at], &entered);
                let count = (planted.units.len(), *planted.starts.last().expect("the end") as usize);
                places.lock().expect("no panic with the places").count(at, count);
                held.push((at, planted));
                for (at, planted) in held.extract_if(.., |(at, _)| place_of(*at).is_some()) {
                    tables.fill(at, place_of(at).expect("known"), planted);
                }
            },
        );
        drop(entered);
        // The workspaces are done with before the rest is copied.
        let held: Vec<_> = held.into_iter().map(|(_, held)| held).collect();
        parallel::each(held, |held| {
            for (at, planted) in held {
                tables.fill(at, place_of(at).expect("all are counted"), planted);
            }
        });
        let starts = places.into_inner().expect("no panic with the places").starts;
        let Tables { many, roots, .. } = tables;
        let (roots, joined): (Vec<Roots>, Vec<Mutex<Joined>>) = roots
            .into_iter()
            .map(|slot| slot.into_inner().expect("every block is planted"))
            .map(|(roots, joined)| (roots, Mutex::new(joined)))
            .unzip();
        let &(trees, count) = starts.last().expect("the end");
        units.shorten(trees);
        several.shorten(trees);
        edges.shorten(count);
        degrees.shorten(trees + 1);
        let bounds: Vec<usize> = starts.into_iter().map(|(_, edge)| edge).collect();
        number_edges(objects, &roots, &mut edges, &bounds);
        let starts = Starts::of_degrees(degrees, many.into_inner().expect("no panic with the lists"));
        Trees { roots, joined, units, graph: Graph { starts, edges, several } }
    }
}

impl Tables<'_> {
    /// Copy the trees of the block at `at`, whose first tree and reference go to `place`. The references still
    /// go to places and far slots; those of a single object, which are the block's far slots, are left out.
    fn fill(&self, at: usize, (tree, edge): (usize, usize), planted: Planted) {
        let Planted { mut roots, joined, units, several, starts, edges } = planted;
        assert!(tree + units.len() < regions::MAX_TREES, "too many separate trees of objects");
        roots.renumber(tree as u32);
        for (slot, &units) in self.units[tree..].iter().zip(&units) {
            slot.store(units, Relaxed);
        }
        let shift = tree % 64;
        for (word, &bits) in (tree / 64..).zip(&several) {
            self.several[word].fetch_or(bits << shift, Relaxed);
            let more = if shift == 0 { 0 } else { bits >> (64 - shift) };
            if more != 0 {
                self.several[word + 1].fetch_or(more, Relaxed);
            }
        }
        for (tree, pair) in (tree as u32..).zip(starts.windows(2)) {
            let count = pair[1] - pair[0];
            let degree = u16::try_from(count).unwrap_or(Starts::MANY);
            if degree == Starts::MANY {
                self.many.lock().expect("no panic with the lists").push((tree, count));
            }
            self.degrees[tree as usize].store(degree, Relaxed);
        }
        for (slot, &edge) in self.edges[edge..].iter().zip(&edges) {
            slot.store(edge, Relaxed);
        }
        assert!(self.roots[at].set((roots, joined)).is_ok(), "a block is planted once");
    }
}

/// References of a block that are looked up at a time where they are its far targets.
const NUMBERED: usize = 1 << 16;

/// Turn what the trees reference into the numbers of trees.
fn number_edges(objects: &Objects, roots: &[Roots], edges: &mut [u32], bounds: &[usize]) {
    let shares = share_out(edges, bounds);
    objects.each_block(Vec::new, |far, at, block| {
        let mut edges = shares[at].lock().expect("no panic with the lists");
        if block.is_single() {
            parallel::batches(&mut edges, NUMBERED, |start, edges| {
                let mut trees = Vec::with_capacity(edges.len());
                number_far(objects, roots, &block.far()[start..][..edges.len()], &mut trees);
                edges.copy_from_slice(&trees);
            });
            return;
        }
        far.clear();
        number_far(objects, roots, block.far(), far);
        for edge in edges.iter_mut() {
            *edge = if *edge < FAR {
                roots[at].number(*edge).expect("a tree's root")
            } else {
                far[(*edge - FAR) as usize]
            };
        }
    });
    debug_assert!(edges.iter().all(|&edge| edge != NONE), "only what the dump has is referenced");
}
