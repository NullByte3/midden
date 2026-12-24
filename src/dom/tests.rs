//! Small heaps written out as dumps and taken through the index pass, against slow and simple answers. Tests
//! read blocks of a few objects, so that most references go from one to another.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::*;
use crate::blocks::BLOCK_LEN;
use crate::cache;
use crate::dump::ArrayHashes;
use crate::graph::ReferencePolicy;
use crate::hprof::Reader;
use crate::index::{self, Index};
use crate::paths::{self, RootWalk};
use crate::sizes::SizeMode;
use crate::source::Progress;

const CLASSES: u64 = 5;
/// Objects per heap segment, when there are several.
const PER_SEGMENT: u32 = 7;
/// The class of the objects without references: `long[]`.
const LEAVES: u64 = CLASSES;

/// A heap of arrays: `edges` has what each references, and one without references is a `long[]` of `leaf`
/// elements. `per_block` of them come before a gap in the ids, which starts a new block. An odd number of
/// objects is written in many heap segments, an even one in a single one.
struct Fixture<'e> {
    edges: &'e [Vec<u32>],
    roots: &'e [u32],
    leaf: u32,
    per_block: usize,
}

impl Fixture<'_> {
    fn id(&self, object: u32) -> u64 {
        let gaps = object as usize / self.per_block;
        0x1000_0000 + u64::from(object) * 64 + gaps as u64 * (4 << 20)
    }

    fn write(&self, out: &mut Vec<u8>) {
        fn record(out: &mut Vec<u8>, tag: u8, body: &[u8]) {
            out.extend([&[tag, 0, 0, 0, 0][..], &(body.len() as u32).to_be_bytes(), body].concat());
        }
        out.extend(b"JAVA PROFILE 1.0.2\0\0\0\0\x08\0\0\0\0\0\0\0\0");
        let names = (0..CLASSES).map(|class| format!("[LClass{class};")).chain(["[J".to_string()]);
        let mut heap = Vec::new();
        for (class, name) in (0u64..).zip(names) {
            let (symbol, id) = (class + 1, class * 8 + 0x100);
            record(out, 0x01, &[&symbol.to_be_bytes(), name.as_bytes()].concat());
            let serial = (class as u32 + 1).to_be_bytes();
            record(out, 0x02, &[&serial[..], &id.to_be_bytes(), &[0; 4], &symbol.to_be_bytes()].concat());
            // No superclass, loader, fields or statics.
            heap.extend([&[0x20][..], &id.to_be_bytes(), &[0; 4 + 6 * 8 + 4 + 3 * 2]].concat());
        }
        for &root in self.roots {
            heap.extend([&[0xff][..], &self.id(root).to_be_bytes()].concat());
        }
        for (object, targets) in (0u32..).zip(self.edges) {
            if self.in_segments() && object % PER_SEGMENT == PER_SEGMENT - 1 {
                record(out, 0x1c, &std::mem::take(&mut heap));
            }
            let id = self.id(object).to_be_bytes();
            if targets.is_empty() {
                heap.extend([&[0xc3][..], &id, &[0; 4], &self.leaf.to_be_bytes(), &[11]].concat());
                continue;
            }
            let class = u64::from(object) % CLASSES * 8 + 0x100;
            let len = (targets.len() as u32).to_be_bytes();
            heap.extend([&[0x22][..], &id, &[0; 4], &len, &class.to_be_bytes()].concat());
            for &target in targets {
                heap.extend(self.id(target).to_be_bytes());
            }
        }
        record(out, 0x1c, &heap);
        record(out, 0x2c, &[]);
    }

    fn in_segments(&self) -> bool {
        !self.edges.len().is_multiple_of(2)
    }

    fn index(&self) -> (Dump, Graph) {
        static FILES: AtomicU32 = AtomicU32::new(0);
        let name = format!("midden-test-{}-{}.hprof", std::process::id(), FILES.fetch_add(1, Relaxed));
        let path: PathBuf = std::env::temp_dir().join(name);
        let mut bytes = Vec::new();
        self.write(&mut bytes);
        std::fs::File::create(&path).unwrap().write_all(&bytes).unwrap();
        let (reader, header) = Reader::open(&path).unwrap();
        let policy = ReferencePolicy { soft: false, weak: false };
        let options = index::Options { policy, sizes: SizeMode::Mat, string_hashes: false };
        let progress = Arc::new(Progress::new(false));
        let reopen = || Ok(Reader::open(&path)?.0);
        let (Index { dump, graph, .. }, _) =
            index::index("test", reader, header, options, &progress, reopen).unwrap();
        std::fs::remove_file(&path).unwrap();
        // The class objects have a block of their own, and so do arrays of many objects. The workers start
        // new ones where they start to read.
        let blocks = self.edges.len().div_ceil(self.per_block.min(BLOCK_LEN)) + 1;
        let is_giant = |targets: &Vec<u32>| targets.len() >= index::GIANT_ARRAY as usize;
        if self.in_segments() || self.edges.iter().any(is_giant) {
            assert!(dump.objects.blocks().len() >= blocks);
        } else {
            assert_eq!(dump.objects.blocks().len(), blocks);
        }
        for object in 0..self.edges.len() as u32 {
            assert_eq!(dump.lookup(self.id(object)), Some(object));
        }
        (dump, graph)
    }

    fn dominators(&self) -> (Dump, Graph, DominatorTree) {
        let (dump, graph) = self.index();
        let mut tree = dominators(&graph, &dump, &Spare { steps: 0, run: &|_| {} });
        tree.weigh(&dump.objects, dump.classes.len());
        (dump, graph, tree)
    }
}

/// The parents an ordinary breadth-first walk gives, optionally without an object or some references.
fn reference_parents(edges: &[Vec<u32>], roots: &[u32], removed: u32, blocked: &[(u32, u32)]) -> Vec<u32> {
    let mut parent = vec![NONE; edges.len()];
    let mut queue = Vec::new();
    for &root in roots {
        if root != removed && parent[root as usize] == NONE {
            parent[root as usize] = ROOT;
            queue.push(root);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let from = queue[head];
        head += 1;
        for &to in &edges[from as usize] {
            if to != removed && parent[to as usize] == NONE && !blocked.contains(&(from, to)) {
                parent[to as usize] = from;
                queue.push(to);
            }
        }
    }
    parent
}

/// Removing a dominator makes everything under it unreachable, which gives the tree, the retained sizes and
/// what each class retains without any of the steps the real ones take.
fn check(fixture: &Fixture) {
    let Fixture { edges, roots, .. } = *fixture;
    let (dump, graph, tree) = fixture.dominators();
    let objects = &dump.objects;
    let parents = reference_parents(edges, roots, NONE, &[]);
    let all = 0..edges.len() as u32;
    let is_live = |object: u32| parents[object as usize] != NONE;
    let under: Vec<Vec<u32>> = all
        .clone()
        .map(|removed| {
            let without = reference_parents(edges, roots, removed, &[]);
            all.clone().filter(|&object| is_live(object) && without[object as usize] == NONE).collect()
        })
        .collect();
    let bytes = |object: u32| u64::from(objects.shallow(object as usize));
    let above = |object: u32| {
        let above = all.clone().filter(|&one| one != object && under[one as usize].contains(&object));
        above.min_by_key(|&one| under[one as usize].len()).unwrap_or(graph.root)
    };
    for object in all.clone() {
        let (expected, kept) = if is_live(object) {
            (above(object), under[object as usize].clone())
        } else {
            (NONE, vec![object])
        };
        assert_eq!(tree.above(objects, object), expected, "above {object} of {edges:?}");
        let retained: u64 = kept.iter().map(|&object| bytes(object)).sum();
        assert_eq!(tree.retained(objects, object), retained, "under {object} of {edges:?}");
        let children =
            tree.fold_children(objects, object, Vec::new, |children, child, _| children.push(child));
        let mut children = children.concat();
        children.sort_unstable();
        let expected: Vec<u32> =
            all.clone().filter(|&child| is_live(child) && above(child) == object).collect();
        assert_eq!(children, expected, "children of {object} of {edges:?}");
        let Some(found) = tree.under(objects, object) else {
            assert!(!is_live(object));
            continue;
        };
        let counts = tree.tally_under(objects, &found);
        assert_eq!(counts.values().map(|&(count, _)| count).sum::<u64>(), kept.len() as u64);
        assert_eq!(counts.values().map(|&(_, bytes)| bytes).sum::<u64>(), retained);
    }
    let live = all.clone().filter(|&object| is_live(object));
    assert_eq!(
        (tree.reached, tree.reached_bytes),
        (live.clone().count() as u64, live.clone().map(bytes).sum())
    );

    let tree = dominators(&graph, &dump, &Spare { steps: 0, run: &|_| {} });
    let census = tree.census(objects, dump.classes.len(), &[]);
    for class in 0..=LEAVES as u32 {
        let of_class = |object: u32| objects.class(object as usize) == class;
        let kept =
            |object: &u32| all.clone().any(|one| of_class(one) && under[one as usize].contains(object));
        let retained: u64 = live.clone().filter(kept).map(bytes).sum();
        assert_eq!(census.retained[class as usize], retained, "class {class} of {edges:?}");
        assert_eq!(
            census.live[class as usize],
            live.clone().filter(|&object| of_class(object)).count() as u64
        );
    }
}

/// Every object's root paths, against a walk of the whole heap for each.
fn check_paths(fixture: &Fixture, limit: usize) {
    let (dump, graph, tree) = fixture.dominators();
    let heap = paths::Heap { objects: &dump.objects, graph: &graph, tree: &tree };
    let mut walk = RootWalk::default();
    for object in 0..fixture.edges.len() as u32 {
        let (mut expected, mut blocked) = (Vec::new(), Vec::new());
        while expected.len() < limit {
            let parents = reference_parents(fixture.edges, &graph.roots, NONE, &blocked);
            if parents[object as usize] == NONE {
                break;
            }
            let up = |&at: &u32| Some(parents[at as usize]).filter(|&above| above != ROOT);
            let mut path: Vec<u32> = std::iter::successors(Some(object), up).collect();
            path.reverse();
            blocked.extend(path.last_chunk().map(|&[from, to]| (from, to)));
            let is_root = path.len() == 1;
            expected.push(path);
            if is_root {
                break;
            }
        }
        // A path that ends at the object as a root is only given when it is the first.
        let found = paths::paths(heap, &mut walk, object, limit);
        assert_eq!(found, expected, "paths to {object} of {:?} from {:?}", fixture.edges, fixture.roots);
    }
}

/// Reproducible numbers that look random.
struct Dice(u64);

impl Dice {
    fn below(&mut self, count: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (self.0 >> 32) as u32 % count
    }

    /// References from anywhere to anywhere.
    fn tangle(&mut self, objects: u32, most: u32) -> Vec<Vec<u32>> {
        (0..objects).map(|_| (0..self.below(most)).map(|_| self.below(objects)).collect()).collect()
    }

    /// A tree whose objects are near what leads to them, as in a real heap, with some references across.
    fn tree(&mut self, objects: u32, across: u32) -> Vec<Vec<u32>> {
        let mut edges = vec![Vec::new(); objects as usize];
        for object in 1..objects {
            edges[(object - 1 - self.below(object.min(6))) as usize].push(object);
        }
        for _ in 0..across {
            edges[self.below(objects) as usize].push(self.below(objects));
        }
        edges
    }
}

#[test]
fn small_heaps() {
    let check = |edges: &[Vec<u32>], roots: &[u32]| {
        for per_block in [1 << 20, 4] {
            check(&Fixture { edges, roots, leaf: 0, per_block });
        }
    };
    check(&[vec![], vec![], vec![]], &[0, 1, 1]);
    check(&[vec![1], vec![0], vec![]], &[]);
    check(&[vec![1, 2, 2, 4], vec![3], vec![3], vec![1], vec![], vec![]], &[0, 4]);
}

#[test]
fn dominators_match_removal() {
    let mut dice = Dice(1);
    for case in 0..200 {
        let edges = if case % 4 == 0 { dice.tangle(24, 2 + case % 5) } else { dice.tree(40, case % 23) };
        let roots = if case % 3 > 0 { vec![0] } else { vec![0, 5, 12] };
        let per_block = [1 << 20, 4, 7, 13][dice.below(4) as usize];
        check(&Fixture { edges: &edges, roots: &roots, leaf: 3, per_block });
    }
}

#[test]
fn sums_beyond_four_bytes() {
    // Leaves of a gigabyte each.
    let edges = [vec![1, 2, 3], vec![4, 5], vec![6, 7], vec![], vec![], vec![], vec![], vec![]];
    for per_block in [1 << 20, 4] {
        check(&Fixture { edges: &edges, roots: &[0], leaf: 1 << 27, per_block });
    }
}

#[test]
fn paths_match_walks() {
    let mut dice = Dice(7);
    for case in 0..100 {
        let edges = if case % 2 == 0 { dice.tangle(24, 2 + case % 5) } else { dice.tree(40, case % 23) };
        let roots = if case % 3 > 0 { vec![0] } else { vec![0, 5, 12] };
        for limit in [1, 3] {
            check_paths(&Fixture { edges: &edges, roots: &roots, leaf: 0, per_block: 4 }, limit);
        }
    }
}

#[test]
fn cache_brings_all_back() {
    let edges = Dice(3).tree(3000, 900);
    let (dump, graph) = Fixture { edges: &edges, roots: &[0, 7], leaf: 2, per_block: 40 }.index();
    let path = std::env::temp_dir().join(format!("midden-test-{}-index.bin", std::process::id()));
    let policy = ReferencePolicy { soft: false, weak: false };
    let key = cache::Key { file_size: 1, mtime: 2, reference_policy: policy, sizes: SizeMode::Mat };
    cache::start(&path, &key, &ArrayHashes::default()).unwrap().finish(&dump, &graph).unwrap();
    assert!(cache::load(&path, &cache::Key { mtime: 3, ..key }, "test", false).is_none());
    assert!(cache::load(&path, &key, "test", true).is_none(), "it has no String hashes");
    let (cached, its, _) = cache::load(&path, &key, "test", false).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!((&its.roots, its.edge_count, its.root), (&graph.roots, graph.edge_count, graph.root));
    for object in 0..dump.objects.len() as u32 {
        let id = dump.objects.id(object as usize);
        assert_eq!((cached.objects.id(object as usize), cached.lookup(id)), (id, Some(object)));
        assert_eq!(cached.class_name(object), dump.class_name(object));
        assert_eq!(cached.objects.shallow(object as usize), dump.objects.shallow(object as usize));
        assert!(cached.objects.edges(object).eq(dump.objects.edges(object)));
    }
}

#[test]
fn wide_and_deep() {
    let count = 100_000;
    let chain: Vec<Vec<u32>> =
        (0..count).map(|object| if object + 1 < count { vec![object + 1] } else { vec![] }).collect();
    let mut star = vec![Vec::new(); count as usize];
    star[0] = (1..count - 1).collect();
    for per_block in [1 << 20, 1 << 10, 100] {
        let (dump, graph, tree) = Fixture { edges: &chain, roots: &[0], leaf: 0, per_block }.dominators();
        let bytes = |object: u32| u64::from(dump.objects.shallow(object as usize));
        let mut retained = 0;
        for object in (0..count).rev() {
            retained += bytes(object);
            assert_eq!(tree.retained(&dump.objects, object), retained);
            assert_eq!(tree.above(&dump.objects, object), if object == 0 { graph.root } else { object - 1 });
        }

        let (dump, _, tree) = Fixture { edges: &star, roots: &[0], leaf: 0, per_block }.dominators();
        assert_eq!(tree.reached, u64::from(count) - 1);
        let children = tree.fold_children(&dump.objects, 0, || 0, |count, _, _| *count += 1);
        assert_eq!(children.into_iter().sum::<u32>(), count - 2);
        assert_eq!(tree.above(&dump.objects, count - 1), NONE);
        assert!((1..count - 1).all(|object| tree.above(&dump.objects, object) == 0));
    }
}
