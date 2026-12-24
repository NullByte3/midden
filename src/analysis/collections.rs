//! Collection sizing: entries against capacity for the JDK collections, sparse arrays,
//! empty collections and hash collisions, plus the key/value walk the inspector uses.

use std::collections::HashSet;

use super::{Heap, Objects};
use crate::blocks::{self, Block};
use crate::dump::{Dump, FastMap, NONE};
use crate::graph::ARRAY_ELEMENT;
use crate::parallel;

/// How a collection class stores its elements; labels are field name ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Elements sit in an array field (`ArrayList`, `ArrayDeque`, `PriorityQueue`).
    Array(u32),
    /// Buckets of nodes chained by a field (`HashMap`, Hashtable, `ConcurrentHashMap`).
    Hash { table: u32, next: u32 },
    /// Alternating key/value slots (`IdentityHashMap`).
    Identity(u32),
    /// A red-black tree (`TreeMap`).
    Tree { root: u32, left: u32, right: u32 },
    /// A node list (`LinkedList`, the linked queues).
    Linked { head: u32, next: u32 },
    /// Wraps another collection (`HashSet` over a `HashMap`).
    Delegate(u32),
}

const KNOWN: [(&str, &[&str]); 21] = [
    ("java.util.ArrayList", &["array", "elementData"]),
    ("java.util.Vector", &["array", "elementData"]),
    ("java.util.ArrayDeque", &["array", "elements"]),
    ("java.util.PriorityQueue", &["array", "queue"]),
    ("java.util.concurrent.CopyOnWriteArrayList", &["array", "array"]),
    ("java.util.EnumMap", &["array", "vals"]),
    ("java.util.HashMap", &["hash", "table", "next"]),
    ("java.util.Hashtable", &["hash", "table", "next"]),
    ("java.util.WeakHashMap", &["hash", "table", "next"]),
    ("java.util.concurrent.ConcurrentHashMap", &["hash", "table", "next"]),
    ("java.util.IdentityHashMap", &["identity", "table"]),
    ("java.util.TreeMap", &["tree", "root", "left", "right"]),
    ("java.util.LinkedList", &["linked", "first", "next"]),
    ("java.util.concurrent.ConcurrentLinkedQueue", &["linked", "head", "next"]),
    ("java.util.concurrent.ConcurrentLinkedDeque", &["linked", "head", "next"]),
    ("java.util.concurrent.LinkedBlockingQueue", &["linked", "head", "next"]),
    ("java.util.concurrent.LinkedBlockingDeque", &["linked", "first", "next"]),
    ("java.util.HashSet", &["delegate", "map"]),
    ("java.util.TreeSet", &["delegate", "m"]),
    ("java.util.Properties", &["delegate", "map"]),
    ("java.util.concurrent.CopyOnWriteArraySet", &["delegate", "al"]),
];

/// The shape of every class: its own if known, else the nearest known
/// superclass that actually has the fields.
pub fn shapes(dump: &Dump) -> Vec<Option<Shape>> {
    let mut own: Vec<Option<Shape>> = vec![None; dump.classes.len()];
    for (name, spec) in KNOWN {
        let Some(class) = dump.class_named(name) else { continue };
        let label = |field: &str| dump.field_offset(class, field).and(dump.name_id(field));
        let shape = match spec {
            ["array", field] => label(field).map(Shape::Array),
            ["hash", table_field, next_field] => label(table_field)
                .zip(dump.name_id(next_field))
                .map(|(table, next)| Shape::Hash { table, next }),
            ["identity", field] => label(field).map(Shape::Identity),
            ["tree", root_field, left_field, right_field] => label(root_field)
                .zip(dump.name_id(left_field))
                .zip(dump.name_id(right_field))
                .map(|((root, left), right)| Shape::Tree { root, left, right }),
            ["linked", head_field, next_field] => label(head_field)
                .zip(dump.name_id(next_field))
                .map(|(head, next)| Shape::Linked { head, next }),
            ["delegate", field] => label(field).map(Shape::Delegate),
            _ => None,
        };
        own[class as usize] = shape;
    }
    (0..dump.classes.len() as u32)
        .map(|class| dump.ancestry(class).find_map(|ancestor| own[ancestor as usize]))
        .collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollectionStats {
    pub entries: u64,
    pub capacity: u64,
    /// Non-empty buckets, for hash tables.
    pub used_buckets: u64,
    /// The backing array, or `NONE`.
    pub backing: u32,
}

/// One collection class, summed over its reachable instances.
#[derive(Default)]
pub struct CollectionRow {
    pub class: u32,
    pub instances: u64,
    pub entries: u64,
    pub capacity: u64,
    pub wasted: u64,
    pub empty: u64,
    pub collisions: u64,
}

/// An under-filled collection or array.
pub struct Sparse {
    pub object: u32,
    pub stats: CollectionStats,
    pub wasted: u64,
}

#[derive(Default)]
pub struct Collections {
    pub rows: Vec<CollectionRow>,
    /// Under-filled collections and plain arrays, most waste first.
    pub sparse: Vec<Sparse>,
    /// Hash tables with the most chained entries: `(object, stats)`.
    pub colliding: Vec<(u32, CollectionStats)>,
    /// Empty collections and the bytes they and their private arrays take.
    pub empty: Objects,
}

/// The object arrays of one block, by place: their lengths and how many elements are set.
#[derive(Default)]
struct Arrays {
    first: u32,
    sizes: Vec<(u32, u32)>,
}

/// What [`Arrays`] has for an object that is no object array.
const NO_ARRAY: (u32, u32) = (0, u32::MAX);

const MAX_STEPS: usize = 1 << 24;
/// Wrappers (a `HashSet` over its `HashMap` and the like) followed to the collection inside.
const MAX_DELEGATE_DEPTH: usize = 4;
/// Object arrays at least this long and half empty, owned by no collection, count as sparse.
const SPARSE_ARRAY_MIN_LEN: u32 = 1024;
/// Collections this big and half empty count as sparse.
const SPARSE_MIN_CAPACITY: u64 = 64;
/// Hash tables with this many entries in under half as many buckets count as colliding.
const COLLIDING_MIN_ENTRIES: u64 = 64;
/// Sparse and colliding collections kept, largest first.
const MAX_LISTED: usize = 100;

impl Heap<'_> {
    pub fn shape_of(&self, object: u32) -> Option<Shape> {
        self.shapes[self.class(object) as usize]
    }

    /// Walk a collection's elements: `(key or None, value)`, at most `limit`.
    pub fn entries(&self, collection: u32, limit: usize) -> Vec<(Option<u32>, u32)> {
        let mut out = Vec::new();
        self.walk(collection, 0, &mut |key, value| {
            out.push((key, value));
            out.len() < limit
        });
        out
    }

    /// A collection another one wraps (a `HashSet`'s map): counted under the wrapper.
    fn wrapped(&self, collection: u32) -> bool {
        let dominator = self.dominator(collection);
        dominator != self.graph.root
            && matches!(self.shape_of(dominator), Some(Shape::Delegate(field)) if self.dump.objects.field(dominator, field) == Some(collection))
    }

    pub fn measure(&self, collection: u32) -> Option<CollectionStats> {
        self.measure_with(collection, &Arrays::default(), 0)
    }

    /// The length of an array and how many of its elements are set. `arrays` has those of one block at hand.
    fn array_size(&self, array: u32, arrays: &Arrays) -> (u64, u64) {
        let at_hand = arrays.sizes.get(array.wrapping_sub(arrays.first) as usize).copied();
        let (len, set) = at_hand.filter(|&size| size != NO_ARRAY).unwrap_or_else(|| {
            let objects = &self.dump.objects;
            (objects.get(array as usize).len, objects.degree(array) as u32)
        });
        (u64::from(len), u64::from(set))
    }

    fn measure_with(&self, collection: u32, arrays: &Arrays, depth: usize) -> Option<CollectionStats> {
        let objects = &self.dump.objects;
        let mut stats = CollectionStats { backing: NONE, ..CollectionStats::default() };
        match self.shape_of(collection)? {
            Shape::Array(field) => {
                stats.backing = objects.field(collection, field)?;
                (stats.capacity, stats.entries) = self.array_size(stats.backing, arrays);
            }
            Shape::Identity(field) => {
                let array = objects.field(collection, field)?;
                stats.backing = array;
                stats.capacity = self.array_size(array, arrays).0 / 2;
                stats.entries = objects
                    .edges(array)
                    .filter(|(_, label)| (label & !ARRAY_ELEMENT).is_multiple_of(2))
                    .count() as u64;
            }
            Shape::Hash { table, next } => {
                let Some(buckets) = objects.field(collection, table) else { return Some(stats) };
                stats.backing = buckets;
                (stats.capacity, stats.used_buckets) = self.array_size(buckets, arrays);
                stats.entries = self.count_hash_nodes(buckets, next);
            }
            Shape::Tree { root, left, right } => {
                let nodes =
                    objects.field(collection, root).map(|root| self.count_tree_nodes(root, left, right));
                stats.entries = nodes.unwrap_or(0);
                stats.capacity = stats.entries;
            }
            Shape::Linked { head, next } => {
                let queue = self.labels.get("queue");
                let nodes = objects.field(collection, head).map(|head| self.count_chain(head, next, queue));
                stats.entries = nodes.unwrap_or(0);
                stats.capacity = stats.entries;
            }
            Shape::Delegate(field) => {
                if depth > MAX_DELEGATE_DEPTH {
                    return None;
                }
                return self.measure_with(objects.field(collection, field)?, arrays, depth + 1);
            }
        }
        Some(stats)
    }

    /// Visit each `(key, value)` until `f` returns false.
    fn walk(&self, collection: u32, depth: usize, f: &mut dyn FnMut(Option<u32>, u32) -> bool) {
        let objects = &self.dump.objects;
        let (key, item) = (self.labels.get("key"), self.labels.get("item"));
        // HashMap nodes call it `value`, ConcurrentHashMap nodes `val`.
        let values = [self.labels.get("value"), self.labels.get("val")];
        let value_of = |node: u32| values.iter().flatten().find_map(|&label| objects.field(node, label));
        let Some(shape) = self.shape_of(collection) else { return };
        match shape {
            Shape::Array(field) | Shape::Identity(field) => {
                let Some(array) = objects.field(collection, field) else { return };
                if matches!(shape, Shape::Array(_)) {
                    for (element, _) in objects.edges(array) {
                        if !f(None, element) {
                            return;
                        }
                    }
                } else {
                    let mut pending: Option<u32> = None;
                    for (element, label) in objects.edges(array) {
                        if (label & !ARRAY_ELEMENT).is_multiple_of(2) {
                            pending = Some(element);
                        } else if !f(pending.take(), element) {
                            return;
                        }
                    }
                }
            }
            Shape::Hash { table, next } => {
                let Some(buckets) = objects.field(collection, table) else { return };
                let key_of = |node: u32| {
                    key.and_then(|label| objects.field(node, label)).or_else(|| self.referent_of(node))
                };
                let entry_of = |node: u32| value_of(node).map(|value| (key_of(node), value));
                for start in self.chain_starts(buckets) {
                    if !self.chain_entries(start, next, entry_of, f) {
                        return;
                    }
                }
            }
            Shape::Tree { root, left, right } => {
                let Some(root_node) = objects.field(collection, root) else { return };
                let entry_of = |node: u32| {
                    value_of(node).map(|value| (key.and_then(|label| objects.field(node, label)), value))
                };
                self.tree_entries(root_node, [right, left], entry_of, f);
            }
            Shape::Linked { head, next } => {
                let Some(head_node) = objects.field(collection, head) else { return };
                let entry_of =
                    |node: u32| item.and_then(|label| objects.field(node, label)).map(|value| (None, value));
                self.chain_entries(head_node, next, entry_of, f);
            }
            Shape::Delegate(field) => {
                if let Some(inner) = objects.field(collection, field).filter(|_| depth <= MAX_DELEGATE_DEPTH)
                {
                    self.walk(inner, depth + 1, f);
                }
            }
        }
    }

    /// The nodes of a hash table's buckets, chained by `next`.
    fn count_hash_nodes(&self, table: u32, next: u32) -> u64 {
        let objects = &self.dump.objects;
        let (first, queue) = (self.labels.get("first"), self.labels.get("queue"));
        // Most buckets have one node, whose shape says that nothing comes after it.
        let alone = self.alone.get_or_init(|| {
            let alone = |shape: &blocks::Shape| {
                let labels = objects.shapes().labels_in_order(shape);
                let is_chained = |label: u32| label == next || Some(label) == first;
                labels.is_some_and(|(written, after)| !written.chain(after).any(is_chained))
            };
            (next, objects.shapes().list().iter().map(alone).collect())
        });
        let count = |(head, _)| {
            if alone.0 == next && objects.shape_id(head).is_some_and(|shape| alone.1[shape as usize]) {
                return 1;
            }
            let start = first.and_then(|label| objects.field(head, label)).unwrap_or(head);
            self.count_chain(start, next, queue)
        };
        let edges = objects.edges(table);
        if !edges.are_many() {
            return edges.map(count).sum();
        }
        // A leaked table can have many millions of buckets.
        parallel::items(&edges.parts(), |edges| edges.clone().map(count).sum::<u64>()).into_iter().sum()
    }

    /// The nodes [`Heap::chain_until`] visits when nothing stops it. A chain longer than the dump has objects
    /// goes round in a circle, up to the limit.
    fn count_chain(&self, node: u32, next: u32, queue: Option<u32>) -> u64 {
        let (mut nodes, most) = (0, self.dump.objects.len().min(MAX_STEPS));
        let ended = self.chain_until(node, next, queue, &mut |_| {
            nodes += 1;
            nodes <= most
        });
        if ended { nodes as u64 } else { MAX_STEPS as u64 }
    }

    /// The nodes [`Heap::tree_nodes`] visits when nothing stops it.
    fn count_tree_nodes(&self, root: u32, left: u32, right: u32) -> u64 {
        let (mut nodes, most) = (0, self.dump.objects.len());
        self.tree_nodes(root, left, right, &mut |_| {
            nodes += 1;
            nodes <= most
        });
        if nodes <= most {
            return nodes as u64;
        }
        // More nodes than objects: some are met again, and when one is under itself there is no end.
        if self.tree_loops(root, left, right) {
            return MAX_STEPS as u64;
        }
        nodes = 0;
        self.tree_nodes(root, left, right, &mut |_| {
            nodes += 1;
            true
        });
        nodes as u64
    }

    /// Whether some node of a corrupt tree is under itself.
    fn tree_loops(&self, root: u32, left: u32, right: u32) -> bool {
        let objects = &self.dump.objects;
        // Nodes done with, and open ones.
        let mut state: FastMap<u32, bool> = FastMap::default();
        let mut stack = vec![(root, false)];
        while let Some((node, done)) = stack.pop() {
            if done {
                state.insert(node, true);
                continue;
            }
            match state.get(&node) {
                Some(true) => continue,
                Some(false) => return true,
                None => {}
            }
            state.insert(node, false);
            stack.push((node, true));
            stack.extend([left, right].iter().filter_map(|&side| Some((objects.field(node, side)?, false))));
        }
        false
    }

    /// The first node of each bucket of a hash table, the ones of tree bins via `first`.
    fn chain_starts(&self, table: u32) -> impl Iterator<Item = u32> + '_ {
        let (objects, first) = (&self.dump.objects, self.labels.get("first"));
        let start = move |head| first.and_then(|label| objects.field(head, label)).unwrap_or(head);
        objects.edges(table).map(move |(head, _)| start(head))
    }

    /// Hand the entries of a chain's nodes to `f` until that returns false; whether it never did.
    fn chain_entries(
        &self,
        start: u32,
        next: u32,
        entry_of: impl Fn(u32) -> Option<(Option<u32>, u32)>,
        f: &mut dyn FnMut(Option<u32>, u32) -> bool,
    ) -> bool {
        // More nodes without an entry in a row than there are objects: a corrupt chain goes round in a circle
        // that has none.
        let (mut without, most) = (0, self.dump.objects.len());
        let ended = self.chain_until(start, next, self.labels.get("queue"), &mut |node| {
            if let Some((key, value)) = entry_of(node) {
                without = 0;
                return f(key, value);
            }
            without += 1;
            without <= most
        });
        ended || without > most
    }

    /// Hand the entries of a tree's nodes to `f`, the left side first, until that returns false.
    fn tree_entries(
        &self,
        root: u32,
        sides: [u32; 2],
        entry_of: impl Fn(u32) -> Option<(Option<u32>, u32)>,
        f: &mut dyn FnMut(Option<u32>, u32) -> bool,
    ) {
        let objects = &self.dump.objects;
        let under = |node: u32| sides.into_iter().filter_map(move |side| objects.field(node, side));
        let (mut stack, mut without) = (vec![root], 0);
        for _ in 0..MAX_STEPS {
            let Some(node) = stack.pop() else { return };
            match entry_of(node) {
                Some((key, value)) if !f(key, value) => return,
                Some(_) => without = 0,
                None => without += 1,
            }
            stack.extend(under(node));
            if without <= objects.len() {
                continue;
            }
            // A corrupt tree that goes round in a circle: look whether any entry is still to come.
            without = 0;
            let (mut open, mut seen, mut coming) = (stack.clone(), HashSet::new(), false);
            while let Some(node) = open.pop().filter(|_| !coming) {
                if seen.insert(node) {
                    coming = entry_of(node).is_some();
                    open.extend(under(node));
                }
            }
            if !coming {
                return;
            }
        }
    }

    /// Follow `next` from `node` until `f` returns false, bounded against corrupt cycles; whether it never
    /// did. A `WeakHashMap` entry is also a Reference whose own `next`, after `queue`, is its queue link, not
    /// the chain.
    fn chain_until(
        &self,
        mut node: u32,
        next: u32,
        queue: Option<u32>,
        f: &mut dyn FnMut(u32) -> bool,
    ) -> bool {
        for _ in 0..MAX_STEPS {
            if !f(node) {
                return false;
            }
            let until = queue.filter(|_| self.dump.class_of(node).ref_kind.is_some());
            match self.dump.objects.field_before(node, next, until) {
                Some(target) => node = target,
                None => return true,
            }
        }
        true
    }

    fn tree_nodes(&self, root: u32, left: u32, right: u32, f: &mut dyn FnMut(u32) -> bool) {
        let objects = &self.dump.objects;
        let mut stack = vec![root];
        let mut steps = 0;
        while let Some(node) = stack.pop() {
            steps += 1;
            if steps > MAX_STEPS || !f(node) {
                return;
            }
            stack.extend(objects.field(node, right));
            stack.extend(objects.field(node, left));
        }
    }

    /// Measure every reachable collection and under-filled array.
    pub fn collections(&self) -> Collections {
        let class_count = self.dump.classes.len();
        let parts = self.dump.objects.each_block(Arrays::default, |arrays, at, block| {
            let mut part = Collections::default();
            self.sparse_arrays(at, block, arrays, &mut part.sparse);
            self.collections_in(at, block, arrays, &mut part);
            part
        });
        let mut rows: Vec<Option<CollectionRow>> = (0..class_count).map(|_| None).collect();
        let mut out = Collections::default();
        for part in parts {
            for part_row in part.rows {
                let row = rows[part_row.class as usize]
                    .get_or_insert(CollectionRow { class: part_row.class, ..CollectionRow::default() });
                row.instances += part_row.instances;
                row.entries += part_row.entries;
                row.capacity += part_row.capacity;
                row.wasted += part_row.wasted;
                row.empty += part_row.empty;
                row.collisions += part_row.collisions;
            }
            out.sparse.extend(part.sparse);
            out.colliding.extend(part.colliding);
            out.empty.count += part.empty.count;
            out.empty.bytes += part.empty.bytes;
        }
        out.rows = rows.into_iter().flatten().filter(|row| !self.excluded(row.class)).collect();
        out.rows.sort_by(|a, b| {
            b.wasted.cmp(&a.wasted).then(b.instances.cmp(&a.instances)).then(a.class.cmp(&b.class))
        });
        self.trim(&mut out.sparse, |sparse| (sparse.wasted, sparse.object));
        self.trim(&mut out.colliding, |&(object, stats)| (stats.entries - stats.used_buckets, object));
        out
    }

    /// One block's share of `collections`.
    fn collections_in(&self, at: usize, block: &Block, arrays: &Arrays, part: &mut Collections) {
        let dump = self.dump;
        let ref_size = u64::from(dump.sizing.ref_size);
        let mut rows: FastMap<u32, CollectionRow> = FastMap::default();
        let mut found = Vec::new();
        let is_collection =
            |shape: &blocks::Shape| !shape.is_array() && self.shapes[shape.class as usize].is_some();
        block.places_of(dump.objects.shapes(), is_collection, |place| found.push(place));
        for object in
            found.iter().filter(|&&place| self.dominators.is_live(at, place)).map(|place| block.first + place)
        {
            let class = self.class(object);
            let Some(stats) = self.measure_with(object, arrays, 0) else { continue };
            if self.wrapped(object) {
                continue;
            }
            let row =
                rows.entry(class).or_insert_with(|| CollectionRow { class, ..CollectionRow::default() });
            let used =
                if stats.used_buckets > 0 { stats.used_buckets } else { stats.entries.min(stats.capacity) };
            let wasted = (stats.capacity - used) * ref_size;
            row.instances += 1;
            row.entries += stats.entries;
            row.capacity += stats.capacity;
            row.wasted += wasted;
            if stats.used_buckets > 0 {
                row.collisions += stats.entries.saturating_sub(stats.used_buckets);
            }
            if stats.entries == 0 {
                row.empty += 1;
                part.empty.count += 1;
                let private = stats.backing != NONE && self.dominator(stats.backing) == object;
                part.empty.bytes +=
                    self.shallow(object) + if private { self.shallow(stats.backing) } else { 0 };
            }
            if stats.capacity >= SPARSE_MIN_CAPACITY && used * 2 < stats.capacity {
                part.sparse.push(Sparse { object, stats, wasted });
            }
            if stats.used_buckets > 0
                && stats.entries >= COLLIDING_MIN_ENTRIES
                && stats.used_buckets * 2 < stats.entries
            {
                part.colliding.push((object, stats));
            }
        }
        part.rows = rows.into_values().collect();
        self.trim(&mut part.sparse, |sparse| (sparse.wasted, sparse.object));
        self.trim(&mut part.colliding, |&(object, stats)| (stats.entries - stats.used_buckets, object));
    }

    /// Note the sizes of a block's object arrays, and list the big plain ones, owned by no collection, that
    /// are under half filled.
    fn sparse_arrays(&self, at: usize, block: &Block, arrays: &mut Arrays, sparse: &mut Vec<Sparse>) {
        let shapes = self.dump.objects.shapes();
        arrays.first = block.first;
        arrays.sizes.clear();
        arrays.sizes.resize(block.len(), NO_ARRAY);
        block.each_array(shapes, |place, len, set| {
            let set = if block.gone() == 0 { set } else { block.degree(shapes, place) as u32 };
            arrays.sizes[place as usize] = (len, set);
            if len < SPARSE_ARRAY_MIN_LEN || u64::from(set) * 2 >= u64::from(len) {
                return;
            }
            let dominator = self.dominators.above_in(at, block.first, block.first + place);
            let backs_collection = dominator < self.graph.root && self.shape_of(dominator).is_some();
            if dominator == NONE || backs_collection {
                return;
            }
            let (capacity, entries) = (u64::from(len), u64::from(set));
            let wasted = (capacity - entries) * u64::from(self.dump.sizing.ref_size);
            let stats = CollectionStats { entries, capacity, used_buckets: 0, backing: NONE };
            sparse.push(Sparse { object: block.first + place, stats, wasted });
        });
    }

    /// Keep the `MAX_LISTED` largest by the count in `key`, then by the id of the object with it.
    fn trim<T>(&self, items: &mut Vec<T>, key: impl Fn(&T) -> (u64, u32)) {
        items.sort_by(|a, b| {
            let ((count_a, a), (count_b, b)) = (key(a), key(b));
            count_b.cmp(&count_a).then_with(|| self.dump.objects.order(a, b))
        });
        items.truncate(MAX_LISTED);
    }
}
