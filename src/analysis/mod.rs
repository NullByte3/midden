//! Analyses over the graph and dominator tree, in object indices; `report/` renders them.
//! This file holds the shared parts: retained sizes, the histogram, referrers, root paths.

pub mod baseline;
pub mod collections;
pub mod duplicates;
pub mod garbage;
pub mod loaders;
pub mod native;
pub mod references;
pub mod survey;
pub mod suspects;
pub mod system;
pub mod threads;

use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use self::duplicates::Duplicates;
use super::blocks::Shape;
use super::classes::package_of;
use super::dom::{self, Census, DominatorTree, Grouping, Spare};
use super::dump::{ArrayHashes, Dump, FastMap, Kind, NONE};
use super::graph::{ARRAY_ELEMENT, Graph, LOADER};
use super::hprof::RootKind;
use super::objects::{self, ByClass};
use super::parallel;
use super::paths::{self, RootWalk};
use super::pattern::{Pattern, short};
use super::store::Bits;
use super::sweep::{self, Sought};

/// Referrer label flag: the source is a class object, the field a static.
pub const STATIC: u32 = 1 << 30;

/// Field names the analyses look up, resolved to label ids once.
pub struct Labels(HashMap<&'static str, u32>);

const LABEL_NAMES: [&str; 21] = [
    "referent",
    "key",
    "value",
    "val",
    "next",
    "first",
    "item",
    "table",
    "threadLocals",
    "inheritableThreadLocals",
    "att",
    "cleaner",
    "fd",
    "plugin",
    "description",
    "map",
    "props",
    "queue",
    "name",
    "elementData",
    "head",
];

impl Labels {
    fn new(dump: &Dump) -> Labels {
        Labels(LABEL_NAMES.iter().filter_map(|&name| dump.name_id(name).map(|id| (name, id))).collect())
    }

    pub fn get(&self, name: &str) -> Option<u32> {
        self.0.get(name).copied()
    }
}

/// One analysed dump: the graph, liveness, dominators and derived tables.
pub struct Heap<'a> {
    pub dump: &'a Dump,
    pub graph: &'a Graph,
    dominators: DominatorTree,
    /// The walk from the roots that finds root paths, as far as it had to go, and the paths found.
    walk: Mutex<(RootWalk, KnownPaths)>,
    /// The objects of each class, dead ones too: how many, and their shallow bytes.
    by_class: Vec<(u64, u64)>,
    /// What the live objects of each class add up to, and the biggest of each with the bytes it retains.
    pub census: Census,
    pub biggest: Vec<(u64, u32)>,
    /// The loader and the package of each class, as a number, and the ones behind the numbers.
    pub loader_of: Vec<u32>,
    pub loaders: Vec<u32>,
    package_of: Vec<u32>,
    packages: Vec<&'a str>,
    /// Shallow bytes of every object in the dump.
    pub total: u64,
    /// Bytes reachable through strong references only: the live heap.
    pub live: u64,
    /// Reachable only through soft/weak/phantom referents.
    pub weak_only: Objects,
    pub unreachable: Objects,
    /// One per `dump.threads`, from the Thread objects' `name` fields.
    pub thread_names: Vec<String>,
    /// The class each class object stands for.
    pub class_objects: FastMap<u32, u32>,
    pub labels: Labels,
    pub shapes: Vec<Option<collections::Shape>>,
    /// By shape id: whether a hash table's node with it is the only one of its bucket, for tables whose nodes
    /// are chained by this label.
    alone: OnceLock<(u32, Vec<bool>)>,
    /// Classes `--exclude` hides from suspects and tables.
    excluded: Vec<bool>,
    /// The objects reachable only through weak referents, ascending.
    weakly_reachable: Vec<u32>,
}

/// Blocks whose objects a worker counts by class at a time.
const TALLIED: usize = 16;

/// Root paths by the object they lead to and how many were asked for.
type KnownPaths = FastMap<(u32, usize), Vec<Vec<u32>>>;

/// Which of the census's groupings is which.
pub const LOADERS: usize = 0;
const PACKAGES: usize = 1;

/// A number of objects and their bytes.
#[derive(Clone, Copy, Default)]
pub struct Objects {
    pub count: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassRow {
    pub class: u32,
    pub instances: u64,
    pub shallow: u64,
    pub retained: u64,
}

/// Edges into something, grouped by source class and field.
pub struct Referrer {
    pub class: u32,
    /// Field label, or `ARRAY_ELEMENT` for array elements.
    pub label: u32,
    pub count: u64,
}

impl Referrer {
    /// Most references first.
    fn sort(referrers: &mut [Referrer]) {
        referrers
            .sort_by(|a, b| b.count.cmp(&a.count).then(a.class.cmp(&b.class)).then(a.label.cmp(&b.label)));
    }
}

impl<'a> Heap<'a> {
    /// The heap of a dump: its dominator tree, what is alive, and the tables the analyses share. Groups the
    /// arrays with these hashes by content on the way, as soon as it is known which are alive: the room the
    /// hashes take is wanted after that. The `keep` biggest groups are kept.
    pub fn new(
        dump: &'a Dump,
        graph: &'a Graph,
        excludes: &[Pattern],
        hashes: Option<ArrayHashes>,
        keep: usize,
    ) -> (Heap<'a>, Option<Duplicates>) {
        let (objects, sums) = (&dump.objects, Mutex::new(ByClass::default()));
        let tally = |step: usize| {
            let mut some = ByClass::default();
            for block in objects.blocks().iter().skip(step * TALLIED).take(TALLIED) {
                objects::add_up(&mut some, block.tally(objects.shapes(), |_| true));
            }
            objects::add_up(&mut sums.lock().expect("no panic with the sums"), some);
        };
        let spare = Spare { steps: objects.blocks().len().div_ceil(TALLIED), run: &tally };
        let is_hidden = |name: &str| excludes.iter().any(|pattern| pattern.matches(name));
        // What is known of the classes without the dominators.
        let tables = || {
            let class_objects = (0..).zip(&dump.class_objects).filter(|&(_, &object)| object != NONE);
            let class_objects: FastMap<u32, u32> =
                class_objects.map(|(class, &object)| (object, class)).collect();
            let hidden: Vec<bool> = dump.classes.names().map(is_hidden).collect();
            (
                loaders::groups(dump),
                dense_ids(dump.classes.names().map(package_of)),
                class_objects,
                Labels::new(dump),
                collections::shapes(dump),
                hidden,
            )
        };
        let (mut tree, tables) = std::thread::scope(|scope| {
            let tables = parallel::aside(scope, tables);
            (dom::dominators(graph, dump, &spare), tables.take())
        });
        let ((loader_of, loaders), (package_of, packages), class_objects, labels, shapes, hidden) = tables;
        let mut by_class = vec![(0, 0); dump.classes.len()];
        for (class, sum) in sums.into_inner().expect("no panic with the sums") {
            by_class[class as usize] = sum;
        }
        let total = by_class.iter().map(|&(_, bytes)| bytes).sum::<u64>();
        let arrays = hashes.map(|hashes| duplicates::arrays(dump, &tree, &hashes, keep));
        let groupings = [
            Grouping { of: &loader_of, groups: loaders.len() },
            Grouping { of: &package_of, groups: packages.len() },
        ];
        let (census, weak) = std::thread::scope(|scope| {
            let (tree, objects) = (&tree, &dump.objects);
            let hooked = parallel::aside(scope, || tree.hook(objects));
            let weak = parallel::aside(scope, || {
                let mut weak = weak_set(dump, graph, tree, |_| true);
                weak.objects.sort_unstable();
                weak.objects.shrink_to_fit();
                weak
            });
            let census = tree.census(objects, dump.classes.len(), &groupings);
            hooked.take();
            (census, weak.take())
        });
        tree.drop_sets();
        let biggest = tree.weigh(&dump.objects, dump.classes.len());
        let unreachable = Objects {
            count: dump.objects.len() as u64 - tree.reached - weak.objects.len() as u64,
            bytes: total - tree.reached_bytes - weak.bytes,
        };
        let heap = Heap {
            dump,
            graph,
            live: tree.reached_bytes,
            dominators: tree,
            walk: Mutex::default(),
            by_class,
            census,
            biggest,
            loader_of,
            loaders,
            package_of,
            packages,
            total,
            weak_only: Objects { count: weak.objects.len() as u64, bytes: weak.bytes },
            unreachable,
            thread_names: Vec::new(),
            class_objects,
            labels,
            shapes,
            alone: OnceLock::new(),
            excluded: hidden,
            weakly_reachable: weak.objects,
        };
        (heap, arrays)
    }

    pub fn excluded(&self, class: u32) -> bool {
        self.excluded[class as usize]
    }

    /// A thread's name in quotes, or its serial when unknown.
    pub fn thread_name(&self, serial: u32) -> String {
        let name = self
            .dump
            .threads
            .iter()
            .position(|thread| thread.serial == serial)
            .and_then(|i| self.thread_names.get(i));
        match name {
            Some(name) if !name.is_empty() => format!("\"{name}\""),
            _ => format!("thread #{serial}"),
        }
    }

    pub fn retained(&self, object: u32) -> u64 {
        self.dominators.retained(&self.dump.objects, object)
    }

    /// The object's immediate dominator: `graph.root` for a top-level one, `NONE` if unreachable.
    pub fn dominator(&self, object: u32) -> u32 {
        self.dominators.above(&self.dump.objects, object)
    }

    /// The dominators above `object`, nearest first, stopping before the root.
    pub fn dominators_of(&self, object: u32) -> Vec<u32> {
        self.dominators.dominators_of(&self.dump.objects, object)
    }

    /// Children in the dominator tree, biggest retained first.
    pub fn children(&self, object: u32) -> Vec<u32> {
        self.children_matching(object, |_| true).0
    }

    /// The children that `shows` accepts by the bytes they retain, biggest first, and how many others there
    /// are with how many bytes: there can be millions.
    pub fn children_matching(
        &self,
        object: u32,
        shows: impl Fn(u64) -> bool + Sync,
    ) -> (Vec<u32>, (u64, u64)) {
        let start = || (Vec::new(), (0, 0));
        let parts = self.dominators.fold_children(
            &self.dump.objects,
            object,
            start,
            |(shown, hidden), child, bytes| {
                if shows(bytes) {
                    shown.push((child, bytes));
                } else {
                    *hidden = (hidden.0 + 1, hidden.1 + bytes);
                }
            },
        );
        let hidden = parts.iter().fold((0, 0), |sum, (_, hidden)| (sum.0 + hidden.0, sum.1 + hidden.1));
        let mut children: Vec<(u32, u64)> = parts.into_iter().flat_map(|(shown, _)| shown).collect();
        children.sort_unstable_by(|&a, &b| self.bigger_of(a, b));
        (children.into_iter().map(|(child, _)| child).collect(), hidden)
    }

    /// The child `children` lists first, and the bytes it retains.
    pub fn biggest_child(&self, object: u32) -> Option<(u32, u64)> {
        let first = |a: Option<(u32, u64)>, b: (u32, u64)| match a {
            Some(a) if self.bigger_of(a, b).is_le() => Some(a),
            _ => Some(b),
        };
        let add = |biggest: &mut Option<(u32, u64)>, child, bytes| *biggest = first(*biggest, (child, bytes));
        let parts = self.dominators.fold_children(&self.dump.objects, object, || None, add);
        parts.into_iter().flatten().fold(None, first)
    }

    /// Objects with the bytes they retain: most first, then by id.
    fn bigger_of(&self, a: (u32, u64), b: (u32, u64)) -> Ordering {
        b.1.cmp(&a.1).then_with(|| self.dump.objects.order(a.0, b.0))
    }

    /// Most retained first, then by id.
    pub fn bigger(&self, a: u32, b: u32) -> Ordering {
        self.bigger_of((a, self.retained(a)), (b, self.retained(b)))
    }

    pub fn sort_biggest(&self, objects: &mut [u32]) {
        let sized = |lo: usize, hi: usize| {
            objects[lo..hi].iter().map(|&object| (object, self.retained(object))).collect::<Vec<_>>()
        };
        let mut sorted = parallel::some(objects.len(), sized).concat();
        parallel::sort_by(&mut sorted, |&a, &b| self.bigger_of(a, b));
        objects.iter_mut().zip(sorted).for_each(|(slot, (object, _))| *slot = object);
    }

    pub fn shallow(&self, object: u32) -> u64 {
        u64::from(self.dump.objects.shallow(object as usize))
    }

    pub fn reachable(&self, object: u32) -> bool {
        self.dominators.reached(&self.dump.objects, object)
    }

    /// Alive only through soft, weak or phantom references.
    pub fn weakly_reachable(&self, object: u32) -> bool {
        self.weakly_reachable.binary_search(&object).is_ok()
    }

    pub fn class(&self, object: u32) -> u32 {
        self.dump.objects.class(object as usize)
    }

    pub fn is_string(&self, object: u32) -> bool {
        self.class(object) == self.dump.string_class
    }

    /// Share of the live heap, in percent.
    pub fn percent_of_live(&self, bytes: u64) -> f64 {
        if self.live == 0 { 0.0 } else { bytes as f64 * 100.0 / self.live as f64 }
    }

    /// Objects reachable only through the weak referents of the references `take` accepts.
    pub fn weak_only_from(&self, take: impl Fn(u32) -> bool + Sync) -> WeakSet {
        weak_set(self.dump, self.graph, &self.dominators, take)
    }

    /// The first `count` of the objects dominated by the roots alone, biggest first.
    pub fn top_level(&self, count: usize) -> &[u32] {
        self.dominators.top_level(&self.dump.objects, count)
    }

    /// How many objects are dominated by the roots alone.
    pub fn top_level_count(&self) -> usize {
        self.dominators.top_level_count()
    }

    pub fn field(&self, object: u32, name: &str) -> Option<u32> {
        self.dump.objects.field(object, self.labels.get(name)?)
    }

    /// The referent of a Reference object, weak or strong.
    pub fn referent_of(&self, object: u32) -> Option<u32> {
        let referent = self.labels.get("referent").unwrap_or(NONE);
        self.dump.objects.field(object, referent).or_else(|| self.graph.weak_referents(object).next())
    }

    /// Per class: instances, shallow bytes and retained bytes, counted the way MAT does.
    pub fn histogram(&self) -> Vec<ClassRow> {
        let mut rows: Vec<ClassRow> = (0..)
            .zip(self.by_class.iter().zip(&self.census.retained))
            .filter(|&(_, (&(instances, _), _))| instances > 0)
            .map(|(class, (&(instances, shallow), &retained))| ClassRow {
                class,
                instances,
                shallow,
                retained,
            })
            .collect();
        rows.sort_by(|a, b| {
            b.retained.cmp(&a.retained).then(b.shallow.cmp(&a.shallow)).then(a.class.cmp(&b.class))
        });
        rows
    }

    /// The histogram rolled up by package, retained counted once per package.
    pub fn packages(&self, histogram: &[ClassRow]) -> Vec<(String, ClassRow)> {
        let mut rows: Vec<(String, ClassRow)> = self
            .packages
            .iter()
            .zip(&self.census.grouped[PACKAGES])
            .map(|(name, &retained)| {
                (name.to_string(), ClassRow { class: NONE, instances: 0, shallow: 0, retained })
            })
            .collect();
        for class_row in histogram {
            let row = &mut rows[self.package_of[class_row.class as usize] as usize].1;
            row.instances += class_row.instances;
            row.shallow += class_row.shallow;
        }
        rows.retain(|row| row.1.instances > 0);
        rows.sort_by(|a, b| b.1.retained.cmp(&a.1.retained).then(a.0.cmp(&b.0)));
        rows
    }

    /// The objects `object` dominates (itself included), by class, biggest first.
    pub fn retained_set(&self, object: u32) -> (Vec<ClassRow>, u64) {
        let objects = &self.dump.objects;
        let by_class = match self.dominators.under(objects, object) {
            Some(under) => self.dominators.tally_under(objects, &under),
            None => ByClass::from_iter([(self.class(object), (1, self.shallow(object)))]),
        };
        let count = by_class.values().map(|&(count, _)| count).sum();
        (rows_of(by_class), count)
    }

    /// Who references each of these objects: the references from live ones by class and field.
    pub fn referrers(&self, wanted: &[u32]) -> Vec<Vec<Referrer>> {
        let mut slots: FastMap<u32, usize> = FastMap::default();
        for (slot, &object) in wanted.iter().enumerate() {
            slots.entry(object).or_insert(slot);
        }
        self.referrers_by(wanted, wanted.len(), |object| slots[&object])
    }

    /// Who references any of these objects.
    pub fn referrers_of_any(&self, wanted: &[u32]) -> Vec<Referrer> {
        self.referrers_by(wanted, 1, |_| 0).remove(0)
    }

    /// The references to `wanted`, counted in a list for each slot.
    fn referrers_by(
        &self,
        wanted: &[u32],
        slots: usize,
        slot: impl Fn(u32) -> usize + Sync,
    ) -> Vec<Vec<Referrer>> {
        let objects = &self.dump.objects;
        let sought = Sought::new(wanted.iter().copied());
        let count = |counts: &mut FastMap<(usize, u32, u32), u64>, source: u32, target, label| {
            let block = &objects.blocks()[objects.block_of(source)];
            let (class, flag) = self.source(source, block.shape(objects.shapes(), source - block.first));
            let label = if label & ARRAY_ELEMENT != 0 { ARRAY_ELEMENT } else { label | flag };
            *counts.entry((slot(target), class, label)).or_default() += 1;
        };
        let blocks = sweep::blocks_with(objects, &sought);
        let heap = (objects, &self.dominators);
        let mut merged: FastMap<(usize, u32, u32), u64> = FastMap::default();
        for part in sweep::each_reference(heap, &blocks, &sought, FastMap::default, count) {
            for (key, count) in part {
                *merged.entry(key).or_default() += count;
            }
        }
        let mut out: Vec<Vec<Referrer>> = (0..slots).map(|_| Vec::new()).collect();
        for ((slot, class, label), count) in merged {
            out[slot].push(Referrer { class, label, count });
        }
        for referrers in &mut out {
            Referrer::sort(referrers);
        }
        out
    }

    /// The class a referrer with this shape counts as, and the flag its labels get: a class object counts as
    /// the class it stands for.
    fn source(&self, object: u32, shape: &Shape) -> (u32, u32) {
        // Only a class object can be in the map; the rest skip the lookup.
        let class = if shape.kind == Kind::Class { self.class_objects.get(&object) } else { None };
        class.map_or((shape.class, 0), |&class| (class, STATIC))
    }

    pub fn referrers_of(&self, object: u32) -> Vec<Referrer> {
        self.referrers_of_any(&[object])
    }

    /// The live objects that reference `object`, biggest retained first: `(source, label)`.
    pub fn referrer_objects(&self, object: u32, limit: usize) -> Vec<(u32, u32)> {
        let (objects, sought) = (&self.dump.objects, Sought::new([object]));
        let blocks = sweep::blocks_with(objects, &sought);
        let heap = (objects, &self.dominators);
        let push = |sources: &mut Vec<(u32, u32)>, source, _, label| {
            // The first edge of a source names it; later ones to the same object add nothing.
            if sources.last().is_none_or(|&(last, _)| last != source) {
                sources.push((source, label));
            }
        };
        let mut all = sweep::each_reference(heap, &blocks, &sought, Vec::new, push).concat();
        all.sort_by(|a, b| self.bigger(a.0, b.0));
        all.truncate(limit);
        all
    }

    /// Root-to-object path with the label of the edge into each hop.
    pub fn root_path(&self, object: u32) -> Vec<(u32, Option<u32>)> {
        self.root_paths(object, 1).pop().unwrap_or_default()
    }

    /// Up to `limit` root paths arriving through different referrers.
    pub fn root_paths(&self, object: u32, limit: usize) -> Vec<Vec<(u32, Option<u32>)>> {
        let heap = paths::Heap { objects: &self.dump.objects, graph: self.graph, tree: &self.dominators };
        let (walk, known) = &mut *self.walk.lock().expect("no panic while walking");
        // The report asks for a path when it plans what to read, and again when it prints it.
        let paths = known.entry((object, limit)).or_insert_with(|| paths::paths(heap, walk, object, limit));
        paths.iter().map(|path| self.labelled(path)).collect()
    }

    fn labelled(&self, path: &[u32]) -> Vec<(u32, Option<u32>)> {
        path.iter()
            .enumerate()
            .map(|(i, &object)| {
                (object, if i == 0 { None } else { self.dump.objects.label_of(path[i - 1], object) })
            })
            .collect()
    }

    /// An edge as text without indices: `static Owner.FIELD`, `.field`, `[]`.
    pub fn edge_text(&self, from: Option<u32>, label: u32) -> String {
        let dump = self.dump;
        match label {
            LOADER => "<classloader>".to_string(),
            label if label & ARRAY_ELEMENT != 0 => "[]".to_string(),
            label => {
                let name = dump.names.get(label);
                match from.and_then(|source| self.class_objects.get(&source)) {
                    Some(&class) => format!("static {}.{name}", short(dump.classes.name(class))),
                    None => format!(".{name}"),
                }
            }
        }
    }

    /// The object's shape without its address: class name, `class X`, `T[]`.
    pub fn kind_text(&self, object: u32) -> String {
        let dump = self.dump;
        let record = dump.objects.get(object as usize);
        match self.class_objects.get(&object) {
            Some(&class) if record.kind == Kind::Class => {
                format!("class {}", dump.classes.name(class))
            }
            _ => dump.classes.name(record.class).to_string(),
        }
    }

    /// Names a top-level structure across dumps: its root path without addresses or
    /// indices, plus the thread name for a thread.
    pub fn path_key(&self, object: u32) -> String {
        let path = self.root_path(object);
        let mut key = String::new();
        for (i, &(hop, label)) in path.iter().enumerate() {
            if let Some(label) = label {
                key.push_str(&self.edge_text(Some(path[i - 1].0), label));
                key.push(' ');
            }
            key.push_str(&self.kind_text(hop));
            let thread = self.dump.threads.iter().position(|thread| thread.object == hop);
            if let Some(name) =
                thread.and_then(|index| self.thread_names.get(index)).filter(|name| !name.is_empty())
            {
                key.extend([" \"", name.as_str(), "\""]);
            }
            key.push(' ');
        }
        key.trim_end().to_string()
    }

    /// Why `object` is a GC root, in words; empty when it is not one.
    pub fn root_note(&self, object: u32) -> String {
        let dump = self.dump;
        let mut roots: Vec<_> =
            dump.roots.iter().filter(|(rooted, _)| *rooted == object).map(|(_, root)| *root).collect();
        // A class object is a root because it is loaded; a frame holding it says less.
        let is_class = dump.objects.kind(object as usize) == Kind::Class;
        roots.sort_by_key(|root| (is_class && root.kind != RootKind::StickyClass, root.kind));
        let Some(root) = roots.first() else { return String::new() };
        let thread = |serial: u32| self.thread_name(serial);
        let note = match root.kind {
            RootKind::JavaFrame | RootKind::JniLocal | RootKind::JniMonitor => {
                let what = if root.kind == RootKind::JavaFrame { "local" } else { root.kind.label() };
                let frame = dump.frame_of(root.thread_serial, root.frame).map(|frame| format!(" at {frame}"));
                format!("{what} in {}{}", thread(root.thread_serial), frame.unwrap_or_default())
            }
            RootKind::ThreadObject => format!("thread {}", thread(root.thread_serial)),
            RootKind::NativeStack | RootKind::ThreadBlock => {
                format!("{} of {}", root.kind.label(), thread(root.thread_serial))
            }
            RootKind::StickyClass => "system class".to_string(),
            kind => format!("{} root", kind.label()),
        };
        match roots.iter().filter(|other| other.kind != root.kind).count() {
            0 => note,
            others => format!("{note} (+{others} more root kinds)"),
        }
    }

    /// Classes with instances whose name matches, excluded ones left out.
    pub fn classes_matching(&self, pattern: &Pattern) -> Vec<u32> {
        (0..self.dump.classes.len() as u32)
            .filter(|&class| self.by_class[class as usize].0 > 0)
            .filter(|&class| pattern.matches(self.dump.classes.name(class)))
            .collect()
    }

    /// Reachable instances of a class, in index order.
    pub fn members(&self, class: u32) -> Vec<u32> {
        self.members_of(&[class]).pop().unwrap_or_default()
    }

    /// Reachable instances of each class, in index order, from one scan.
    pub fn members_of(&self, classes: &[u32]) -> Vec<Vec<u32>> {
        let mut slot = vec![NONE; self.dump.classes.len()];
        for (i, &class) in classes.iter().enumerate() {
            slot[class as usize] = i as u32;
        }
        let wanted = |shape: &Shape| slot[shape.class as usize] != NONE;
        let start = || vec![Vec::new(); classes.len()];
        let parts = self.dump.objects.each_of(wanted, start, |members, _, object| {
            if self.reachable(object) {
                members[slot[self.class(object) as usize] as usize].push(object);
            }
        });
        (0..classes.len()).map(|i| parts.iter().flat_map(|part| part[i].iter().copied()).collect()).collect()
    }

    /// Every instance of a class, biggest retained first.
    pub fn instances_of(&self, class: u32) -> Vec<u32> {
        let wanted = |shape: &Shape| shape.class == class;
        let mut instances =
            self.dump.objects.each_of(wanted, Vec::new, |found, _, object| found.push(object)).concat();
        self.sort_biggest(&mut instances);
        instances
    }
}

/// Dense ids for `keys` in first-seen order: the id of each key, and the distinct keys.
pub fn dense_ids<K: Hash + Eq + Copy>(keys: impl Iterator<Item = K>) -> (Vec<u32>, Vec<K>) {
    let mut ids: FastMap<K, u32> = FastMap::default();
    let mut distinct = Vec::new();
    let index = keys
        .map(|key| {
            *ids.entry(key).or_insert_with(|| {
                distinct.push(key);
                distinct.len() as u32 - 1
            })
        })
        .collect();
    (index, distinct)
}

/// `(class, (instances, bytes))` pairs as rows, biggest first.
pub fn rows_of(by_class: impl IntoIterator<Item = (u32, (u64, u64))>) -> Vec<ClassRow> {
    let mut rows: Vec<ClassRow> = by_class
        .into_iter()
        .map(|(class, (instances, shallow))| ClassRow { class, instances, shallow, retained: shallow })
        .collect();
    rows.sort_by(|a, b| b.shallow.cmp(&a.shallow).then(a.class.cmp(&b.class)));
    rows
}

/// Objects reachable only once weak referents count.
pub struct WeakSet {
    /// In no particular order.
    pub objects: Vec<u32>,
    pub bytes: u64,
}

/// The weakly-held set reached through the weak edges `take` accepts: a search seeded by the weak edges that
/// leave the strongly reachable set.
fn weak_set(dump: &Dump, graph: &Graph, tree: &DominatorTree, take: impl Fn(u32) -> bool + Sync) -> WeakSet {
    let objects = &dump.objects;
    let mut seen = Bits::new(objects.len());
    let (mut all, mut bytes) = (Vec::new(), 0);
    {
        let seen = seen.atomics();
        let is_new = |object: u32| {
            let (word, bit) = (&seen[object as usize / 64], 1 << (object % 64));
            !tree.reached(objects, object) && word.fetch_or(bit, Relaxed) & bit == 0
        };
        let edges = graph.weak_edges();
        let first = parallel::some(edges.len(), |lo, hi| {
            let mut found = Vec::new();
            for &(referrer, referent) in &edges[lo..hi] {
                if tree.reached(objects, referrer) && take(referrer) && is_new(referent) {
                    found.push(referent);
                }
            }
            found
        });
        let mut level = first.concat();
        while !level.is_empty() {
            let parts = parallel::some(level.len(), |lo, hi| {
                let (mut found, mut bytes) = (Vec::new(), 0);
                for &object in &level[lo..hi] {
                    bytes += u64::from(objects.shallow(object as usize));
                    let strong = objects.edges(object).map(|(target, _)| target);
                    found.extend(strong.chain(graph.weak_referents(object)).filter(|&target| is_new(target)));
                }
                (found, bytes)
            });
            all.extend(level);
            bytes += parts.iter().map(|&(_, bytes)| bytes).sum::<u64>();
            level = parts.into_iter().flat_map(|(found, _)| found).collect();
        }
    }
    WeakSet { objects: all, bytes }
}
