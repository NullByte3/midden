//! Class loaders: what their classes hold, which look stale after a reload, and how to name one.

use std::cmp::Ordering;

use super::{ClassRow, Heap, LOADERS, dense_ids};
use crate::dump::{Dump, FastMap, NONE};

/// One class loader and what its classes amount to.
#[derive(Default)]
pub struct LoaderRow {
    /// The loader object, or `NONE` for the bootstrap loader.
    pub object: u32,
    pub classes: u64,
    pub instances: u64,
    /// Reachable instances of its classes.
    pub live: u64,
    pub shallow: u64,
    /// Retained by the loader object itself.
    pub retained: u64,
    /// Retained by the instances of its classes.
    pub owns: u64,
    /// Class names it shares with other loaders.
    pub duplicates: u64,
}

/// A loader that looks left over from a reload.
pub struct Stale {
    pub object: u32,
    pub classes: u64,
    pub live: u64,
    /// Shared class names where another loader has the live instances.
    pub lost: u64,
    pub owns: u64,
}

/// Loader index per class, and the loader objects in that order, `NONE` for the bootstrap loader and any that
/// the dump does not contain.
pub fn groups(dump: &Dump) -> (Vec<u32>, Vec<u32>) {
    // Many classes share a loader: each is looked up once.
    let (by_id, ids) = dense_ids(dump.classes.iter().map(|class| class.loader));
    let objects: Vec<u32> =
        ids.iter().map(|&id| if id == 0 { NONE } else { dump.lookup(id).unwrap_or(NONE) }).collect();
    dense_ids(by_id.iter().map(|&id| objects[id as usize]))
}

impl Heap<'_> {
    /// Loaders by id, the bootstrap one last.
    fn loader_order(&self, a: u32, b: u32) -> Ordering {
        match (a == NONE, b == NONE) {
            (false, false) => self.dump.objects.order(a, b),
            (a, b) => a.cmp(&b),
        }
    }

    /// Every loader with classes, by what its classes retain.
    pub fn loaders(&self, histogram: &[ClassRow]) -> Vec<LoaderRow> {
        let (dump, census, loader_index) = (self.dump, &self.census, &self.loader_of);
        let by_class: FastMap<u32, &ClassRow> = histogram.iter().map(|row| (row.class, row)).collect();
        let mut rows: Vec<LoaderRow> = self
            .loaders
            .iter()
            .zip(&census.grouped[LOADERS])
            .map(|(&loader, &owns)| LoaderRow {
                object: loader,
                retained: if loader == NONE { 0 } else { self.retained(loader) },
                owns,
                ..LoaderRow::default()
            })
            .collect();
        let mut by_name: FastMap<&str, Vec<u32>> = FastMap::default();
        for (class_idx, class) in dump.classes.iter().enumerate() {
            let row = &mut rows[loader_index[class_idx] as usize];
            row.live += census.live[class_idx];
            if !class.dumped {
                continue;
            }
            row.classes += 1;
            if let Some(class_row) = by_class.get(&(class_idx as u32)) {
                row.instances += class_row.instances;
                row.shallow += class_row.shallow;
            }
            by_name.entry(dump.classes.name(class_idx as u32)).or_default().push(loader_index[class_idx]);
        }
        for indices in by_name.values().filter(|indices| indices.len() > 1) {
            for &index in indices {
                rows[index as usize].duplicates += 1;
            }
        }
        rows.retain(|row| row.classes > 0);
        rows.sort_by(|a, b| {
            let ties = b.owns.cmp(&a.owns).then(b.classes.cmp(&a.classes));
            ties.then_with(|| self.loader_order(a.object, b.object))
        });
        rows
    }

    /// Loaders that share class names with another loader and lost the live
    /// instances to it, or whose classes (two or more) have no live instances.
    pub fn stale_loaders(&self, rows: &[LoaderRow]) -> Vec<Stale> {
        let (dump, live_of) = (self.dump, &self.census.live);
        let (loader_index, loaders) = (&self.loader_of, &self.loaders);
        // Per class name: the loader whose class has the most live instances.
        let mut by_name: FastMap<&str, Vec<u32>> = FastMap::default();
        for (class, _) in (0..).zip(dump.classes.iter()).filter(|(_, class)| class.dumped) {
            by_name.entry(dump.classes.name(class)).or_default().push(class);
        }
        let mut lost = vec![0u64; loaders.len()];
        for classes in by_name.values().filter(|classes| classes.len() > 1) {
            let winner = classes
                .iter()
                .max_by_key(|&&class| (live_of[class as usize], dump.classes[class as usize].id))
                .copied()
                .expect("non-empty");
            for &class in classes {
                if class != winner {
                    lost[loader_index[class as usize] as usize] += 1;
                }
            }
        }
        let mut out: Vec<Stale> = rows
            .iter()
            .filter(|row| row.object != NONE && self.reachable(row.object))
            .filter_map(|row| {
                let lost = lost[loaders.iter().position(|&loader| loader == row.object)?];
                // One dead class alone is usually a JDK trampoline loader, not a leak.
                let stale = (lost > 0 && lost * 2 >= row.duplicates) || (row.live == 0 && row.classes >= 2);
                stale.then_some(Stale {
                    object: row.object,
                    classes: row.classes,
                    live: row.live,
                    lost,
                    owns: row.owns,
                })
            })
            .collect();
        out.sort_by(|a, b| {
            let ties = b.owns.cmp(&a.owns).then(b.classes.cmp(&a.classes));
            ties.then_with(|| self.loader_order(a.object, b.object))
        });
        out
    }

    /// A String naming the loader: its `name`, or its plugin's description name.
    pub fn loader_name(&self, loader: u32) -> Option<u32> {
        if loader == NONE {
            return None;
        }
        let string_field =
            |object: u32, name: &str| self.field(object, name).filter(|&name| self.is_string(name));
        string_field(loader, "name")
            .or_else(|| string_field(self.field(self.field(loader, "plugin")?, "description")?, "name"))
    }
}
