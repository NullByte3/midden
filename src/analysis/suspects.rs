//! Leak suspects: an object retaining a large share of the heap, followed down the dominator tree
//! to where the memory accumulates, or a class whose instances add up to one.

use super::survey::{ByOwner, Owners};
use super::{ClassRow, Heap, Referrer, rows_of};
use crate::dump::{FastMap, NONE};
use crate::graph::ARRAY_ELEMENT;

/// Dominator tree steps `descend` takes at most, so a corrupt tree cannot loop.
const MAX_DESCENT: usize = 10_000_000;

/// One step from a top-level object towards its accumulation point. A run
/// of same-class objects linked by one field folds into a hop with `chain > 1`.
#[derive(Clone, Copy, Debug)]
pub struct Hop {
    pub object: u32,
    /// Label of the edge from the previous hop.
    pub label: Option<u32>,
    pub chain: u64,
    pub end: u32,
}

/// A top-level object retaining a large share, and where it accumulates.
pub struct ObjectSuspect {
    pub hops: Vec<Hop>,
    /// The accumulation point's dominated set, by class.
    pub keeps: Vec<ClassRow>,
    pub kept_objects: u64,
}

/// A class whose instances together retain a large share.
pub struct ClassSuspect {
    pub row: ClassRow,
    pub biggest: u32,
    pub referrers: Vec<Referrer>,
    /// The dominator classes up from the instances.
    pub owners: Owners,
}

pub enum Suspect {
    Object(ObjectSuspect),
    Class(ClassSuspect),
}

impl Suspect {
    /// The top object a suspect stands for.
    pub fn object(&self) -> u32 {
        match self {
            Suspect::Object(object) => object.hops[0].object,
            Suspect::Class(class) => class.biggest,
        }
    }
}

impl Heap<'_> {
    /// Follow the dominator tree down from `top` while one child holds at
    /// least three quarters: where that stops is the accumulation point.
    pub fn descend(&self, top: u32) -> Vec<Hop> {
        let mut hops = vec![Hop { object: top, label: None, chain: 1, end: top }];
        let mut current = top;
        for _ in 0..MAX_DESCENT {
            let Some((child, label)) = self.heavy_child(current) else { break };
            let folds = hops.len() >= 2;
            let last = hops.last_mut().expect("never empty");
            let is_field = label.is_some_and(|label| label & ARRAY_ELEMENT == 0);
            if folds && self.class(child) == self.class(current) && is_field && label == last.label {
                last.chain += 1;
                last.end = child;
            } else {
                hops.push(Hop { object: child, label, chain: 1, end: child });
            }
            current = child;
        }
        hops
    }

    /// The child that holds at least three quarters of what `object` does, and the label of the first reference
    /// to it.
    fn heavy_child(&self, object: u32) -> Option<(u32, Option<u32>)> {
        let least = self.retained(object).saturating_mul(3);
        let is_heavy = |child: u32| self.dominator(child) == object && self.retained(child) * 4 >= least;
        // Mostly the object references it itself, like the next node of a list: no need to look at all children.
        if let Some((child, label)) = self.dump.objects.edges(object).find(|&(to, _)| is_heavy(to)) {
            return Some((child, Some(label)));
        }
        let (child, bytes) = self.biggest_child(object)?;
        (bytes * 4 >= least).then(|| (child, self.dump.objects.label_of(object, child)))
    }

    /// Objects and classes holding at least `min_percent` percent of the live heap, biggest first. A class
    /// mostly inside another suspect is the same leak one level down and is left out. `settled` gets the
    /// objects they stand for, as [`Suspect::object`], as soon as those are settled.
    pub fn suspects(
        &self,
        min_percent: f64,
        histogram: &[ClassRow],
        settled: impl FnOnce(Vec<u32>),
    ) -> Vec<Suspect> {
        let floor = ((self.live as f64 * min_percent / 100.0) as u64).max(1);
        let mut out = Vec::new();
        let mut inside: FastMap<u32, u64> = FastMap::default();
        // More than fit in the heap at the floor there cannot be.
        let most = usize::try_from(self.live / floor).unwrap_or(usize::MAX);
        for &object in self.top_level(most) {
            if self.retained(object) < floor {
                break;
            }
            if self.excluded(self.class(object)) {
                continue;
            }
            let hops = self.descend(object);
            let (keeps, kept_objects) = self.retained_set(hops.last().expect("never empty").object);
            for kept in &keeps {
                *inside.entry(kept.class).or_default() += kept.instances;
            }
            out.push(Suspect::Object(ObjectSuspect { hops, keeps, kept_objects }));
        }
        let biggest = &self.biggest;
        let rows: Vec<ClassRow> = histogram
            .iter()
            .filter(|row| {
                row.retained >= floor && row.class != self.dump.class_class && !self.excluded(row.class)
            })
            .filter(|row| biggest[row.class as usize].0 < floor)
            .copied()
            .collect();
        let classes: Vec<u32> = rows.iter().map(|row| row.class).collect();
        let dominators = self.dominators_of_classes(&classes);
        let mut covered = vec![false; self.dump.classes.len()];
        let found: Vec<(ClassRow, ByOwner)> = rows
            .into_iter()
            .zip(dominators)
            .filter(|(row, dominators)| {
                let by = dominators.iter().filter(|&(&above, _)| above != NONE && covered[above as usize]);
                let owned: u64 = by.map(|(_, &(count, _))| count).sum();
                covered[row.class as usize] = true;
                (owned + inside.get(&row.class).copied().unwrap_or(0)) * 2 < row.instances
            })
            .collect();
        let of_classes = found.iter().map(|(row, _)| biggest[row.class as usize].1);
        settled(out.iter().map(Suspect::object).chain(of_classes).collect());
        let classes: Vec<u32> = found.iter().map(|(row, _)| row.class).collect();
        let owners = {
            let found: Vec<_> = found.iter().map(|(row, dominators)| (row.class, dominators)).collect();
            self.owners_of(&found)
        };
        let referrers = self.referrers_of_classes(&classes);
        let found = found.into_iter().zip(referrers).zip(owners);
        out.extend(found.map(|(((row, _), referrers), owners)| {
            let biggest = biggest[row.class as usize].1;
            Suspect::Class(ClassSuspect { row, biggest, referrers, owners })
        }));
        out.sort_by_key(|suspect| std::cmp::Reverse(self.suspect_retained(suspect)));
        out
    }

    /// Bytes a suspect stands for.
    pub fn suspect_retained(&self, suspect: &Suspect) -> u64 {
        match suspect {
            Suspect::Object(object) => self.retained(object.hops[0].object),
            Suspect::Class(class) => class.row.retained,
        }
    }

    /// What a class's instances keep alive: everything one of them dominates, themselves included.
    pub fn keeps_of_class(&self, class: u32) -> (Vec<ClassRow>, u64) {
        let by_class = self.dominators.tally_kept(&self.dump.objects, class);
        let count = by_class.values().map(|&(count, _)| count).sum();
        (rows_of(by_class), count)
    }
}
