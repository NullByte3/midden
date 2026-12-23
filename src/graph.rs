//! What the object graph has besides the references the blocks hold: the roots, and the referents that do
//! not count as held.

use super::classes::RefKind;
use super::dump::Dump;

/// Label flag: the edge is an array element, the low bits are its index.
pub const ARRAY_ELEMENT: u32 = 1 << 31;
/// Label of the edge from a class object to its class loader.
pub const LOADER: u32 = ARRAY_ELEMENT - 1;

/// Which referents count as strongly held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ReferencePolicy {
    pub soft: bool,
    pub weak: bool,
}

impl ReferencePolicy {
    pub fn keeps(self, kind: RefKind) -> bool {
        match kind {
            RefKind::Soft => self.soft,
            _ => self.weak,
        }
    }
}

pub struct Graph {
    /// The virtual root every GC root hangs off; equals the object count.
    pub root: u32,
    /// Referent edges left out of the graph proper, sorted by source.
    weak: Vec<(u32, u32)>,
    /// References to ids the dump does not contain.
    pub dangling: u64,
    /// References the blocks hold.
    pub edge_count: u64,
    /// Distinct GC root objects, by id.
    pub roots: Vec<u32>,
}

impl Graph {
    pub fn new(dump: &Dump, mut weak: Vec<(u32, u32)>, dangling: u64) -> Graph {
        let objects = &dump.objects;
        weak.sort_unstable();
        let mut roots: Vec<u32> = dump.roots.iter().map(|&(object, _)| object).collect();
        roots.sort_unstable();
        roots.dedup();
        roots.sort_by(|&a, &b| objects.order(a, b));
        Graph {
            root: objects.len() as u32,
            weak,
            dangling,
            edge_count: objects.blocks().iter().map(|block| u64::from(block.edge_count())).sum(),
            roots,
        }
    }

    pub fn weak_referents(&self, object: u32) -> impl Iterator<Item = u32> + '_ {
        let lo = self.weak.partition_point(|edge| edge.0 < object);
        self.weak[lo..].iter().take_while(move |edge| edge.0 == object).map(|edge| edge.1)
    }

    pub fn weak_edges(&self) -> &[(u32, u32)] {
        &self.weak
    }
}
