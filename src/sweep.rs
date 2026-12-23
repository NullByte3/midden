//! Finds the references to given objects. No object knows what references it, but each block lists the
//! objects outside it that it references, so only the blocks that list one of them are read.

use super::blocks::{Decoded, FAR};
use super::dom::DominatorTree;
use super::objects::Objects;
use super::parallel;

/// Objects per bit of the first, rough test.
const ROUGH: u32 = 1 << 10;

/// A set of objects to find the references to.
pub struct Sought {
    /// Ascending, each once.
    objects: Vec<u32>,
    /// A bit per [`ROUGH`] objects, set where one of them is sought.
    rough: Vec<u64>,
}

impl Sought {
    pub fn new(objects: impl IntoIterator<Item = u32>) -> Sought {
        let mut objects: Vec<u32> = objects.into_iter().collect();
        objects.sort_unstable();
        objects.dedup();
        let mut rough = vec![0; objects.last().map_or(0, |&last| (last / ROUGH / 64) as usize + 1)];
        for &object in &objects {
            rough[(object / ROUGH / 64) as usize] |= 1 << (object / ROUGH % 64);
        }
        Sought { objects, rough }
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Whether `test` holds for one of them.
    pub fn any(&self, test: impl Fn(u32) -> bool) -> bool {
        self.objects.iter().any(|&object| test(object))
    }

    #[inline]
    pub fn has(&self, object: u32) -> bool {
        let word = self.rough.get((object / ROUGH / 64) as usize);
        word.is_some_and(|word| word >> (object / ROUGH % 64) & 1 != 0)
            && self.objects.binary_search(&object).is_ok()
    }

    /// Those among the `len` objects from `first` on.
    fn within(&self, first: u32, len: usize) -> &[u32] {
        let start = self.objects.partition_point(|&object| object < first);
        let count = self.objects[start..].partition_point(|&object| object < first + len as u32);
        &self.objects[start..start + count]
    }
}

/// The blocks with a reference to an object that is sought, by position.
pub fn blocks_with(objects: &Objects, sought: &Sought) -> Vec<usize> {
    let listed = objects.each_block(
        || (),
        |(), _, block| {
            !sought.within(block.first, block.len()).is_empty()
                || block.far().iter().any(|&object| sought.has(object))
        },
    );
    listed.into_iter().enumerate().filter(|&(_, listed)| listed).map(|(at, _)| at).collect()
}

/// A worker's arrays, kept from block to block.
#[derive(Default)]
struct Scratch {
    decoded: Decoded,
    /// By target: whether it is sought.
    wanted: Vec<bool>,
    /// The places with a reference to one.
    sources: Vec<u16>,
}

/// Hand every reference from a live object of `blocks` to one that is sought to `found`, as source, target
/// and label. A result per block; the sources ascend, each with its references in slot order.
pub fn each_reference<T: Send>(
    (objects, tree): (&Objects, &DominatorTree),
    blocks: &[usize],
    sought: &Sought,
    start: impl Fn() -> T + Sync,
    found: impl Fn(&mut T, u32, u32, u32) + Sync,
) -> Vec<T> {
    parallel::items_with(blocks, Scratch::default, |scratch, &at| {
        let (block, Scratch { decoded, wanted, sources }) = (&objects.blocks()[at], scratch);
        wanted.clear();
        wanted.resize(FAR as usize, false);
        for &object in sought.within(block.first, block.len()) {
            wanted[(object - block.first) as usize] = true;
        }
        wanted.extend(block.far().iter().map(|&object| sought.has(object)));
        block.decode_references(objects.shapes(), decoded);
        sources.clear();
        sources
            .extend(decoded.pairs().filter(|&(_, target)| wanted[target as usize]).map(|(source, _)| source));
        // The references to the object right after come apart from an object's others.
        sources.sort_unstable();
        sources.dedup();
        let mut out = start();
        for &place in sources.iter().filter(|&&place| tree.is_live(at, u32::from(place))) {
            let source = block.first + u32::from(place);
            for (target, label) in block.edges(objects.shapes(), u32::from(place)) {
                if sought.has(target) {
                    found(&mut out, source, target, label);
                }
            }
        }
        out
    })
}
