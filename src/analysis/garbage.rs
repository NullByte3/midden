//! What the dump still holds but nothing reaches: the garbage by class.

use super::{ClassRow, Heap, rows_of};
use crate::objects::ByClass;

/// With more than one dead object in so many, a sweep over the block is quicker than looking each up.
const MANY: usize = 16;

impl Heap<'_> {
    /// Unreachable objects by class, biggest first, weakly held left out; retained equals shallow.
    pub fn garbage(&self) -> Vec<ClassRow> {
        let objects = &self.dump.objects;
        let garbage = objects.tally_blocks(
            || (),
            |(), at, block| {
                let is_garbage = |place: u32| {
                    !self.dominators.is_live(at, place) && !self.weakly_reachable(block.first + place)
                };
                // A few are looked up one by one.
                let some = self.dominators.dead(at).take(block.len() / MANY + 1).collect::<Vec<_>>();
                if some.len() * MANY > block.len() {
                    return block.tally(objects.shapes(), is_garbage);
                }
                let mut few = ByClass::default();
                for place in some.into_iter().filter(|&place| is_garbage(place)) {
                    let (shape, len) = block.object(objects.shapes(), place);
                    let sums = few.entry(shape.class).or_default();
                    *sums = (sums.0 + 1, sums.1 + u64::from(objects.shapes().shallow(shape, len)));
                }
                few
            },
        );
        rows_of(garbage).into_iter().filter(|row| !self.excluded(row.class)).collect()
    }
}
