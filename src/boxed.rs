//! The values of boxed primitives, counted while the heap is read. A leak can hold a hundred million
//! different ones, but those are often close to each other: sorted, and as distances, they take little more
//! than a byte each.

use super::parallel;

/// What there is of one boxed class.
pub struct Tally {
    pub class: u32,
    pub instances: u64,
    pub distinct: u64,
    /// The bits of the most repeated values with how often each comes: most first, then the smaller value.
    pub top: Vec<(u64, u64)>,
}

/// The most repeated values kept per class.
const TOP: usize = 5;

impl Tally {
    fn new(class: u32) -> Tally {
        Tally { class, instances: 0, distinct: 0, top: Vec::new() }
    }

    fn note(&mut self, bits: u64, count: u64) {
        let before = |&(top_bits, top_count): &(u64, u64)| (top_count, bits) > (count, top_bits);
        let at = self.top.partition_point(before);
        if at < TOP {
            self.top.insert(at, (bits, count));
            self.top.truncate(TOP);
        }
    }
}

/// Counts the values of the objects one worker reads.
#[derive(Default)]
pub struct Counter {
    /// By class, the values since those before were sorted. There are few boxed classes.
    open: Vec<(u32, Vec<u64>)>,
    sorted: Vec<Values>,
}

/// Values of a class that are sorted at a time.
const MOST_OPEN: usize = 1 << 15;

impl Counter {
    #[inline]
    pub fn add(&mut self, class: u32, bits: u64) {
        let at = self.open.iter().position(|&(other, _)| other == class).unwrap_or_else(|| {
            self.open.push((class, Vec::with_capacity(MOST_OPEN)));
            self.open.len() - 1
        });
        let values = &mut self.open[at].1;
        values.push(bits);
        if values.len() == MOST_OPEN {
            self.sorted.push(Values::new(class, values));
            values.clear();
        }
    }

    pub fn finish(mut self) -> Vec<Values> {
        for (class, values) in self.open.iter_mut().filter(|(_, values)| !values.is_empty()) {
            self.sorted.push(Values::new(*class, values));
        }
        self.sorted
    }
}

/// Different values of one class, ascending, and how often each comes.
pub struct Values {
    class: u32,
    /// For each its distance from the one before, with a bit that says whether it comes more than once: then
    /// how often follows.
    bytes: Vec<u8>,
    /// For every [`STRETCH`]th the value before it, and where its bytes start.
    marks: Vec<(u64, u32)>,
}

const STRETCH: usize = 1 << 7;

impl Values {
    fn new(class: u32, values: &mut [u64]) -> Values {
        values.sort_unstable();
        let (mut bytes, mut marks, mut last) = (Vec::with_capacity(2 * values.len()), Vec::new(), 0);
        for (nth, same) in values.chunk_by(|a, b| a == b).enumerate() {
            if nth % STRETCH == 0 {
                marks.push((last, bytes.len() as u32));
            }
            let (value, count) = (same[0], same.len());
            push_varint(&mut bytes, u128::from(value - last) << 1 | u128::from(count > 1));
            if count > 1 {
                push_varint(&mut bytes, count as u128);
            }
            last = value;
        }
        bytes.shrink_to_fit();
        marks.shrink_to_fit();
        Values { class, bytes, marks }
    }

    /// Put those from `from` up to, not including, `end` in `once`, or in `more` with how often they come.
    fn copy(&self, from: u64, end: Option<u64>, once: &mut Vec<u64>, more: &mut Vec<(u64, u64)>) {
        let mark = self.marks.partition_point(|&(before, _)| before < from).saturating_sub(1);
        let (mut value, start) = self.marks[mark];
        let mut bytes = self.bytes[start as usize..].iter();
        while let Some(distance) = varint(&mut bytes) {
            value += (distance >> 1) as u64;
            let count = if distance & 1 == 0 { 1 } else { varint(&mut bytes).expect("a count") as u64 };
            if end.is_some_and(|end| value >= end) {
                return;
            }
            if value >= from {
                if count == 1 { once.push(value) } else { more.push((value, count)) }
            }
        }
    }
}

fn push_varint(bytes: &mut Vec<u8>, mut value: u128) {
    while value >= 0x80 {
        bytes.push(value as u8 | 0x80);
        value >>= 7;
    }
    bytes.push(value as u8);
}

#[inline]
fn varint(bytes: &mut std::slice::Iter<u8>) -> Option<u128> {
    let first = *bytes.next()?;
    let mut value = u128::from(first & 0x7f);
    let (mut last, mut shift) = (first, 0);
    while last & 0x80 != 0 {
        shift += 7;
        last = *bytes.next()?;
        value |= u128::from(last & 0x7f) << shift;
    }
    Some(value)
}

/// Values a worker adds up at a time.
const PART: usize = 1 << 18;

/// Add up what the workers counted, by class. Each part is a range of values, so none is in two.
#[allow(clippy::stable_sort_primitive, reason = "it makes use of what is in order already")]
pub fn add_up(mut lists: Vec<Values>) -> Vec<Tally> {
    lists.sort_by_key(|values| values.class);
    let classes: Vec<&[Values]> = lists.chunk_by(|a, b| a.class == b.class).collect();
    let parts: Vec<(usize, u64, Option<u64>)> = classes
        .iter()
        .enumerate()
        .flat_map(|(class, lists)| {
            // The marks are spread like the values.
            let mut marks: Vec<u64> =
                lists.iter().flat_map(|values| &values.marks).map(|mark| mark.0).collect();
            marks.sort_unstable();
            let mut starts: Vec<u64> = marks.into_iter().step_by(PART / STRETCH).collect();
            starts[0] = 0;
            starts.dedup();
            let ends: Vec<Option<u64>> = starts[1..].iter().copied().map(Some).chain([None]).collect();
            starts.into_iter().zip(ends).map(move |(start, end)| (class, start, end))
        })
        .collect();
    let tallies = parallel::items_with(
        &parts,
        Default::default,
        |(once, more): &mut (Vec<u64>, Vec<_>), &(class, start, end)| {
            once.clear();
            more.clear();
            classes[class].iter().for_each(|list| list.copy(start, end, once, more));
            // Lists that ascend, one after another.
            once.sort();
            more.sort_by_key(|&(value, _)| value);
            let mut tally = Tally::new(classes[class][0].class);
            let mut more = more.chunk_by(|a, b| a.0 == b.0).peekable();
            let mut note = |value: u64, count: u64| {
                tally.instances += count;
                tally.distinct += 1;
                tally.note(value, count);
            };
            let sum = |same: &[(u64, u64)]| same.iter().map(|&(_, count)| count).sum::<u64>();
            for same in once.chunk_by(|a, b| a == b) {
                while let Some(before) = more.next_if(|other| other[0].0 < same[0]) {
                    note(before[0].0, sum(before));
                }
                let others = more.next_if(|other| other[0].0 == same[0]).map_or(0, sum);
                note(same[0], same.len() as u64 + others);
            }
            more.for_each(|rest| note(rest[0].0, sum(rest)));
            tally
        },
    );
    let mut all: Vec<Tally> = Vec::new();
    for part in tallies {
        if all.last().is_none_or(|last| last.class != part.class) {
            all.push(Tally::new(part.class));
        }
        let sums = all.last_mut().expect("one for the class");
        sums.instances += part.instances;
        sums.distinct += part.distinct;
        part.top.into_iter().for_each(|(bits, count)| sums.note(bits, count));
    }
    all
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn counts_match_a_map() {
        let mut dice = 1u64;
        let mut below = |count: u64| {
            dice = dice.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (dice >> 20) % count
        };
        let mut expected: BTreeMap<(u32, u64), u64> = BTreeMap::new();
        let mut lists = Vec::new();
        for _ in 0..5 {
            let mut counter = Counter::default();
            for nth in 0..200_000 {
                let (class, bits) = match below(4) {
                    0 => (1, below(300)),
                    1 => (2, nth * 3 + below(3)),
                    2 => (2, u64::MAX - below(3000)),
                    _ => (3, below(1 << 40) << 24),
                };
                counter.add(class, bits);
                *expected.entry((class, bits)).or_default() += 1;
            }
            lists.extend(counter.finish());
        }
        let found = add_up(lists);
        assert_eq!(found.iter().map(|tally| tally.class).collect::<Vec<_>>(), [1, 2, 3]);
        for tally in found {
            let own = || expected.iter().filter(|((class, _), _)| *class == tally.class);
            assert_eq!(tally.instances, own().map(|(_, &count)| count).sum::<u64>());
            assert_eq!(tally.distinct, own().count() as u64);
            let mut top: Vec<(u64, u64)> = own().map(|(&(_, bits), &count)| (bits, count)).collect();
            top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            assert_eq!(tally.top, top[..TOP]);
        }
    }
}
