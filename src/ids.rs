//! The ids of a block's objects. They are addresses, and most objects start where the one before ends: where
//! they are follows from the objects' sizes, but for a few exceptions. That takes next to no room, and some
//! work per id. While the references are resolved, a bit per address answers quicker.

use std::io;

use super::blocks::{Block, GROUP_LEN, Shapes};
use super::cache::{Reader, Writer, pair, split};

/// The ids of a block's objects, by place.
pub enum Ids {
    /// Ascending, and spaced as the objects' sizes have it.
    Spaced(Box<Spacing>),
    /// Any others, one by one.
    Each(Box<[u64]>),
}

/// How far an array reaches in the heap the dump is of, which its shallow size need not say.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ArrayLayout {
    /// Bytes before the elements, for those under eight bytes and for longer ones.
    header: u8,
    wide_header: u8,
    /// Bytes of a reference.
    reference: u8,
}

/// The layouts there are: with compressed references or whole ones, and by the size of an object's header.
const LAYOUTS: [ArrayLayout; 6] = [
    ArrayLayout { header: 16, wide_header: 16, reference: 4 },
    ArrayLayout { header: 12, wide_header: 16, reference: 4 },
    ArrayLayout { header: 16, wide_header: 16, reference: 8 },
    ArrayLayout { header: 24, wide_header: 24, reference: 8 },
    ArrayLayout { header: 20, wide_header: 24, reference: 8 },
    ArrayLayout { header: 12, wide_header: 16, reference: 8 },
];

/// Objects start at multiples of this, or of less.
const ALIGNMENT: u64 = 8;

impl ArrayLayout {
    /// The bytes of an array. `element` is zero for references.
    #[inline]
    fn bytes(self, element: u8, len: u32) -> u64 {
        let element = if element == 0 { self.reference } else { element };
        let header = if element < 8 { self.header } else { self.wide_header };
        (u64::from(header) + u64::from(len) * u64::from(element)).next_multiple_of(ALIGNMENT)
    }
}

/// Ascending ids, from the sizes of the objects.
pub struct Spacing {
    base: u64,
    layout: ArrayLayout,
    /// The distance of the first object of each group from the base.
    starts: Box<[u32]>,
    /// By shape code: the bytes from an object that is no array to the next.
    gaps: Box<[u32]>,
    /// The objects with another distance to the next, by place.
    others: Box<[(u16, u32)]>,
}

/// More exceptions than one in this many objects: the layout was guessed wrong, or there is none.
const MOST_OTHERS: usize = 8;

/// An object while its block is built, as far as its size goes.
#[derive(Clone, Copy)]
pub struct Extent {
    pub code: u8,
    /// The bytes of an array's elements, zero for references; none for other objects.
    pub element: Option<u8>,
    pub len: u32,
}

/// Where the ids of a block with ascending ones are: the first and the last, and the steps they are apart, as
/// a power of two.
#[derive(Clone, Copy)]
pub struct Span {
    pub base: u64,
    last: u64,
    pub shift: u32,
}

impl Span {
    /// The span of these ids; `None` when they do not ascend.
    pub fn of(ids: &[u64]) -> Option<Span> {
        let (base, last) = (*ids.first()?, *ids.last()?);
        let (mut ascending, mut bits, mut before) = (true, ALIGNMENT, base.wrapping_sub(1));
        for &id in ids {
            ascending &= id > before;
            bits |= id - base.min(id);
            before = id;
        }
        ascending.then_some(Span { base, last, shift: bits.trailing_zeros() })
    }

    /// Steps from the first id to the last, both included.
    pub fn steps(self) -> u64 {
        ((self.last - self.base) >> self.shift) + 1
    }
}

impl Ids {
    /// The ids of a block with these objects. `layout` is the one that fit the last block, and is kept up.
    pub fn new(
        ids: &[u64],
        span: Option<Span>,
        extents: &(impl Iterator<Item = Extent> + Clone),
        layout: &mut ArrayLayout,
    ) -> Ids {
        let spaced = |layout| Spacing::new(ids, extents.clone(), layout);
        let few = |others: usize, per: usize| others * per <= ids.len();
        if span.is_none_or(|span| span.last - span.base > u64::from(u32::MAX)) {
            return Ids::Each(ids.into());
        }
        let mut best = spaced(*layout);
        if !few(best.others.len(), MOST_OTHERS) {
            let fewest = |spacing: &Spacing| spacing.others.len();
            best = LAYOUTS.into_iter().map(spaced).min_by_key(fewest).expect("there are layouts");
        }
        // An exception takes as much room as an id.
        if !few(best.others.len(), 2) {
            return Ids::Each(ids.into());
        }
        *layout = best.layout;
        Ids::Spaced(Box::new(best))
    }

    /// The id of the object at `place` of `block`.
    pub fn id(&self, block: &Block, shapes: &Shapes, place: u32) -> u64 {
        match self {
            Ids::Each(ids) => ids[place as usize],
            Ids::Spaced(spacing) => {
                let mut id = 0;
                spacing.walk(block, shapes, place as usize / GROUP_LEN, |at, its| {
                    id = its;
                    at < place
                });
                id
            }
        }
    }

    /// Visit the ids in order.
    pub fn each(&self, block: &Block, shapes: &Shapes, mut visit: impl FnMut(u64)) {
        match self {
            Ids::Each(ids) => ids.iter().for_each(|&id| visit(id)),
            Ids::Spaced(spacing) => {
                for group in 0..spacing.starts.len() {
                    spacing.walk(block, shapes, group, |_, id| {
                        visit(id);
                        true
                    });
                }
            }
        }
    }

    /// The place of `id`, for ascending ids.
    pub fn find(&self, block: &Block, shapes: &Shapes, id: u64) -> Option<u32> {
        match self {
            Ids::Each(ids) => ids.binary_search(&id).ok().map(|place| place as u32),
            Ids::Spaced(spacing) => {
                let distance = id.checked_sub(spacing.base)?;
                let group =
                    spacing.starts.partition_point(|&start| u64::from(start) <= distance).checked_sub(1)?;
                let mut found = None;
                spacing.walk(block, shapes, group, |place, its| {
                    found = (its == id).then_some(place);
                    its < id
                });
                found
            }
        }
    }

    /// The lowest and highest id, when they ascend and none comes twice.
    pub fn range(&self, block: &Block, shapes: &Shapes) -> Option<(u64, u64)> {
        match self {
            Ids::Each(ids) => ids.is_sorted_by(|a, b| a < b).then(|| (ids[0], ids[ids.len() - 1])),
            Ids::Spaced(spacing) => Some((spacing.base, self.id(block, shapes, block.len() as u32 - 1))),
        }
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        match self {
            Ids::Each(ids) => {
                out.number(0)?;
                out.list(ids)
            }
            Ids::Spaced(spacing) => {
                let Spacing { base, layout, starts, gaps, others } = &**spacing;
                out.number(1)?;
                out.number(*base)?;
                out.list(&[layout.header, layout.wide_header, layout.reference])?;
                out.list(starts)?;
                out.list(gaps)?;
                out.rows(others.iter().map(|&(place, gap)| [pair(u32::from(place), gap)]))
            }
        }
    }

    pub fn read(input: &mut Reader) -> io::Result<Ids> {
        if input.number()? == 0 {
            return Ok(Ids::Each(input.list()?.into()));
        }
        let base = input.number()?;
        let [header, wide_header, reference] = input.numbers()?;
        let layout = ArrayLayout { header, wide_header, reference };
        let (starts, gaps) = (input.list()?.into(), input.list()?.into());
        let others =
            input.rows()?.into_iter().map(|[other]| split(other)).map(|(place, gap)| (place as u16, gap));
        Ok(Ids::Spaced(Box::new(Spacing { base, layout, starts, gaps, others: others.collect() })))
    }
}

impl Spacing {
    /// The spacing of ascending ids no more than four gigabytes apart.
    fn new(ids: &[u64], extents: impl Iterator<Item = Extent>, layout: ArrayLayout) -> Spacing {
        let base = ids[0];
        let (mut gaps, mut others) = (Vec::<u32>::new(), Vec::new());
        for (place, (pair, extent)) in (0u16..).zip(ids.windows(2).zip(extents)) {
            let gap = (pair[1] - pair[0]) as u32;
            let expected = if let Some(element) = extent.element {
                u64::from(gap) == layout.bytes(element, extent.len)
            } else {
                let code = usize::from(extent.code);
                if gaps.len() <= code {
                    gaps.resize(code + 1, 0);
                }
                // The first object with a shape speaks for all.
                if gaps[code] == 0 {
                    gaps[code] = gap;
                }
                gaps[code] == gap
            };
            if !expected {
                others.push((place, gap));
            }
        }
        let starts = ids.iter().step_by(GROUP_LEN).map(|id| (id - base) as u32).collect();
        Spacing { base, layout, starts, gaps: gaps.into(), others: others.into() }
    }

    /// Visit the objects of a group, places and ids, until `visit` says no.
    fn walk(&self, block: &Block, shapes: &Shapes, group: usize, mut visit: impl FnMut(u32, u64) -> bool) {
        let first = (group * GROUP_LEN) as u16;
        let mut id = self.base + u64::from(self.starts[group]);
        let mut others =
            self.others[self.others.partition_point(|&(place, _)| place < first)..].iter().peekable();
        block.each_of_group(shapes, group, |place, extent| {
            if !visit(u32::from(place), id) {
                return false;
            }
            id += match others.next_if(|&&(other, _)| other == place) {
                Some(&(_, gap)) => u64::from(gap),
                None => match extent.element {
                    Some(element) => self.layout.bytes(element, extent.len),
                    None => self.gaps.get(usize::from(extent.code)).map_or(0, |&gap| u64::from(gap)),
                },
            };
            true
        });
    }
}

impl Default for ArrayLayout {
    fn default() -> ArrayLayout {
        LAYOUTS[0]
    }
}

/// Finds the places of ids quicker than [`Ids`], for some blocks.
#[derive(Default)]
pub struct IdMaps {
    /// A bit per step of a span, set where an object starts, and the objects of the block before each word.
    bits: Vec<u64>,
    before: Vec<u16>,
    /// The ids of blocks that are too far apart for that.
    ids: Vec<u64>,
}

/// Where one block's part of [`IdMaps`] is.
#[derive(Clone, Copy)]
pub enum IdMap {
    Bits { base: u64, shift: u32, start: usize, words: usize },
    List { start: usize, len: usize },
}

/// Ids this many steps apart on average, or closer, take a bit per step.
const MAX_STEPS_PER_OBJECT: u64 = 64;

impl IdMaps {
    /// Map the ascending ids of a block.
    pub fn add(&mut self, ids: &[u64], span: Span) -> IdMap {
        if span.steps() > MAX_STEPS_PER_OBJECT * ids.len() as u64 {
            self.ids.extend_from_slice(ids);
            return IdMap::List { start: self.ids.len() - ids.len(), len: ids.len() };
        }
        let (start, words) = (self.bits.len(), span.steps().div_ceil(u64::from(u64::BITS)) as usize);
        self.bits.resize(start + words, 0);
        let bits = &mut self.bits[start..];
        for id in ids {
            let step = (id - span.base) >> span.shift;
            bits[(step / 64) as usize] |= 1 << (step % 64);
        }
        let mut count = 0u32;
        self.before.extend(bits.iter().map(|word| {
            let here = count as u16;
            count += word.count_ones();
            here
        }));
        IdMap::Bits { base: span.base, shift: span.shift, start, words }
    }

    pub fn shrink(&mut self) {
        self.bits.shrink_to_fit();
        self.before.shrink_to_fit();
        self.ids.shrink_to_fit();
    }

    /// The place of `id` in the block with this map.
    #[inline]
    pub fn find(&self, map: IdMap, id: u64) -> Option<u32> {
        match map {
            IdMap::Bits { base, shift, start, words } => {
                let distance = id.checked_sub(base)?;
                let step = distance >> shift;
                let at = usize::try_from(step / 64).ok().filter(|&at| at < words)?;
                let (word, bit) = (self.bits[start + at], 1u64 << (step % 64));
                (word & bit != 0 && step << shift == distance)
                    .then(|| u32::from(self.before[start + at]) + (word & (bit - 1)).count_ones())
            }
            IdMap::List { start, len } => {
                self.ids[start..start + len].binary_search(&id).ok().map(|place| place as u32)
            }
        }
    }
}
