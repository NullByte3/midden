//! A byte for every object, and a longer value for those that need one.

use zerocopy::FromZeros;

use crate::parallel;
use crate::store::Column;

/// The byte of an object with a longer value.
pub const LONG: u8 = u8::MAX;

/// Objects per entry of the table that finds the longer values. There are no more of them in a stretch than
/// a byte counts, but for its last object.
const STRETCH: usize = 1 << 8;

pub struct Bytes<T> {
    short: Column<u8>,
    /// The longer values, by object.
    long: Column<T>,
    /// How many of them come before every [`STRETCH`]th object.
    before: Vec<u32>,
}

impl<T> Default for Bytes<T> {
    fn default() -> Bytes<T> {
        Bytes { short: Column::default(), long: Column::default(), before: vec![0] }
    }
}

/// The bytes of some objects in a row.
#[derive(Clone, Copy)]
pub struct Part<'b, T> {
    all: &'b Bytes<T>,
    first: usize,
    pub bytes: &'b [u8],
}

fn count_long(bytes: &[u8]) -> u32 {
    bytes.iter().map(|&byte| u32::from(byte == LONG)).sum()
}

impl<T: Copy + PartialEq + FromZeros + Send + Sync> Bytes<T> {
    /// `lists` have the longer values in the order of their objects.
    pub fn new(short: Column<u8>, lists: Vec<Vec<T>>) -> Bytes<T> {
        let long = parallel::joined(lists);
        let stretch = |at: usize| &short[at * STRETCH..short.len().min((at + 1) * STRETCH)];
        let counts = parallel::some(short.len() / STRETCH + 1, |lo, hi| {
            (lo..hi).map(|at| count_long(stretch(at))).collect::<Vec<u32>>()
        });
        let mut before = counts.concat();
        let mut total = 0;
        for count in &mut before {
            total += std::mem::replace(count, total);
        }
        Bytes { short, long, before }
    }
}

impl<T: Copy + PartialEq> Bytes<T> {
    /// The value of `object`, given what a byte stands for.
    #[inline]
    pub fn get(&self, object: usize, short: impl Fn(u8) -> T) -> T {
        match self.short[object] {
            LONG => self.long[self.rank(object)],
            byte => short(byte),
        }
    }

    /// Those of the objects from `first` to `end`.
    #[inline]
    pub fn part(&self, first: usize, end: usize) -> Part<'_, T> {
        Part { all: self, first, bytes: &self.short[first..end] }
    }

    /// How many longer values come before the one of `object`.
    #[inline]
    fn rank(&self, object: usize) -> usize {
        let from = object / STRETCH * STRETCH;
        self.before[object / STRETCH] as usize + count_long(&self.short[from..object]) as usize
    }

    /// The object with the longer value at `rank`.
    fn object_at(&self, rank: usize) -> usize {
        let stretch = self.before.partition_point(|&before| before as usize <= rank) - 1;
        let nth = rank - self.before[stretch] as usize;
        let from = stretch * STRETCH;
        let mut long = (from..).zip(&self.short[from..]).filter(|&(_, &byte)| byte == LONG);
        long.nth(nth).expect("one for each value").0
    }
}

impl<'b, T: Copy + PartialEq> Part<'b, T> {
    /// The longer value of the object at `place`, which has one.
    #[inline]
    pub fn long(self, place: u32) -> T {
        self.all.long[self.all.rank(self.first + place as usize)]
    }

    /// The longer values of its objects, in order.
    #[inline]
    pub fn longs(self) -> std::slice::Iter<'b, T> {
        let (from, to) = (self.all.rank(self.first), self.all.rank(self.first + self.bytes.len()));
        self.all.long[from..to].iter()
    }

    /// The places of the objects with this longer value.
    pub fn with_long(self, value: T) -> impl Iterator<Item = u32> + 'b {
        let ranks = self.all.rank(self.first)..;
        let same = ranks.zip(self.longs()).filter(move |&(_, &long)| long == value);
        same.map(move |(rank, _)| (self.all.object_at(rank) - self.first) as u32)
    }
}
