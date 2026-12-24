//! Big arrays as plain vectors. A large one is its own mapping from the allocator: zeroed room costs no
//! memory until written, and growing or shrinking it remaps instead of copying.

use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64};

use zerocopy::{FromBytes, FromZeros, IntoBytes};

/// An array of plain values, zeroed when made.
pub struct Column<T>(Vec<T>);

impl<T> Default for Column<T> {
    fn default() -> Column<T> {
        Column(Vec::new())
    }
}

impl<T: FromZeros> Column<T> {
    /// `len` zeroes.
    pub fn zeroed(len: usize) -> Column<T> {
        Column(T::new_vec_zeroed(len).expect("column too large"))
    }
}

impl<T> Column<T> {
    pub fn into_inner(self) -> Vec<T> {
        self.0
    }

    /// Keep only the first `len` values, and the room for them.
    pub fn shorten(&mut self, len: usize) {
        self.0.truncate(len);
        self.0.shrink_to_fit();
    }

    pub fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
}

impl Column<u32> {
    /// The values as atomics, for workers filling disjoint slots.
    pub fn atomics(&mut self) -> &[AtomicU32] {
        <[AtomicU32]>::mut_from_bytes(self.0.as_mut_bytes()).expect("AtomicU32 has the layout of u32")
    }
}

impl Column<u16> {
    /// The values as atomics, for workers filling disjoint slots.
    pub fn atomics(&mut self) -> &[AtomicU16] {
        <[AtomicU16]>::mut_from_bytes(self.0.as_mut_bytes()).expect("AtomicU16 has the layout of u16")
    }
}

impl Column<u64> {
    /// The values as atomics, for workers adding into shared slots.
    pub fn atomics(&mut self) -> &[AtomicU64] {
        <[AtomicU64]>::mut_from_bytes(self.0.as_mut_bytes()).expect("AtomicU64 has the layout of u64")
    }
}

impl<T> Deref for Column<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> DerefMut for Column<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T> FromIterator<T> for Column<T> {
    fn from_iter<I: IntoIterator<Item = T>>(values: I) -> Column<T> {
        Column(values.into_iter().collect())
    }
}

impl<T> Extend<T> for Column<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, values: I) {
        self.0.extend(values);
    }
}

/// One bit per index, in a column.
#[derive(Default)]
pub struct Bits {
    words: Column<u64>,
}

impl Bits {
    pub fn new(len: usize) -> Bits {
        Bits { words: Column::zeroed(len.div_ceil(64)) }
    }

    pub fn get(&self, index: usize) -> bool {
        self.words[index / 64] >> (index % 64) & 1 != 0
    }

    pub fn set(&mut self, index: usize) {
        self.words[index / 64] |= 1 << (index % 64);
    }

    /// Keep only the first `len` bits, and the room for them.
    pub fn shorten(&mut self, len: usize) {
        self.words.shorten(len.div_ceil(64));
    }

    /// The 64 bits from `index` on, clear past the end.
    pub fn word_from(&self, index: usize) -> u64 {
        let word = |at: usize| self.words.get(at).copied().unwrap_or(0);
        let (at, shift) = (index / 64, index % 64);
        let low = word(at) >> shift;
        if shift == 0 { low } else { low | word(at + 1) << (64 - shift) }
    }

    /// The words, 64 indices each, lowest bit first.
    pub fn words(&mut self) -> &mut [u64] {
        &mut self.words
    }

    /// The words as atomics, for workers setting bits.
    pub fn atomics(&mut self) -> &[AtomicU64] {
        self.words.atomics()
    }
}

/// Ask for the cache line holding `value` ahead of its use: a hint, so wrong guesses only cost the fetch.
/// SSE's `prefetcht0` on x86, nothing elsewhere.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse"))]
#[inline]
pub fn prefetch<T>(value: &T) {
    safe_arch::prefetch_t0(value);
}

#[cfg(not(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse")))]
pub fn prefetch<T>(_value: &T) {}
