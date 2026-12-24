//! The part of the dominator tree a block settles on its own. An object with one referrer is dominated by
//! it, so links inside a block make trees, whose roots are the objects something else leads to: another
//! block, a GC root, or several objects of the block that no single one of them dominates.

use super::NONE;
use super::bytes::{LONG, Part};
use super::census::{Sets, Steps};
use super::regions::Through;
use super::solver::{Links, PLAIN_STEPS, Solver, jump_from};
use crate::blocks::{Block, Decoded, FAR, Shapes};
use crate::dump::FastMap;
use crate::objects::Objects;
use crate::parallel::Lists;
use crate::store::{Bits, prefetch};

/// Bytes are counted in units of the object alignment.
pub const UNIT: u32 = 8;

/// No place in a block, and the mark of a place whose object something outside the block leads to.
pub const NO_PLACE: u16 = u16::MAX;
const ENTERED: u16 = NO_PLACE - 1;
/// Table entries for the places of a block come before those for its far targets.
const PLACES: usize = FAR as usize;

/// A bit per object of a block.
#[derive(Default)]
pub struct Marks(Vec<u64>);

impl Marks {
    pub fn reset(&mut self, len: usize) {
        self.0.clear();
        self.0.resize(len.div_ceil(64), 0);
    }

    /// The `len` bits of `bits` from `first` on.
    fn copy(&mut self, bits: &Bits, first: usize, len: usize) {
        self.0.clear();
        self.0.extend((0..len.div_ceil(64)).map(|word| bits.word_from(first + word * 64)));
        if let (Some(last), rest @ 1..) = (self.0.last_mut(), len % 64) {
            *last &= (1 << rest) - 1;
        }
    }

    pub fn get(&self, place: usize) -> bool {
        self.0[place / 64] >> (place % 64) & 1 != 0
    }

    pub fn set(&mut self, place: usize) {
        self.0[place / 64] |= 1 << (place % 64);
    }

    /// The places marked, ascending.
    fn places(&self) -> impl Iterator<Item = u16> + '_ {
        set_bits(&self.0).map(|place| place as u16)
    }
}

/// The numbers of the bits set, ascending.
fn set_bits(words: &[u64]) -> impl Iterator<Item = u32> + '_ {
    (0u32..).step_by(64).zip(words).flat_map(|(first, &word)| {
        let more = |&bits: &u64| Some(bits & (bits - 1)).filter(|&bits| bits != 0);
        std::iter::successors(Some(word).filter(|&word| word != 0), more)
            .map(move |bits| first + bits.trailing_zeros())
    })
}

/// Where a root was found: its word, the bits of that from the root on, and the number of its tree in the block.
#[derive(Default)]
pub struct LastRoot {
    word: usize,
    left: u64,
    number: u16,
}

/// The roots of a block's trees: a bit per object, with how many of them come before each word.
pub struct Roots {
    bits: Box<[u64]>,
    before: Box<[u16]>,
    /// The trees of the blocks before.
    first: u32,
}

impl Roots {
    /// The roots of a forest, numbered from zero.
    fn new(up: &[u16]) -> Roots {
        let word =
            |some: &[u16]| some.iter().rev().fold(0, |word, &up| word << 1 | u64::from(up == NO_PLACE));
        let bits: Box<[u64]> = up.chunks(64).map(word).collect();
        // A block has too few objects for the count before its last word to leave two bytes.
        let before = bits.iter().scan(0u16, |count, word| {
            let before = *count;
            *count = count.wrapping_add(word.count_ones() as u16);
            Some(before)
        });
        Roots { before: before.collect(), bits, first: 0 }
    }

    pub fn count(&self) -> u32 {
        match (self.before.last(), self.bits.last()) {
            (Some(&before), Some(word)) => u32::from(before) + word.count_ones(),
            _ => 0,
        }
    }

    /// Number the trees from `first` on.
    pub fn renumber(&mut self, first: u32) {
        self.first = first;
    }

    /// The number of the tree the object at `place` is the root of.
    #[inline]
    pub fn number(&self, place: u32) -> Option<u32> {
        let (word, bit) = (self.bits[place as usize / 64], 1u64 << (place % 64));
        let before = u32::from(self.before[place as usize / 64]);
        (word & bit != 0).then(|| self.first + before + (word & (bit - 1)).count_ones())
    }

    /// Start fetching what [`Roots::number`] of the object at `place` reads.
    #[inline]
    pub fn prefetch(&self, place: u32) {
        prefetch(&self.bits[place as usize / 64]);
        prefetch(&self.before[place as usize / 64]);
    }

    /// The places of the roots, ascending.
    pub fn places(&self) -> impl Iterator<Item = u32> + '_ {
        set_bits(&self.bits)
    }

    /// The place of the root of `tree`, one of the block's.
    pub fn place(&self, tree: u32) -> u32 {
        self.place_after(&mut LastRoot::default(), tree)
    }

    /// [`Roots::place`], going on from where the one before was found: that takes no search when there are
    /// not many trees between them.
    pub fn place_after(&self, last: &mut LastRoot, tree: u32) -> u32 {
        let nth = (tree - self.first) as u16;
        if nth < last.number || u32::from(nth - last.number) >= last.left.count_ones() {
            // Words without roots share the number of the one after them, which is the last such.
            last.word = self.before.partition_point(|&before| before <= nth) - 1;
            (last.left, last.number) = (self.bits[last.word], self.before[last.word]);
        }
        for _ in 0..nth - last.number {
            last.left &= last.left - 1;
        }
        last.number = nth;
        last.word as u32 * 64 + last.left.trailing_zeros()
    }

    /// The first tree's number.
    pub fn first(&self) -> u32 {
        self.first
    }
}

/// A forest over one block's objects, by place.
#[derive(Default)]
pub struct Forest {
    /// The object's dominator in the block, [`NO_PLACE`] for a root.
    pub up: Vec<u16>,
    /// The root of the object's tree.
    pub root: Vec<u16>,
    depth: Vec<u16>,
    deepest: u16,
    /// Objects that come before some object above them, each after the one above it. Any others are in such
    /// an order as they come.
    late: Vec<u16>,
    is_late: Marks,
    /// Those of them that are in `late` already.
    listed: Marks,
    /// An object above each, spaced so that any other is a few of these steps away. Made when it is needed.
    jump: Vec<u16>,
    stack: Vec<u16>,
}

/// A place whose root is not known yet, and one on the way up from such a place.
const UNKNOWN: u16 = NO_PLACE;
const WALKING: u16 = NO_PLACE - 1;

impl Forest {
    /// Find the roots and depths from `up`. Links that go round in a circle, which nothing outside leads to,
    /// are cut.
    pub fn grow(&mut self) {
        let len = self.up.len();
        self.root.clear();
        self.depth.clear();
        self.jump.clear();
        self.late.clear();
        self.is_late.reset(len);
        // Most objects come after the one above them, whose root is known by then.
        let mut unknown = std::mem::take(&mut self.stack);
        for (place, &above) in (0u16..).zip(&self.up) {
            let (root, depth) = match self.root.get(usize::from(above)) {
                Some(&UNKNOWN) => (UNKNOWN, 0),
                Some(&root) => (root, self.depth[usize::from(above)] + 1),
                None if above == NO_PLACE => (place, 0),
                None => (UNKNOWN, 0),
            };
            if root == UNKNOWN {
                unknown.push(place);
            }
            self.root.push(root);
            self.depth.push(depth);
        }
        let mut path = Vec::new();
        for place in unknown.drain(..) {
            let mut at = place;
            while self.root[usize::from(at)] == UNKNOWN {
                self.root[usize::from(at)] = WALKING;
                path.push(at);
                at = self.up[usize::from(at)];
            }
            let (mut root, mut depth) = (self.root[usize::from(at)], self.depth[usize::from(at)]);
            if root == WALKING {
                // The top of the circle.
                let top = *path.last().expect("the walk came back to it");
                self.up[usize::from(top)] = NO_PLACE;
                (root, depth) = (top, u16::MAX);
            }
            while let Some(at) = path.pop() {
                depth = depth.wrapping_add(1);
                self.root[usize::from(at)] = root;
                self.depth[usize::from(at)] = depth;
                self.late.push(at);
                self.is_late.set(usize::from(at));
            }
        }
        self.stack = unknown;
        self.deepest = self.depth.iter().copied().max().unwrap_or(0);
    }

    /// Only find the objects that come before some object above them. `up` goes round in no circle.
    fn find_late(&mut self) {
        let len = self.up.len();
        self.late.clear();
        self.is_late.reset(len);
        self.listed.reset(len);
        let mut unlisted = std::mem::take(&mut self.stack);
        for (place, &above) in (0u16..).zip(&self.up) {
            if above != NO_PLACE && (above > place || self.is_late.get(usize::from(above))) {
                self.is_late.set(usize::from(place));
                unlisted.push(place);
            }
        }
        let mut path = Vec::new();
        for place in unlisted.drain(..) {
            let mut at = place;
            while self.is_late.get(usize::from(at)) && !self.listed.get(usize::from(at)) {
                self.listed.set(usize::from(at));
                path.push(at);
                at = self.up[usize::from(at)];
            }
            self.late.extend(path.drain(..).rev());
        }
        self.stack = unlisted;
    }

    /// Visit every object after the one above it.
    pub fn each_down(&self, mut visit: impl FnMut(u16)) {
        for place in 0..self.up.len() {
            if !self.is_late.get(place) {
                visit(place as u16);
            }
        }
        self.late.iter().for_each(|&place| visit(place));
    }

    /// Visit every object but the roots before the one above it.
    fn each_up(&self, mut visit: impl FnMut(u16, u16)) {
        let above = |place: u16| self.up[usize::from(place)];
        for &place in self.late.iter().rev().filter(|&&place| above(place) != NO_PLACE) {
            visit(place, above(place));
        }
        for (place, &above) in self.up.iter().enumerate().rev() {
            if above != NO_PLACE && !self.is_late.get(place) {
                visit(place as u16, above);
            }
        }
    }

    /// The nearest object above both `a` and `b`, or one of them, in the same tree.
    fn meet(&mut self, mut a: u16, mut b: u16) -> u16 {
        let up = |place: u16| self.up[usize::from(place)];
        let depth = |place: u16| self.depth[usize::from(place)];
        if usize::from(self.deepest) <= PLAIN_STEPS {
            while a != b {
                (a, b) = if depth(a) < depth(b) { (a, up(b)) } else { (up(a), b) };
            }
            return a;
        }
        if self.jump.is_empty() {
            self.index_jumps();
        }
        let up = |place: u16| self.up[usize::from(place)];
        let depth = |place: u16| self.depth[usize::from(place)];
        let jump = |place: u16| self.jump[usize::from(place)];
        if depth(a) < depth(b) {
            (a, b) = (b, a);
        }
        while depth(a) > depth(b) {
            a = if depth(jump(a)) >= depth(b) { jump(a) } else { up(a) };
        }
        while a != b {
            (a, b) = if jump(a) == jump(b) { (up(a), up(b)) } else { (jump(a), jump(b)) };
        }
        a
    }

    fn index_jumps(&mut self) {
        let mut jumps = std::mem::take(&mut self.jump);
        jumps.resize(self.up.len(), 0);
        self.each_down(|place| {
            let above = self.up[usize::from(place)];
            jumps[usize::from(place)] = if above == NO_PLACE {
                place
            } else {
                let depth = |place: u32| u32::from(self.depth[place as usize]);
                jump_from(u32::from(above), depth, |place| u32::from(jumps[place as usize])) as u16
            };
        });
        self.jump = jumps;
    }
}

/// Finds which object of its dominating tree dominates each root: the nearest above everything that leads
/// from the tree to the root, straight or through other roots under the same tree.
#[derive(Default)]
pub struct Hooks {
    /// By root, in the caller's numbering: the object so far, [`NO_PLACE`] when nothing leads there straight.
    pub at: Vec<u16>,
    /// `(root, other root)`: whatever leads to the other leads to it.
    pub through: Vec<(u32, u32)>,
    /// The others by root: where each one's start, and them.
    starts: Vec<u32>,
    others: Vec<u32>,
    /// Tarjan's strongly connected components: visit numbers, the lowest reached, the open roots.
    visited: Vec<u32>,
    lowest: Vec<u32>,
    open: Vec<u32>,
    stack: Vec<(u32, u32)>,
}

/// The visit number of a root whose component is done.
const DONE: u32 = u32::MAX;

impl Hooks {
    /// Start over for `roots` roots; `through` is the caller's to fill.
    pub fn reset(&mut self, roots: usize) {
        self.at.clear();
        self.at.resize(roots, NO_PLACE);
    }

    /// Take in what the roots pass on to each other. Roots that lead to one another all get the same
    /// object, so they are settled a group at a time, after the groups that lead to them.
    pub fn settle(&mut self, forest: &mut Forest) {
        if self.through.is_empty() {
            return;
        }
        let roots = self.at.len();
        sort_by_first(&self.through, roots, &mut self.starts, &mut self.others);
        // There may be millions.
        trim(&mut self.through);
        self.visited.clear();
        self.visited.resize(roots, 0);
        self.lowest.clear();
        self.lowest.resize(roots, 0);
        let mut visits = 0;
        for first in 0..roots as u32 {
            if self.visited[first as usize] != 0
                || self.starts[first as usize] == self.starts[first as usize + 1]
            {
                continue;
            }
            self.stack.push((first, self.starts[first as usize]));
            while let Some(&(root, next)) = self.stack.last() {
                let r = root as usize;
                if self.visited[r] == 0 {
                    visits += 1;
                    self.visited[r] = visits;
                    self.lowest[r] = visits;
                    self.open.push(root);
                }
                if next < self.starts[r + 1] {
                    self.stack.last_mut().expect("a root is open").1 += 1;
                    let other = self.others[next as usize];
                    match self.visited[other as usize] {
                        0 => self.stack.push((other, self.starts[other as usize])),
                        DONE => {}
                        visit => self.lowest[r] = self.lowest[r].min(visit),
                    }
                    continue;
                }
                self.stack.pop();
                if let Some(&(from, _)) = self.stack.last() {
                    self.lowest[from as usize] = self.lowest[from as usize].min(self.lowest[r]);
                }
                if self.lowest[r] == self.visited[r] {
                    self.close(forest, root);
                }
            }
        }
    }

    /// Settle the group of roots open since `first`: the groups that lead to it are done.
    fn close(&mut self, forest: &mut Forest, first: u32) {
        let from = self.open.iter().rposition(|&root| root == first).expect("the group is open");
        let mut met = NO_PLACE;
        for &root in &self.open[from..] {
            take(forest, &mut met, self.at[root as usize]);
            let others = self.starts[root as usize] as usize..self.starts[root as usize + 1] as usize;
            // Those in the group itself add nothing yet; the rest are final.
            for &other in &self.others[others] {
                take(forest, &mut met, self.at[other as usize]);
            }
        }
        for root in self.open.drain(from..) {
            self.at[root as usize] = met;
            self.visited[root as usize] = DONE;
        }
    }
}

/// Move `met`, the nearest object above some, up to be above `place` too.
#[inline]
fn take(forest: &mut Forest, met: &mut u16, place: u16) {
    if place != NO_PLACE && place != *met {
        *met = if *met == NO_PLACE { place } else { forest.meet(*met, place) };
    }
}

/// What a block's own references settle.
pub struct Planted {
    pub roots: Roots,
    /// Objects with several referrers in the block, and the one object of it that dominates them.
    pub joined: Box<[(u16, u16)]>,
    /// Shallow units of each tree.
    pub units: Vec<u32>,
    /// A bit per tree: whether it has more than one object.
    pub several: Vec<u64>,
    /// Where each tree's references to other roots start, then the end.
    pub starts: Vec<u32>,
    /// The roots referenced: the place of a root in the block, or a far slot from [`FAR`] on. None for a
    /// single object, which references every far slot.
    pub edges: Vec<u32>,
}

/// Where the dominators of a block's objects are: how far before the object, or one of the codes below. One
/// that is further away is the longer value.
#[derive(Clone, Copy)]
pub struct Settled<'t>(pub Part<'t, u16>);

/// Nothing reaches the object.
const UP_NONE: u8 = 0;
/// The object is the root of a tree: something in another tree dominates it, or only the roots do.
const UP_ROOT: u8 = 1;
/// Dominators this far after the object, to that far before it, take a byte alone.
const UP_NEAR: u8 = 2;
const UP_AFTER: u16 = 52;

/// What a block's objects retain, in units. The longer value has the low four bytes.
#[derive(Clone, Copy)]
pub struct Kept<'t>(pub Part<'t, u32>);

/// The object dominates nothing, or nothing reaches it: it retains its shallow size, which its shape has.
const KEEPS_ITSELF: u8 = 0;

/// A live object of a block, as [`Settled::rows`] has it.
#[derive(Clone, Copy)]
pub struct Row {
    pub place: u16,
    /// The place of its dominator, [`NO_PLACE`] for the root of a tree.
    pub above: u16,
}

/// Where the dominator of an object is.
pub enum Above {
    Nothing,
    Root,
    Place(u32),
}

impl<'t> Settled<'t> {
    #[inline]
    pub fn above(self, place: u32) -> Above {
        match self.0.bytes[place as usize] {
            UP_NONE => Above::Nothing,
            UP_ROOT => Above::Root,
            LONG => Above::Place(u32::from(self.0.long(place))),
            near => Above::Place(place + u32::from(UP_AFTER) - u32::from(near - UP_NEAR)),
        }
    }

    /// Whether something reaches the object.
    #[inline]
    pub fn is_live(self, place: u32) -> bool {
        self.0.bytes[place as usize] != UP_NONE
    }

    pub fn len(self) -> usize {
        self.0.bytes.len()
    }

    /// The places of the objects nothing reaches.
    pub fn dead(self) -> impl Iterator<Item = u32> + 't {
        // Most stretches have none.
        let stretches = (0u32..).step_by(64).zip(self.0.bytes.chunks(64));
        stretches.filter(|(_, some)| some.contains(&UP_NONE)).flat_map(|(first, some)| {
            (first..).zip(some).filter(|&(_, &up)| up == UP_NONE).map(|(place, _)| place)
        })
    }

    /// The live objects in order.
    #[inline]
    pub fn rows(self) -> impl Iterator<Item = Row> + 't {
        let mut longs = self.0.longs();
        (0u16..).zip(self.0.bytes).filter_map(move |(place, &up)| {
            // Nothing dead has a longer value.
            let above = match up {
                UP_NONE => return None,
                UP_ROOT => NO_PLACE,
                LONG => *longs.next().expect("each that says so has one"),
                near => place.wrapping_add(UP_AFTER).wrapping_sub(u16::from(near - UP_NEAR)),
            };
            Some(Row { place, above })
        })
    }

    /// The objects of the block that the one at `place` dominates.
    pub fn below(self, place: u32) -> impl Iterator<Item = u32> + 't {
        let after = u32::from(UP_AFTER);
        let near = place.saturating_sub(after)..(place + u32::from(u8::MAX)).min(self.len() as u32);
        let near = near.filter(move |&object| {
            let code = self.0.bytes[object as usize];
            (UP_NEAR..LONG).contains(&code) && object + after - u32::from(code - UP_NEAR) == place
        });
        near.chain(self.0.with_long(place as u16))
    }
}

impl<'t> Kept<'t> {
    /// The low four bytes of the units the object retains, zero when it is its shallow size.
    #[inline]
    pub fn units(self, place: u32) -> u32 {
        match self.0.bytes[place as usize] {
            LONG => self.0.long(place),
            units => u32::from(units),
        }
    }

    /// [`Kept::units`] of every object, in order.
    #[inline]
    pub fn each(self) -> impl Iterator<Item = u32> + 't {
        let mut longs = self.0.longs();
        self.0.bytes.iter().map(move |&keeps| match keeps {
            LONG => *longs.next().expect("each that says so has one"),
            units => u32::from(units),
        })
    }
}

/// A worker's arrays, kept from block to block.
#[derive(Default)]
pub struct Workspace {
    decoded: Decoded,
    forest: Forest,
    hooks: Hooks,
    solver: Solver,
    /// Objects something outside the block leads to.
    entered: Marks,
    /// Objects with several referrers in the block, and `(object, referrer)` for each.
    joint: Marks,
    shared: Vec<(u16, u16)>,
    /// By place: the number of the object's tree.
    tree: Vec<u16>,
    /// By target: the number of the tree it is the root of, the trees of the block before the far targets.
    ids: Vec<u32>,
    /// By number: the last tree to reference it.
    last: Vec<u16>,
    pairs: Vec<(u16, u32)>,
    starts: Vec<u32>,
    seconds: Vec<u32>,
    numbers: Vec<u32>,
    /// By target: the tree of the block that dominates it, and the object so far.
    owner: Vec<u16>,
    hook: Vec<u16>,
    /// By place: the classes from the object up to the root of its tree.
    sets: Vec<u32>,
    path: Vec<u16>,
}

/// The graph between the trees of one block.
struct Between<'a> {
    starts: &'a [u32],
    targets: &'a [u32],
    numbers: &'a mut Vec<u32>,
}

impl Links for Between<'_> {
    fn span(&self, node: u32) -> (usize, usize) {
        (self.starts[node as usize] as usize, self.starts[node as usize + 1] as usize)
    }

    fn target(&self, at: usize) -> u32 {
        self.targets[at]
    }

    fn claim(&mut self, node: u32, number: u32) -> bool {
        let slot = &mut self.numbers[node as usize];
        let free = *slot == NONE;
        if free {
            *slot = number;
        }
        free
    }

    fn number(&self, node: u32, _order: &[u32]) -> Option<u32> {
        Some(self.numbers[node as usize]).filter(|&number| number != NONE)
    }

    fn entered(&self, _node: u32) -> bool {
        false
    }
}

/// Bytes of a list that a worker keeps the room for.
const MOST_KEPT: usize = 1 << 20;

/// Give back the room of a list that a block made bigger than most.
fn trim<T>(list: &mut Vec<T>) {
    if list.capacity() * size_of::<T>() > MOST_KEPT {
        *list = Vec::new();
    }
}

impl Workspace {
    /// Give back what the last block needed far more of than others.
    fn trim(&mut self) {
        let Workspace { forest, hooks, shared, ids, last, pairs, seconds, owner, hook, .. } = self;
        trim(&mut forest.up);
        trim(shared);
        trim(ids);
        trim(last);
        trim(pairs);
        trim(seconds);
        trim(owner);
        trim(hook);
        if hooks.others.capacity() * size_of::<u32>() > MOST_KEPT {
            *hooks = Hooks::default();
        }
    }

    /// Plant the trees of `block`. `entered` has the objects something outside their block leads to.
    pub fn plant(&mut self, shapes: &Shapes, block: &Block, entered: &Bits) -> Planted {
        if block.is_single() {
            // The one object is a tree, and its references are the far targets.
            return Planted {
                roots: Roots::new(&[NO_PLACE]),
                joined: Box::default(),
                units: vec![block.shallow(shapes, 0) / UNIT],
                several: vec![0],
                starts: vec![0, block.far().len() as u32],
                edges: Vec::new(),
            };
        }
        block.decode(shapes, &mut self.decoded);
        self.entered.copy(entered, block.first as usize, block.len());
        self.link(block);
        self.forest.grow();
        let joined = self.join();
        if !joined.is_empty() {
            for &(place, above) in &joined {
                self.forest.up[usize::from(place)] = above;
            }
            self.forest.grow();
        }
        let planted = self.gather(block, joined);
        self.trim();
        planted
    }

    /// Link every object to its referrer in the block when it has one; those with several are `shared`.
    fn link(&mut self, block: &Block) {
        let up = &mut self.forest.up;
        up.clear();
        up.resize(block.len(), NO_PLACE);
        for place in self.entered.places() {
            up[usize::from(place)] = ENTERED;
        }
        // Nothing is linked for a far target: an entry that says so spares every reference a test.
        up.resize(PLACES + block.far().len(), ENTERED);
        self.joint.reset(block.len());
        self.shared.clear();
        for (from, to) in self.decoded.pairs() {
            let above = up[to as usize];
            let itself = to == u32::from(from);
            up[to as usize] = if above == NO_PLACE && !itself { from } else { above };
            if above < ENTERED && above != from && !itself {
                if !self.joint.get(to as usize) {
                    self.joint.set(to as usize);
                    self.shared.push((to as u16, above));
                }
                self.shared.push((to as u16, from));
            }
        }
        up.truncate(block.len());
        for above in up.iter_mut() {
            *above = if *above == ENTERED { NO_PLACE } else { *above };
        }
        for &(object, _) in &self.shared {
            up[usize::from(object)] = NO_PLACE;
        }
    }

    /// Number the trees of the forest by the places of their roots; how many there are.
    fn number_trees(&mut self) -> usize {
        // First the number of each root, then every object gets its root's.
        let mut count = 0u32;
        self.numbers.clear();
        self.numbers.extend(self.forest.up.iter().map(|&above| {
            count += u32::from(above == NO_PLACE);
            count.wrapping_sub(1)
        }));
        self.tree.clear();
        self.tree.extend(self.forest.root.iter().map(|&root| self.numbers[usize::from(root)] as u16));
        count as usize
    }

    /// The shared objects that one object of the block dominates, and that object: semi-NCA over the trees,
    /// then the exact object in the dominating tree. What nothing outside leads to is garbage and has no say.
    fn join(&mut self) -> Box<[(u16, u16)]> {
        if self.shared.is_empty() {
            return Box::default();
        }
        let roots = self.number_trees();
        let (tree, forest) = (&self.tree, &mut self.forest);
        self.pairs.clear();
        let shared = self.shared.iter();
        self.pairs
            .extend(shared.map(|&(to, from)| (tree[usize::from(from)], u32::from(tree[usize::from(to)]))));
        sort_by_first(&self.pairs, roots, &mut self.starts, &mut self.seconds);
        self.numbers.clear();
        self.numbers.resize(roots, NONE);
        let mut between =
            Between { starts: &self.starts, targets: &self.seconds, numbers: &mut self.numbers };
        let entered = self.entered.places().map(|place| u32::from(tree[usize::from(place)]));
        self.solver.solve(&mut between, entered);
        self.hooks.reset(roots);
        self.hooks.through.clear();
        let solver = &mut self.solver;
        let mut found = Vec::new();
        solver.siblings(|_| true, |_, sibling, to| found.push((to, sibling)));
        let order = &solver.order;
        self.hooks
            .through
            .extend(found.iter().map(|&(to, other)| (order[to as usize], order[other as usize])));
        // The tree that dominates a root, when one does.
        let dominating = |root: u16| {
            let vertex = between.numbers[usize::from(root)];
            let dominator = if vertex == NONE { 0 } else { solver.dom[vertex as usize] };
            (dominator != 0).then(|| order[dominator as usize] as u16)
        };
        for &(to, from) in &self.shared {
            let root = tree[usize::from(to)];
            if dominating(root) == Some(tree[usize::from(from)]) {
                take(forest, &mut self.hooks.at[usize::from(root)], from);
            }
        }
        self.hooks.settle(forest);
        let joint = self.joint.places().filter_map(|place| {
            let root = tree[usize::from(place)];
            dominating(root).map(|_| (place, self.hooks.at[usize::from(root)]))
        });
        joint.collect()
    }

    /// Sum up the trees and list what each references among the other roots, once.
    fn gather(&mut self, block: &Block, joined: Box<[(u16, u16)]>) -> Planted {
        let trees = self.number_trees();
        let (mut units, mut several) = (vec![0; trees], vec![0; trees.div_ceil(64)]);
        for ((&tree, &above), &bytes) in self.tree.iter().zip(&self.forest.up).zip(self.decoded.shallow()) {
            units[usize::from(tree)] += bytes / UNIT;
            several[usize::from(tree) / 64] |= u64::from(above != NO_PLACE) << (tree % 64);
        }
        // The last number stands for anything that is no root.
        let numbers = trees + block.far().len() + 1;
        self.number_targets(block, trees, numbers as u32 - 1);
        self.last.clear();
        self.last.resize(numbers, NO_PLACE);
        self.last[numbers - 1] = ENTERED;
        self.pairs.clear();
        for (from, to) in self.decoded.pairs() {
            let (tree, id) = (self.tree[usize::from(from)], self.ids[to as usize]);
            let last = &mut self.last[id as usize];
            // Most references stay in the tree, or were seen just before.
            if *last != tree && *last != ENTERED && id != u32::from(tree) {
                *last = tree;
                self.pairs.push((tree, to));
            }
        }
        let (mut starts, mut edges) = (Vec::new(), Vec::new());
        sort_by_first(&self.pairs, trees, &mut starts, &mut edges);
        Planted { roots: Roots::new(&self.forest.up), joined, units, several, starts, edges }
    }

    /// Fill `ids`: the block's trees come first, then its far targets. `none` is for an object inside a tree.
    fn number_targets(&mut self, block: &Block, trees: usize, none: u32) {
        self.ids.clear();
        let places = self.forest.up.iter().zip(&self.tree);
        self.ids.extend(places.map(|(&above, &tree)| if above == NO_PLACE { u32::from(tree) } else { none }));
        self.ids.resize(PLACES, none);
        self.ids.extend((trees..trees + block.far().len()).map(|id| id as u32));
    }
}

/// What the rest of the dump settled, for a block to finish its trees with.
pub struct Outcome<'a> {
    pub roots: &'a Roots,
    pub joined: &'a [(u16, u16)],
    /// The roots of every block, to number the far targets.
    pub all_roots: &'a [Roots],
    pub objects: &'a Objects,
    /// By tree: the tree above it, `ROOT` for the roots alone, or `NONE`.
    pub above: &'a [u32],
    /// By block, and the block at hand: the roots that its trees with several objects dominate, each with
    /// another that leads to it.
    pub through: &'a Lists<Through>,
    pub block: usize,
}

/// What finishing a block's trees brings.
pub struct Finished {
    /// The dominators that are too far away for a byte.
    pub far: Vec<u16>,
    /// Reached objects.
    pub reached: u64,
}

impl Workspace {
    /// Finish the trees of `block`: hang the roots of other trees where they belong, and write down in `ups`
    /// where each object's dominator is. `hook` gets the roots that objects of this block dominate, each with
    /// its exact dominator and the classes from that up to the root of its own tree: tree, object, set. Roots
    /// that the root object of a tree dominates may be missing.
    pub fn finish(
        &mut self,
        shapes: &Shapes,
        block: &Block,
        outcome: &Outcome,
        steps: &mut Steps<&Sets>,
        ups: &mut [u8],
        hook: impl Fn(u32, u32, u32),
    ) -> Finished {
        if block.is_single() {
            let live = outcome.above[outcome.roots.first() as usize] != NONE;
            ups[0] = if live { UP_ROOT } else { UP_NONE };
            return Finished { far: Vec::new(), reached: u64::from(live) };
        }
        block.decode_references(shapes, &mut self.decoded);
        self.relink(block, outcome);
        self.forest.grow();
        let trees = self.number_trees();
        let first = outcome.roots.first() as usize;
        let live: Vec<bool> = outcome.above[first..].iter().take(trees).map(|&above| above != NONE).collect();
        let hooked = self.hang(block, outcome, trees);
        self.paths(shapes, block, hooked, steps, hook);
        let (mut far, mut reached) = (Vec::new(), 0);
        for (((place, &above), &tree), up) in (0u16..).zip(&self.forest.up).zip(&self.tree).zip(ups) {
            let live = live[usize::from(tree)];
            let near = (u32::from(place) + u32::from(UP_AFTER)).wrapping_sub(u32::from(above));
            reached += u64::from(live);
            *up = match above {
                _ if !live => UP_NONE,
                NO_PLACE => UP_ROOT,
                _ if near < u32::from(LONG - UP_NEAR) => UP_NEAR + near as u8,
                _ => {
                    far.push(above);
                    LONG
                }
            };
        }
        self.trim();
        Finished { far, reached }
    }

    /// Hand each hooked root to `hook` with its owner and the classes from that up to the root of its tree.
    fn paths(
        &mut self,
        shapes: &Shapes,
        block: &Block,
        hooked: Vec<(u32, u16)>,
        steps: &mut Steps<&Sets>,
        hook: impl Fn(u32, u32, u32),
    ) {
        self.sets.clear();
        self.sets.resize(block.len(), NONE);
        let (sets, up, path) = (&mut self.sets, &self.forest.up, &mut self.path);
        for (tree, place) in hooked {
            let mut at = place;
            while at != NO_PLACE && sets[usize::from(at)] == NONE {
                path.push(at);
                at = up[usize::from(at)];
            }
            let mut set = if at == NO_PLACE { 0 } else { sets[usize::from(at)] };
            while let Some(at) = path.pop() {
                set = steps.next(set, block.shape(shapes, u32::from(at)).class);
                sets[usize::from(at)] = set;
            }
            hook(tree, block.first + u32::from(place), set);
        }
    }

    /// The links [`Workspace::plant`] ended with.
    fn relink(&mut self, block: &Block, outcome: &Outcome) {
        let up = &mut self.forest.up;
        up.clear();
        up.resize(PLACES + block.far().len(), ENTERED);
        up[..block.len()].fill(NO_PLACE);
        for place in outcome.roots.places() {
            up[place as usize] = ENTERED;
        }
        for (from, to) in self.decoded.pairs() {
            let above = up[to as usize];
            up[to as usize] = if above == ENTERED || to == u32::from(from) { above } else { from };
        }
        up.truncate(block.len());
        for above in up.iter_mut() {
            *above = if *above == ENTERED { NO_PLACE } else { *above };
        }
        for &(place, above) in outcome.joined {
            up[usize::from(place)] = above;
        }
    }

    /// The roots that trees of this block dominate, and the exact object of each.
    fn hang(&mut self, block: &Block, outcome: &Outcome, trees: usize) -> Vec<(u32, u16)> {
        let first = outcome.roots.first();
        let above = |tree: u32| {
            let above = outcome.above[tree as usize].wrapping_sub(first);
            if (above as usize) < trees { above as u16 } else { NO_PLACE }
        };
        self.owner.clear();
        self.owner.resize(PLACES, NO_PLACE);
        for (tree, place) in (first..).zip(outcome.roots.places()) {
            self.owner[place as usize] = above(tree);
        }
        self.seconds.clear();
        number_far(outcome.objects, outcome.all_roots, block.far(), &mut self.seconds);
        let far = self.seconds.iter();
        self.owner.extend(far.map(|&tree| if tree == NONE { NO_PLACE } else { above(tree) }));
        self.hook.clear();
        self.hook.resize(self.owner.len(), NO_PLACE);
        for (from, to) in self.decoded.pairs() {
            // No tree has the number that stands for none.
            if self.owner[to as usize] == self.tree[usize::from(from)] {
                take(&mut self.forest, &mut self.hook[to as usize], from);
            }
        }
        let tree = |target: usize| match target.checked_sub(PLACES) {
            Some(slot) => self.seconds[slot],
            None => first + u32::from(self.tree[target]),
        };
        let hooks = self.hook.iter().enumerate().filter(|&(_, &place)| place != NO_PLACE);
        let mut hooked = Vec::with_capacity(hooks.clone().count());
        hooked.extend(hooks.map(|(target, &place)| (tree(target), place)));
        outcome.through.copy(outcome.block, &mut self.hooks.through);
        if self.hooks.through.is_empty() {
            return hooked;
        }
        // Those the root of their dominating tree leads to are its own, whatever else in it does. They may
        // be missing.
        let mut own: Vec<u32> = Vec::new();
        self.hooks.through.retain(|&(tree, other)| {
            let is_pair = other != NONE;
            own.extend((!is_pair).then_some(tree));
            is_pair
        });
        if !own.is_empty() {
            own.sort_unstable();
            hooked.retain(|(tree, _)| own.binary_search(tree).is_err());
        }
        // Roots others pass on to, or that pass on, are settled together.
        let mut index: FastMap<u32, u32> = FastMap::default();
        let mut among = Vec::new();
        let mut number = |tree: u32| {
            *index.entry(tree).or_insert_with(|| {
                among.push(tree);
                among.len() as u32 - 1
            })
        };
        self.hooks.through.iter_mut().for_each(|pair| *pair = (number(pair.0), number(pair.1)));
        self.hooks.reset(among.len());
        hooked.retain(|(tree, place)| match index.get(tree) {
            Some(&root) => {
                self.hooks.at[root as usize] = *place;
                false
            }
            None => true,
        });
        self.hooks.settle(&mut self.forest);
        hooked.extend(among.into_iter().zip(self.hooks.at.iter().copied()));
        hooked
    }
}

/// Adds up what the objects of one block after another retain.
#[derive(Default)]
pub struct Scales {
    forest: Forest,
    sizes: Vec<u32>,
    units: Vec<u64>,
}

/// What some objects of a block retain.
pub struct Weighed {
    /// The low four bytes of the units that take more than one.
    pub more: Vec<u32>,
    /// Objects retaining more units than four bytes hold, and the units.
    pub huge: Vec<(u32, u64)>,
}

impl Scales {
    /// Weigh the objects of `block` and write down in `keeps` what fits a byte. `hooked` has the units of the
    /// trees that hang from them, by place, and `see` gets every live object's place and units.
    pub fn weigh(
        &mut self,
        shapes: &Shapes,
        block: &Block,
        settled: Settled,
        hooked: impl Iterator<Item = (u16, u64)>,
        keeps: &mut [u8],
        mut see: impl FnMut(u16, u64),
    ) -> Weighed {
        block.sizes(shapes, &mut self.sizes);
        self.units.clear();
        self.units.extend(self.sizes.iter().map(|&bytes| u64::from(bytes / UNIT)));
        for (place, units) in hooked {
            self.units[usize::from(place)] += units;
        }
        let up = &mut self.forest.up;
        up.clear();
        up.resize(block.len(), NO_PLACE);
        settled.rows().for_each(|row| up[usize::from(row.place)] = row.above);
        self.forest.find_late();
        let units = &mut self.units;
        self.forest.each_up(|place, above| units[usize::from(above)] += units[usize::from(place)]);

        // An array's shallow size takes a search for its length, so its units are written either way, like
        // those of an object whose shape is written out, which may be one.
        let is_array = block.by_code(shapes, crate::blocks::Shape::is_array, true);
        keeps.fill(KEEPS_ITSELF);
        let (mut more, mut huge) = (Vec::new(), Vec::new());
        for Row { place, .. } in settled.rows() {
            let at = usize::from(place);
            let units = self.units[at];
            see(place, units);
            if units == u64::from(self.sizes[at] / UNIT) && !is_array[usize::from(block.codes()[at])] {
                continue;
            }
            keeps[at] = match u8::try_from(units) {
                Ok(units) if units != LONG && units != KEEPS_ITSELF => units,
                _ => {
                    more.push(units as u32);
                    if units > u64::from(u32::MAX) {
                        huge.push((block.first + u32::from(place), units));
                    }
                    LONG
                }
            };
        }
        Weighed { more, huge }
    }
}

/// The numbers of the trees that these far targets of a block are the roots of, `NONE` for a missing one.
pub fn number_far(objects: &Objects, roots: &[Roots], far: &[u32], out: &mut Vec<u32>) {
    let number = |at: usize, place| roots[at].number(place).expect("a tree's root");
    objects.look_up_far(far, NONE, |at, place| roots[at].prefetch(place), number, out);
}

/// The second parts of `pairs` by their first, which is below `count`: where each one's start, and them.
fn sort_by_first<T: Copy + Into<u32>>(
    pairs: &[(T, u32)],
    count: usize,
    starts: &mut Vec<u32>,
    seconds: &mut Vec<u32>,
) {
    let slot = |first: T| Into::<u32>::into(first) as usize;
    starts.clear();
    starts.resize(count + 1, 0);
    for &(first, _) in pairs {
        starts[slot(first)] += 1;
    }
    let mut total = 0;
    for start in starts.iter_mut() {
        total += *start;
        *start = total;
    }
    seconds.clear();
    seconds.resize(pairs.len(), 0);
    // Filled from the end of each list, so its start is left in `starts`.
    for &(first, second) in pairs.iter().rev() {
        starts[slot(first)] -= 1;
        seconds[starts[slot(first)] as usize] = second;
    }
}
