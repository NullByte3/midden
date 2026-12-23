//! Fan-out over `--threads` workers, which are started once and wait for work in between. Nothing is shared
//! mutably: each worker returns its part and the caller merges.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::thread;

use rayon_core::{ThreadPool, ThreadPoolBuilder};
use zerocopy::FromZeros;

use super::store::{Bits, Column};

/// Workers when the core count is unknown, and before `--threads` is applied.
pub const DEFAULT_THREADS: usize = 4;

static THREADS: AtomicUsize = AtomicUsize::new(DEFAULT_THREADS);

pub fn set_threads(count: usize) {
    THREADS.store(count.max(1), Relaxed);
}

pub fn threads() -> usize {
    THREADS.load(Relaxed)
}

/// Split `0..len` into one range per worker and run `f` on each, in order.
pub fn ranges<T: Send>(len: usize, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let workers = threads().min(len.max(1));
    if workers <= 1 {
        return vec![f(0, len)];
    }
    let (step, f) = (len.div_ceil(workers), &f);
    run((0..workers).map(|worker| move || f((worker * step).min(len), ((worker + 1) * step).min(len))))
}

/// Run `f(start, piece)` on one piece of `data` per worker, `start` being its offset; results in order.
pub fn chunks<T: Send, R: Send>(data: &mut [T], f: impl Fn(usize, &mut [T]) -> R + Sync) -> Vec<R> {
    let (step, f) = (data.len().div_ceil(threads()).max(1), &f);
    run(data.chunks_mut(step).enumerate().map(|(i, piece)| move || f(i * step, piece)))
}

/// Run `f(start, part)` on parts of `data` of `step` items, which the workers take as they free up; results
/// in order.
pub fn batches<T: Send, R: Send>(
    data: &mut [T],
    step: usize,
    f: impl Fn(usize, &mut [T]) -> R + Sync,
) -> Vec<R> {
    let parts: Vec<_> = (0..).step_by(step).zip(data.chunks_mut(step).map(Mutex::new)).collect();
    items(&parts, |(start, part)| f(*start, &mut part.lock().expect("a part is taken once")))
}

/// Split `0..len` into ranges of `step`, which the workers take as they free up: for work that is uneven.
/// Results come back in order.
pub fn stretches<T: Send>(len: usize, step: usize, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let starts: Vec<usize> = (0..len).step_by(step).collect();
    items(&starts, |&start| f(start, len.min(start + step)))
}

/// Lists shorter than this are not worth starting the workers for.
const FEW: usize = 1 << 12;

/// [`ranges`], on the caller alone for a few.
pub fn some<T: Send>(len: usize, f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    if len < FEW { vec![f(0, len)] } else { ranges(len, f) }
}

/// Sort on the workers: each a part, which the caller merges.
pub fn sort_by<T: Send>(items: &mut [T], order: impl Fn(&T, &T) -> Ordering + Sync) {
    if items.len() >= FEW {
        chunks(items, |_, part| part.sort_unstable_by(&order));
    }
    items.sort_by(order);
}

/// Run `f` over every item, workers taking the next as they free up; results come back in item order.
pub fn items<I: Sync, T: Send>(items: &[I], f: impl Fn(&I) -> T + Sync) -> Vec<T> {
    items_with(items, || (), |(), item| f(item))
}

/// [`items`] with a `scratch` per worker, handed to `f` for each item it takes.
pub fn items_with<I: Sync, S, T: Send>(
    items: &[I],
    scratch: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, &I) -> T + Sync,
) -> Vec<T> {
    let workers = threads().min(items.len().max(1));
    if workers <= 1 {
        let mut scratch = scratch();
        return items.iter().map(|item| f(&mut scratch, item)).collect();
    }
    let (next, f, scratch) = (&AtomicUsize::new(0), &f, &scratch);
    let mut out: Vec<(usize, T)> = run((0..workers).map(|_| {
        move || {
            let (mut mine, mut scratch) = (Vec::new(), scratch());
            loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(item) = items.get(i) else { break mine };
                mine.push((i, f(&mut scratch, item)));
            }
        }
    }))
    .into_iter()
    .flatten()
    .collect();
    out.sort_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, result)| result).collect()
}

/// Take in every item: each worker starts with a value of its own and adds the items it gets to it. The
/// workers' values, in no particular order.
pub fn fold<I: Sync, S: Send>(
    items: &[I],
    start: impl Fn() -> S + Sync,
    add: impl Fn(&mut S, &I) + Sync,
) -> Vec<S> {
    let workers = threads().min(items.len().max(1));
    let (next, start, add) = (&AtomicUsize::new(0), &start, &add);
    run((0..workers).map(|_| {
        move || {
            let mut sum = start();
            while let Some(item) = items.get(next.fetch_add(1, Relaxed)) {
                add(&mut sum, item);
            }
            sum
        }
    }))
}

/// The threads behind the workers. A task must not wait for another one but by running it here: nothing that
/// takes a lock, or makes a value others wait for, may share out work while it has it.
fn pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        ThreadPoolBuilder::new().num_threads(threads()).build().expect("threads can be started")
    })
}

/// Run each task on a worker, the caller being one of them; results in task order.
fn run<'env, T: Send + 'env>(tasks: impl Iterator<Item = impl FnOnce() -> T + Send + 'env>) -> Vec<T> {
    let mut tasks: Vec<_> = tasks.collect();
    let Some(own) = tasks.pop() else { return Vec::new() };
    if tasks.is_empty() {
        return vec![own()];
    }
    let mut results: Vec<Option<T>> = tasks.iter().map(|_| None).collect();
    let last = pool().in_place_scope(|scope| {
        for (task, result) in tasks.into_iter().zip(&mut results) {
            scope.spawn(move |_| *result = Some(task()));
        }
        own()
    });
    results.into_iter().map(|result| result.expect("every task ran")).chain([last]).collect()
}

/// Make something of each value on the workers, one each; results in order.
pub fn each<T: Send, R: Send>(values: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let f = &f;
    if threads() == 1 {
        values.into_iter().map(f).collect()
    } else {
        run(values.into_iter().map(|value| move || f(value)))
    }
}

/// Move the lists into `out` one after another, which they fill. Each is dropped once it is copied.
pub fn gather<T: Copy + Send + Sync>(lists: Vec<Vec<T>>, out: &mut [T]) {
    let few = out.len() < FEW;
    let (mut rest, mut parts) = (out, Vec::with_capacity(lists.len()));
    for list in lists {
        let (to, tail) = std::mem::take(&mut rest).split_at_mut(list.len());
        if few {
            to.copy_from_slice(&list);
        } else {
            parts.push(Mutex::new((to, list)));
        }
        rest = tail;
    }
    items(&parts, |part| {
        let mut part = part.lock().expect("a list is moved once");
        let list = std::mem::take(&mut part.1);
        part.0.copy_from_slice(&list);
    });
}

/// The lists in one column, one after another.
pub fn joined<T: Copy + FromZeros + Send + Sync>(lists: Vec<Vec<T>>) -> Column<T> {
    let mut column = Column::zeroed(lists.iter().map(Vec::len).sum());
    gather(lists, &mut column);
    column
}

/// Run `work` over every item on the workers and hand the results to `consume` in item order, on the
/// calling thread, as each one and all before it are done. Workers stay at most `ahead` items each ahead of
/// it, so only that many results are held at once. Every worker keeps one `scratch` for all it does.
/// `consume` returning false stops the rest.
pub fn ordered<I: Sync, S, T: Send>(
    items: &[I],
    ahead: usize,
    scratch: impl Fn() -> S + Sync,
    work: impl Fn(&mut S, &I) -> T + Sync,
    mut consume: impl FnMut(T) -> bool,
) {
    let workers = threads().min(items.len().max(1));
    if workers <= 1 {
        let mut scratch = scratch();
        for item in items {
            if !consume(work(&mut scratch, item)) {
                return;
            }
        }
        return;
    }
    let window = workers.saturating_mul(ahead);
    let state = Mutex::new(Ordered {
        next: 0,
        consumed: 0,
        stop: false,
        ready: (0..items.len()).map(|_| None).collect(),
    });
    let (done, room) = (Condvar::new(), Condvar::new());
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut scratch = scratch();
                loop {
                    let i = {
                        let mut state = state.lock().expect("worker panicked");
                        while !state.stop && state.next < items.len() && state.next >= state.consumed + window
                        {
                            state = room.wait(state).expect("worker panicked");
                        }
                        if state.stop || state.next >= items.len() {
                            return;
                        }
                        state.next += 1;
                        state.next - 1
                    };
                    let result = work(&mut scratch, &items[i]);
                    state.lock().expect("worker panicked").ready[i] = Some(result);
                    done.notify_all();
                }
            });
        }
        for i in 0..items.len() {
            let result = {
                let mut state = state.lock().expect("worker panicked");
                loop {
                    if let Some(result) = state.ready[i].take() {
                        state.consumed = i + 1;
                        break result;
                    }
                    state = done.wait(state).expect("worker panicked");
                }
            };
            room.notify_all();
            if !consume(result) {
                state.lock().expect("worker panicked").stop = true;
                room.notify_all();
                return;
            }
        }
    });
}

/// Shared by the workers of [`ordered`]: the next item to claim, how many were consumed, the results.
struct Ordered<T> {
    next: usize,
    consumed: usize,
    stop: bool,
    ready: Vec<Option<T>>,
}

/// `len` copies of `value` in a column, filled by the workers.
pub fn filled<T: FromZeros + Copy + Send + Sync>(len: usize, value: T) -> Column<T> {
    let mut column = Column::zeroed(len);
    chunks(&mut column, |_, part| part.fill(value));
    column
}

/// A bit per index in `0..len`, set where `f` holds, filled by the workers.
pub fn bits(len: usize, f: impl Fn(usize) -> bool + Sync) -> Bits {
    let mut bits = Bits::new(len);
    chunks(bits.words(), |start, words| {
        for (word, at) in words.iter_mut().zip((start * 64..).step_by(64)) {
            *word = (at..(at + 64).min(len)).rev().fold(0, |word, index| word << 1 | u64::from(f(index)));
        }
    });
    bits
}

/// Lists that the workers fill, each in no particular order. A worker holds its items back until it has many
/// and adds them in one piece, sorted by list.
pub struct Lists<T> {
    count: usize,
    pieces: RwLock<Vec<Piece<T>>>,
}

/// Items by list.
struct Piece<T> {
    items: Vec<T>,
    /// Where those of each list start, then the end.
    starts: Vec<u32>,
}

impl<T> Piece<T> {
    fn list(&self, list: usize) -> &[T] {
        &self.items[self.starts[list] as usize..self.starts[list + 1] as usize]
    }
}

/// Items a worker holds back.
const HELD: usize = 1 << 15;

/// A worker's way into the lists. What it holds back goes in when it is dropped.
pub struct Sender<'l, T: Copy + Default> {
    lists: &'l Lists<T>,
    held: Vec<T>,
    /// The list each of them is for.
    to: Vec<u32>,
}

impl<T: Copy + Default> Lists<T> {
    pub fn new(count: usize) -> Lists<T> {
        Lists { count, pieces: RwLock::default() }
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn sender(&self) -> Sender<'_, T> {
        Sender { lists: self, held: Vec::new(), to: Vec::new() }
    }

    /// Items in a list, once every sender is gone.
    pub fn count(&self, list: usize) -> usize {
        self.pieces.read().expect("worker panicked").iter().map(|piece| piece.list(list).len()).sum()
    }

    /// Put a list in `out`, once every sender is gone.
    pub fn copy(&self, list: usize, out: &mut Vec<T>) {
        out.clear();
        out.reserve_exact(self.count(list));
        for piece in &*self.pieces.read().expect("worker panicked") {
            out.extend_from_slice(piece.list(list));
        }
    }
}

impl<T: Copy + Default> Sender<'_, T> {
    #[inline]
    pub fn send(&mut self, list: usize, item: T) {
        if self.held.len() == HELD {
            self.hand_over();
        }
        self.held.push(item);
        self.to.push(list as u32);
    }

    fn hand_over(&mut self) {
        let mut starts = vec![0; self.lists.count + 1];
        for &list in &self.to {
            starts[list as usize] += 1;
        }
        let mut total = 0;
        for start in &mut starts {
            total += *start;
            *start = total;
        }
        let mut items = vec![T::default(); self.held.len()];
        // Filled from the end of each list, so its start is left in `starts`.
        for (&item, &list) in self.held.iter().zip(&self.to) {
            starts[list as usize] -= 1;
            items[starts[list as usize] as usize] = item;
        }
        self.held.clear();
        self.to.clear();
        self.lists.pieces.write().expect("worker panicked").push(Piece { items, starts });
    }
}

impl<T: Copy + Default> Drop for Sender<'_, T> {
    fn drop(&mut self) {
        if !self.held.is_empty() {
            self.hand_over();
        }
    }
}

/// Work started beside the caller's own, on another thread when there is more than one worker.
pub enum Aside<'scope, T> {
    Started(thread::ScopedJoinHandle<'scope, T>),
    Waiting(Box<dyn FnOnce() -> T + 'scope>),
}

/// Start `f` beside the caller; with one worker it runs when its result is taken.
pub fn aside<'scope, T: Send + 'scope>(
    scope: &'scope thread::Scope<'scope, '_>,
    f: impl FnOnce() -> T + Send + 'scope,
) -> Aside<'scope, T> {
    if threads() > 1 { Aside::Started(scope.spawn(f)) } else { Aside::Waiting(Box::new(f)) }
}

impl<T> Aside<'_, T> {
    pub fn take(self) -> T {
        match self {
            Aside::Started(handle) => handle.join().expect("worker panicked"),
            Aside::Waiting(f) => f(),
        }
    }
}
