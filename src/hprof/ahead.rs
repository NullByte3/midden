//! Reading ahead: a thread fetches the next block of a stored dump while the walk is at the one before, so
//! that neither the disk nor the walk waits for the other. It goes past the system's file cache where that
//! can be: a dump may be bigger than what is left of the memory, and making room for it page by page takes
//! longer than reading it.

use std::fs::File;
use std::hash::{BuildHasher, RandomState};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use super::IO_BUFFER_SIZE;
use super::reader::View;

/// Bytes read at a time.
const BLOCK_SIZE: usize = 1 << 19;
/// Blocks on their way to a walk at a time.
const LANES: usize = 2;
/// What the place in the file, the place in memory and the length are multiples of, for a direct read.
const ALIGNMENT: usize = 1 << 12;
/// Room before a block for what the walk has left of the one before.
const SLACK: usize = IO_BUFFER_SIZE;
/// A walk that goes on further away than this does not get what is on the way.
const FAR: u64 = BLOCK_SIZE as u64 * 4;
/// Reads that tell whether a stretch of the file is cached, and how long one takes at most if it is.
const SAMPLES: u64 = 3;
const AT_HAND: Duration = Duration::from_micros(20);

/// A block on its way to the walk: `len` bytes from `start` of the buffer on.
pub struct Block {
    pub buffer: Vec<u8>,
    pub start: usize,
    pub len: usize,
    /// Where the bytes are in the dump, below zero for what comes before it in its archive.
    offset: i64,
}

impl Block {
    /// Where in the dump the byte is that the buffer starts with, or would, wrapping around below zero.
    pub fn base(&self) -> u64 {
        self.offset.wrapping_sub(self.start as i64) as u64
    }

    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

/// A thread that reads a block at a time.
struct Lane {
    requests: Sender<(u64, Vec<u8>)>,
    blocks: Receiver<io::Result<Block>>,
}

/// Threads that read blocks of a file for one walk after another.
pub struct Ahead {
    /// They take turns.
    lanes: Vec<Lane>,
    /// Blocks asked for and not taken yet, and the lane that has the first of them.
    asked: usize,
    turn: usize,
    /// Where the dump starts and ends in the file.
    offset: u64,
    end: u64,
    /// The place in the file of the next block to ask for, and the one from which on it waits to be needed.
    next: u64,
    until: u64,
    spare: Vec<Vec<u8>>,
}

impl Lane {
    fn start(view: &View) -> io::Result<Lane> {
        let (requests, asked) = mpsc::channel();
        let (filled, blocks) = mpsc::channel();
        let mut file = Blocks::open(view)?;
        // It ends when either of the channels does.
        thread::Builder::new().spawn(move || {
            for (at, buffer) in asked {
                if filled.send(file.read(at, buffer)).is_err() {
                    break;
                }
            }
        })?;
        Ok(Lane { requests, blocks })
    }
}

impl Ahead {
    /// Start the threads.
    pub fn new(view: &View) -> io::Result<Ahead> {
        let lanes = (0..LANES).map(|_| Lane::start(view)).collect::<io::Result<_>>()?;
        let (offset, end) = (view.offset, view.offset + view.len);
        Ok(Ahead { lanes, asked: 0, turn: 0, offset, end, next: 0, until: 0, spare: Vec::new() })
    }

    /// Go on at `pos` of the dump, which is `len` long: up to `until` blocks are read before they are needed.
    pub fn seek(&mut self, len: u64, pos: u64, until: u64) -> io::Result<()> {
        while self.asked > 0 {
            let block = self.receive()?;
            self.give_back(block.buffer);
        }
        self.end = self.offset + len;
        self.next = (self.offset + pos) / ALIGNMENT as u64 * ALIGNMENT as u64;
        self.until = self.offset + until;
        self.ask();
        Ok(())
    }

    /// The walk goes on at `pos`: when that is far off, what is before it is not read.
    pub fn skip_to(&mut self, pos: u64) -> io::Result<()> {
        let far = self.offset + pos > self.next + FAR;
        if far { self.seek(self.end - self.offset, pos, self.until - self.offset) } else { Ok(()) }
    }

    /// The next block, `None` at the end of the dump. The first may start before the place asked for, and the
    /// last end after the dump.
    pub fn next(&mut self) -> io::Result<Option<Block>> {
        if self.asked == 0 {
            if self.next >= self.end {
                return Ok(None);
            }
            self.until = self.until.max(self.next + 1);
            self.ask();
        }
        let mut block = self.receive()?;
        self.ask();
        // The file can have less than its size said when it was opened, and more than the dump.
        let left = (self.end - self.offset) as i64 - block.offset;
        block.len = block.len.min(usize::try_from(left).unwrap_or(0));
        Ok((block.len > 0).then_some(block))
    }

    /// Take back a buffer that came with a block.
    pub fn give_back(&mut self, buffer: Vec<u8>) {
        // The walk makes bigger ones for long records.
        if buffer.len() == BUFFER_SIZE {
            self.spare.push(buffer);
        }
    }

    fn receive(&mut self) -> io::Result<Block> {
        let block = self.lanes[self.turn].blocks.recv();
        (self.asked, self.turn) = (self.asked - 1, (self.turn + 1) % self.lanes.len());
        block.map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?
    }

    fn ask(&mut self) {
        while self.asked < self.lanes.len() && self.next < self.until.min(self.end) {
            let buffer = self.spare.pop().unwrap_or_else(|| vec![0; BUFFER_SIZE]);
            let lane = &self.lanes[(self.turn + self.asked) % self.lanes.len()];
            // A thread that is gone shows when its block is taken.
            let _ = lane.requests.send((self.next, buffer));
            self.asked += 1;
            self.next += BLOCK_SIZE as u64;
        }
    }
}

const BUFFER_SIZE: usize = SLACK + BLOCK_SIZE + ALIGNMENT;

/// The file, for reads of whole blocks.
struct Blocks {
    path: PathBuf,
    file: File,
    len: u64,
    direct: bool,
    /// Where the dump starts in it.
    offset: u64,
}

impl Blocks {
    fn open(view: &View) -> io::Result<Blocks> {
        // Not every file system has direct reads.
        let direct = open_direct(&view.path);
        let is_direct = direct.is_some();
        let file = direct.map_or_else(|| File::open(&view.path), Ok)?;
        let len = file.metadata()?.len();
        Ok(Blocks { path: view.path.clone(), file, len, direct: is_direct, offset: view.offset })
    }

    fn read(&mut self, at: u64, mut buffer: Vec<u8>) -> io::Result<Block> {
        let start = SLACK + buffer[SLACK..].as_ptr().align_offset(ALIGNMENT);
        let space = &mut buffer[start..start + BLOCK_SIZE];
        let expected = self.len.saturating_sub(at).min(BLOCK_SIZE as u64);
        let mut len = self.fill(at, space);
        if self.direct && len.as_ref().map_or(true, |&len| (len as u64) < expected) {
            // Or it has, but not for blocks aligned like these.
            (self.file, self.direct) = (File::open(&self.path)?, false);
            len = self.fill(at, space);
        }
        Ok(Block { buffer, start, len: len?, offset: at as i64 - self.offset as i64 })
    }

    /// Fill `space` with what the file has from `at` on; how much that is.
    fn fill(&mut self, at: u64, space: &mut [u8]) -> io::Result<usize> {
        self.file.seek(SeekFrom::Start(at))?;
        let mut len = 0;
        // A direct read can only go on where the first could have started.
        while len < space.len() && (!self.direct || len % ALIGNMENT == 0) {
            match self.file.read(&mut space[len..]) {
                Ok(0) => break,
                Ok(n) => len += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(len)
    }
}

/// The file opened for reads that go past the system's cache, where there is such a thing.
fn open_direct(path: &Path) -> Option<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_DIRECT, which is not the same everywhere.
        let flag = if cfg!(any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")) {
            0o40_000
        } else if cfg!(any(target_arch = "arm", target_arch = "aarch64")) {
            0o200_000
        } else {
            return None;
        };
        File::options().read(true).custom_flags(flag).open(path).ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}

/// Whether the system has most of the dump from `start` to `end` in its cache, going by how long it takes to
/// read a little of it. That little is another one every time: it is in the cache afterwards.
pub fn is_cached(view: &View, start: u64, end: u64) -> io::Result<bool> {
    let mut file = File::open(&view.path)?;
    let (mut page, mut at_hand) = ([0; 64], 0);
    let random = RandomState::new();
    let step = (end.saturating_sub(start) / SAMPLES).max(1);
    for sample in 0..SAMPLES {
        let at = view.offset + start + sample * step + random.hash_one(sample) % step;
        file.seek(SeekFrom::Start(at))?;
        let began = Instant::now();
        let _ = file.read(&mut page)?;
        at_hand += u64::from(began.elapsed() < AT_HAND);
        // It takes a while to find out that it is not: once is enough, as a rule.
        if at_hand * 2 <= sample {
            return Ok(false);
        }
    }
    Ok(true)
}
