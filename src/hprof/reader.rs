//! Buffered big-endian reader over a stored or compressed dump. Stored dumps seek past unwanted
//! bodies; a compressed stream can be copied to a plain file as it inflates, so later passes can
//! seek and split too.

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Take, Write};
use std::path::{Path, PathBuf};

use super::ahead::{Ahead, is_cached};
use super::archive::{self, Input};
use super::{Header, IO_BUFFER_SIZE};
use crate::error::{Error, Result};
use crate::parallel;

enum Source {
    /// The dump's window of its file; reads end where the dump does.
    Plain(Take<File>),
    /// The same, a block at a time.
    Ahead(Ahead),
    Packed(Box<dyn Read>),
}

/// Where a dump stored as is sits: `len` bytes from `offset` of `path`.
#[derive(Clone, Debug)]
pub struct View {
    pub path: PathBuf,
    pub offset: u64,
    pub len: u64,
}

impl View {
    /// A whole file.
    pub fn file(path: &Path) -> io::Result<View> {
        Ok(View { path: path.to_path_buf(), offset: 0, len: std::fs::metadata(path)?.len() })
    }

    /// Fill `space` with the bytes from `pos` on; false when there are not that many.
    pub fn read_at(&self, pos: u64, space: &mut [u8]) -> io::Result<bool> {
        match self.open(pos)?.read_exact(space) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn open(&self, pos: u64) -> io::Result<Take<File>> {
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(self.offset + pos))?;
        Ok(file.take(self.len.saturating_sub(pos)))
    }
}

/// Minimum read into an empty buffer (after a seek), so hopping segments reads their headers, not a
/// buffer's worth each. Other reads fill the buffer.
const MIN_READ: usize = 4 << 10;
/// Bytes a worker reads at a time of a dump that is kept.
const KEPT_PART: usize = 1 << 21;
/// About as much as a walk that stops at the heap reads.
const WALKED: u64 = 1 << 26;
/// `JAVA PROFILE 1.0.1` or `1.0.2`, then a NUL.
const FORMAT_LEN: usize = 18;

/// What one reader leaves to the next.
#[derive(Default)]
pub struct ReaderParts {
    buffer: Vec<u8>,
    ahead: Option<Ahead>,
}

pub struct Reader {
    src: Source,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    /// File offset of `buf[0]`; it wraps around where a block starts before the dump does.
    base: u64,
    pub id_size: u32,
    pub file_size: u64,
    /// Where a dump that is read ahead ends.
    end_of_dump: u64,
    pub gzip: bool,
    /// Where the dump sits when it is stored as is, for seekable reads.
    pub view: Option<View>,
    /// Nothing that was read is let go: the buffer has all of the dump from its start on, and gets at least
    /// this many bytes more at a time.
    keeps: Option<usize>,
    /// The archive member the dump is, when it is one.
    pub member: Option<String>,
    /// Called with the position whenever the buffer refills.
    pub progress: Option<Box<dyn FnMut(u64)>>,
    tee: Option<BufWriter<File>>,
}

impl Reader {
    /// Open a dump and read its header.
    pub fn open(path: &Path) -> Result<(Reader, Header)> {
        let err = |source| Error::File { path: path.to_path_buf(), source };
        let file_size = std::fs::metadata(path).map_err(err)?.len();
        let mut reader = match archive::open(path).map_err(err)? {
            Input::Stored { offset, len, member } => {
                let view = View { path: path.to_path_buf(), offset, len };
                let source = Source::Plain(view.open(0).map_err(err)?);
                Reader { view: Some(view), ..Reader::new(source, file_size, false, member) }
            }
            Input::Packed { stream, gzip, member } => {
                Reader::new(Source::Packed(stream), file_size, gzip, member)
            }
        };
        let not_hprof = |why: &str| Error::Dump(format!("{}: not an hprof file ({why})", path.display()));
        let head = reader.read_bytes(FORMAT_LEN + 1).map_err(|_| not_hprof("too short"))?;
        if !head.starts_with(b"JAVA PROFILE 1.0.") || head[FORMAT_LEN] != 0 {
            return Err(not_hprof("no JAVA PROFILE header"));
        }
        let format = String::from_utf8_lossy(&head[..FORMAT_LEN]).into_owned();
        let id_size = reader.u32().map_err(err)?;
        if id_size != 4 && id_size != 8 {
            return Err(Error::Dump(format!("{}: unsupported identifier size {id_size}", path.display())));
        }
        reader.id_size = id_size;
        let timestamp_ms = reader.u64().map_err(err)?;
        Ok((reader, Header { format, id_size, timestamp_ms }))
    }

    /// Open a stored dump positioned at `pos`, for walking one chunk.
    pub fn open_at(view: &View, pos: u64, id_size: u32) -> io::Result<Reader> {
        let source = Source::Plain(view.open(pos)?);
        Ok(Reader { base: pos, id_size, ..Reader::over(source, view.len, false, None, Vec::new()) })
    }

    /// Open a stored dump at `start` for a walk of about as far as `end`, with what a reader before left.
    pub fn open_with(
        view: &View,
        (start, end): (u64, u64),
        id_size: u32,
        parts: ReaderParts,
    ) -> io::Result<Reader> {
        let ReaderParts { buffer, ahead } = parts;
        // A little is read at once either way.
        let source = if end - start <= IO_BUFFER_SIZE as u64 || is_cached(view, start, end)? {
            Source::Plain(view.open(start)?)
        } else {
            let mut ahead = ahead.map_or_else(|| Ahead::new(view), Ok)?;
            ahead.seek(view.len, start, end)?;
            Source::Ahead(ahead)
        };
        Ok(Reader { base: start, id_size, ..Reader::over(source, view.len, false, None, buffer) })
    }

    /// Have the workers read this much of a stored dump at once, and more when that is not enough, and keep
    /// all of it: see [`Reader::take_all`].
    pub fn keep_all(&mut self, first: usize) {
        self.keeps = Some(first);
    }

    /// All that was read, from the start of the dump on. There is no reading after this.
    pub fn take_all(&mut self) -> Vec<u8> {
        self.buf.truncate(self.end);
        (self.pos, self.end) = (0, 0);
        std::mem::take(&mut self.buf)
    }

    /// Go back to a place that was read before, when all is kept.
    pub fn go_back(&mut self, pos: u64) {
        self.pos = (pos - self.base) as usize;
    }

    fn keep_more(&mut self, need: usize, step: usize) -> io::Result<()> {
        let view = self.view.as_ref().expect("a stored dump");
        let (next, missing) = (self.base + self.end as u64, need - (self.end - self.pos));
        let left = view.len.saturating_sub(next);
        if missing as u64 > left {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let more = left.min(missing.max(step).max(self.end) as u64) as usize;
        // New zeroes take no time, unlike written ones.
        let mut all = vec![0; self.end + more];
        all[..self.end].copy_from_slice(&self.buf[..self.end]);
        self.buf = all;
        let parts = parallel::batches(&mut self.buf[self.end..], KEPT_PART, |start, part| {
            view.read_at(next + start as u64, part)
        });
        for whole in parts {
            if !whole? {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        }
        self.end += more;
        Ok(())
    }

    /// Have the rest of a stored dump read ahead, unless it is cached: for a walk of a good part of it.
    pub fn read_ahead(&mut self) -> io::Result<()> {
        if let (Some(view), Source::Plain(_)) = (&self.view, &self.src) {
            let next = self.base + self.end as u64;
            if next < view.len && !is_cached(view, next, view.len.min(next + WALKED))? {
                let mut ahead = Ahead::new(view)?;
                ahead.seek(view.len, next, view.len)?;
                self.end_of_dump = view.len;
                self.src = Source::Ahead(ahead);
            }
        }
        Ok(())
    }

    /// The buffer and the thread that reads ahead, for the next reader of the same dump.
    pub fn into_parts(self) -> ReaderParts {
        let ahead = if let Source::Ahead(ahead) = self.src { Some(ahead) } else { None };
        ReaderParts { buffer: self.buf, ahead }
    }

    fn new(src: Source, file_size: u64, gzip: bool, member: Option<String>) -> Reader {
        Reader::over(src, file_size, gzip, member, Vec::new())
    }

    fn over(src: Source, file_size: u64, gzip: bool, member: Option<String>, mut buf: Vec<u8>) -> Reader {
        if buf.len() < IO_BUFFER_SIZE {
            buf = vec![0; IO_BUFFER_SIZE];
        }
        Reader {
            src,
            buf,
            pos: 0,
            end: 0,
            base: 0,
            id_size: 0,
            file_size,
            end_of_dump: file_size,
            gzip,
            view: None,
            keeps: None,
            member,
            progress: None,
            tee: None,
        }
    }

    /// Copy every inflated byte, the ones already buffered included, to `path`.
    pub fn tee_to(&mut self, path: &Path) -> io::Result<()> {
        let mut writer = BufWriter::with_capacity(IO_BUFFER_SIZE, File::create(path)?);
        writer.write_all(&self.buf[..self.end])?;
        self.tee = Some(writer);
        Ok(())
    }

    /// Flush the copy; true when one was being written.
    pub fn finish_tee(&mut self) -> io::Result<bool> {
        match self.tee.take() {
            Some(mut writer) => writer.flush().map(|()| true),
            None => Ok(false),
        }
    }

    #[inline]
    pub fn position(&self) -> u64 {
        self.base.wrapping_add(self.pos as u64)
    }

    /// Make `need` bytes available at `pos`, growing the buffer for big records.
    #[inline]
    fn fill(&mut self, need: usize) -> io::Result<()> {
        if self.end - self.pos >= need { Ok(()) } else { self.refill(need) }
    }

    #[cold]
    fn refill(&mut self, need: usize) -> io::Result<()> {
        if let Some(step) = self.keeps {
            self.keep_more(need, step)?;
        } else if matches!(self.src, Source::Ahead(_)) {
            self.next_blocks(need)?;
        } else {
            self.read_more(need)?;
        }
        if let Some(progress) = self.progress.as_mut() {
            progress(self.base.wrapping_add(self.end as u64));
        }
        Ok(())
    }

    /// Go on with the next block, what is left of the last one before it.
    fn next_blocks(&mut self, need: usize) -> io::Result<()> {
        let Source::Ahead(ahead) = &mut self.src else { return Ok(()) };
        let position = self.base.wrapping_add(self.pos as u64);
        // A length from the file past the dump's end is a truncated record, not an allocation.
        if need as u64 > self.end_of_dump.saturating_sub(position) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        while self.end - self.pos < need {
            let Some(mut block) = ahead.next()? else { return Err(io::ErrorKind::UnexpectedEof.into()) };
            let left = &self.buf[self.pos..self.end];
            // The first block starts at a multiple of the alignment, which can be before the place asked for.
            let early =
                if left.is_empty() { position.wrapping_sub(block.base()) as usize } else { block.start };
            if early >= block.end() {
                ahead.give_back(block.buffer);
            } else if let Some(start) = early.checked_sub(left.len()) {
                block.buffer[start..early].copy_from_slice(left);
                (self.base, self.pos, self.end) = (block.base(), start, block.end());
                ahead.give_back(std::mem::replace(&mut self.buf, block.buffer));
            } else {
                // A record longer than the room before a block.
                let mut long = Vec::with_capacity(left.len() + need.next_multiple_of(IO_BUFFER_SIZE) * 2);
                long.extend_from_slice(left);
                long.extend_from_slice(&block.buffer[early..block.end()]);
                (self.base, self.pos, self.end) = (position, 0, long.len());
                ahead.give_back(std::mem::replace(&mut self.buf, long));
                ahead.give_back(block.buffer);
            }
        }
        Ok(())
    }

    fn read_more(&mut self, need: usize) -> io::Result<()> {
        if self.pos > 0 {
            self.buf.copy_within(self.pos..self.end, 0);
            self.base += self.pos as u64;
            self.end -= self.pos;
            self.pos = 0;
        }
        if need > self.buf.len() {
            // A length from the file past a stored dump's end is a truncated record, not an allocation.
            if let Source::Plain(file) = &self.src
                && (need - self.end) as u64 > file.limit()
            {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            self.buf.resize(need.next_multiple_of(IO_BUFFER_SIZE), 0);
        }
        while self.end < need {
            let upto = if self.end == 0 { self.buf.len().min(need.max(MIN_READ)) } else { self.buf.len() };
            let space = &mut self.buf[self.end..upto];
            let read = match &mut self.src {
                Source::Plain(file) => file.read(space),
                Source::Packed(stream) => stream.read(space),
                Source::Ahead(_) => unreachable!("read in blocks"),
            };
            match read? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                n => {
                    if let Some(writer) = self.tee.as_mut() {
                        writer.write_all(&self.buf[self.end..self.end + n])?;
                    }
                    self.end += n;
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn read_bytes(&mut self, n: usize) -> io::Result<&[u8]> {
        self.fill(n)?;
        let bytes = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(bytes)
    }

    /// Step over `n` bytes: a seek on a plain file, a drain on gzip.
    #[inline]
    pub fn skip(&mut self, n: u64) -> io::Result<()> {
        let buffered = (self.end - self.pos) as u64;
        if n <= buffered {
            self.pos += n as usize;
            return Ok(());
        }
        self.skip_far(n - buffered)
    }

    /// Step over `n` bytes the file must have.
    pub fn pass(&mut self, n: u64) -> io::Result<()> {
        let left = match &self.src {
            Source::Plain(file) => (self.end - self.pos) as u64 + file.limit(),
            Source::Ahead(_) => self.end_of_dump.saturating_sub(self.position()),
            Source::Packed(_) => u64::MAX,
        };
        if n > left { Err(io::ErrorKind::UnexpectedEof.into()) } else { self.skip(n) }
    }

    #[cold]
    fn skip_far(&mut self, rest: u64) -> io::Result<()> {
        match &mut self.src {
            Source::Ahead(ahead) => {
                (self.base, self.pos) = (self.base.wrapping_add(self.end as u64) + rest, 0);
                self.end = 0;
                ahead.skip_to(self.base)
            }
            Source::Plain(file) if self.tee.is_none() => {
                self.base += self.end as u64 + rest;
                self.pos = 0;
                self.end = 0;
                file.set_limit(file.limit().saturating_sub(rest));
                file.get_mut().seek(SeekFrom::Current(rest as i64)).map(drop)
            }
            _ => {
                self.pos = self.end;
                let mut remaining = rest;
                while remaining > 0 {
                    let n = remaining.min(IO_BUFFER_SIZE as u64) as usize;
                    self.read_bytes(n)?;
                    remaining -= n as u64;
                }
                Ok(())
            }
        }
    }

    #[inline]
    pub fn u8(&mut self) -> io::Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    pub fn u16(&mut self) -> io::Result<u16> {
        Ok(super::be_uint(self.read_bytes(2)?) as u16)
    }

    #[inline]
    pub fn u32(&mut self) -> io::Result<u32> {
        Ok(super::be_uint(self.read_bytes(4)?) as u32)
    }

    #[inline]
    pub fn u64(&mut self) -> io::Result<u64> {
        Ok(super::be_uint(self.read_bytes(8)?))
    }

    #[inline]
    pub fn id(&mut self) -> io::Result<u64> {
        let n = self.id_size as usize;
        Ok(super::be_uint(self.read_bytes(n)?))
    }

    /// The next byte without consuming it; call after `at_eof` said no.
    pub fn peek(&self) -> u8 {
        self.buf[self.pos]
    }

    /// The `n` bytes from `at` on without consuming them, when they are at hand or come next.
    pub fn peek_at(&mut self, at: u64, n: usize) -> Option<&[u8]> {
        if at == self.position() {
            self.fill(n).ok()?;
        }
        let from = usize::try_from(at.wrapping_sub(self.base)).ok()?;
        self.buf[..self.end].get(from..from.checked_add(n)?)
    }

    /// The bytes that come next, as far as they are read.
    pub fn at_hand(&self) -> &[u8] {
        &self.buf[self.pos..self.end]
    }

    /// Step over so many of the bytes at hand.
    pub fn pass_by(&mut self, count: usize) {
        self.pos += count;
    }

    /// Go on to the next `byte`; false when there is none before `until`.
    pub fn find(&mut self, byte: u8, until: u64) -> bool {
        while self.position() < until && !self.at_eof() {
            let left = until - self.position();
            let some = &self.buf[self.pos..self.end];
            let some = &some[..some.len().min(usize::try_from(left).unwrap_or(usize::MAX))];
            if let Some(at) = some.iter().position(|&other| other == byte) {
                self.pos += at;
                return true;
            }
            self.pos += some.len();
        }
        false
    }

    pub fn at_eof(&mut self) -> bool {
        self.fill(1).is_err()
    }
}
