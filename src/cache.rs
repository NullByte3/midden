//! The index cache: dump model and graph, written next to the dump so later runs skip the two big
//! passes. The file name keys on the dump's size, mtime and graph options, so stale caches never match.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use zerocopy::{FromBytes, Immutable, IntoBytes};

use super::boxed::Tally;
use super::classes::{Classes, Names};
use super::dump::{ArrayHashes, Dump, Symbols, Thread, Trace};
use super::graph::{Graph, ReferencePolicy};
use super::hash::{FNV_OFFSET_BASIS, FNV_PRIME};
use super::hprof::{Frame, Header, IO_BUFFER_SIZE, Piece, Root, RootKind};
use super::objects::Objects;
use super::sizes::{SizeMode, Sizing};

const MAGIC: &[u8; 8] = b"CTDLHEAP";
const VERSION: u32 = 12;
/// Spreads each key field before the next is folded in. Part of the file name: never change.
const KEY_ROTATION: u32 = 17;

/// What a cached index depends on.
#[derive(Clone, Copy)]
pub struct Key {
    pub file_size: u64,
    pub mtime: u64,
    pub reference_policy: ReferencePolicy,
    pub sizes: SizeMode,
}

impl Key {
    /// The key for a dump file under these options.
    pub fn of(path: &Path, reference_policy: ReferencePolicy, sizes: SizeMode) -> io::Result<Key> {
        let metadata = fs::metadata(path)?;
        let mtime = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |duration| duration.as_secs());
        Ok(Key { file_size: metadata.len(), mtime, reference_policy, sizes })
    }

    pub fn hash(&self) -> u64 {
        let mut hash = FNV_OFFSET_BASIS;
        for value in [
            self.file_size,
            self.mtime,
            u64::from(self.reference_policy.soft),
            u64::from(self.reference_policy.weak),
            self.sizes as u64,
            u64::from(VERSION),
        ] {
            hash = (hash ^ value).wrapping_mul(FNV_PRIME).rotate_left(KEY_ROTATION);
        }
        hash
    }
}

/// `<dump>.midden/`, next to the dump.
pub fn cache_dir(dump: &Path) -> PathBuf {
    let name = dump
        .file_name()
        .map_or_else(|| "dump".to_string(), |file_name| file_name.to_string_lossy().into_owned());
    dump.with_file_name(format!("{name}.midden"))
}

/// The cached index for a key.
pub fn index_path(dir: &Path, key: &Key) -> PathBuf {
    dir.join(format!("index-{:016x}.bin", key.hash()))
}

/// The inflated copy of a gzipped dump for a key.
pub fn inflated_path(dir: &Path, key: &Key) -> PathBuf {
    dir.join(format!("inflated-{:016x}.hprof", key.hash()))
}

/// Drop cache files that belong to other versions of the dump.
pub fn sweep(dir: &Path, key: &Key) {
    let keep = format!("{:016x}", key.hash());
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if (name.starts_with("index-") || name.starts_with("inflated-")) && !name.contains(&keep) {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Writes an index file: numbers as this machine has them, and lists behind their length.
pub struct Writer(BufWriter<File>);

impl Writer {
    pub fn number(&mut self, value: u64) -> io::Result<()> {
        self.0.write_all(value.as_bytes())
    }

    pub fn list<T: IntoBytes + Immutable>(&mut self, values: &[T]) -> io::Result<()> {
        self.number(values.len() as u64)?;
        self.0.write_all(values.as_bytes())
    }

    /// A list of things that are so many numbers each.
    pub fn rows<const N: usize>(&mut self, rows: impl Iterator<Item = [u64; N]>) -> io::Result<()> {
        self.list(&rows.collect::<Vec<_>>())
    }

    pub fn text(&mut self, text: &str) -> io::Result<()> {
        self.list(text.as_bytes())
    }
}

/// Two numbers as one, for [`Writer::rows`].
pub fn pair(first: u32, second: u32) -> u64 {
    u64::from(first) | u64::from(second) << 32
}

pub fn split(pair: u64) -> (u32, u32) {
    (pair as u32, (pair >> 32) as u32)
}

/// The one of `all` with this number.
pub fn one_of<T: Copy>(all: &[T], number: u8) -> io::Result<T> {
    all.get(usize::from(number)).copied().ok_or_else(|| io::ErrorKind::InvalidData.into())
}

/// Reads back what a [`Writer`] wrote.
pub struct Reader {
    file: BufReader<File>,
    /// Bytes left in the file, which no list is longer than.
    left: u64,
}

impl Reader {
    pub fn number(&mut self) -> io::Result<u64> {
        let mut value = 0u64;
        self.file.read_exact(value.as_mut_bytes())?;
        self.left = self.left.saturating_sub(size_of::<u64>() as u64);
        Ok(value)
    }

    pub fn list<T: FromBytes + IntoBytes>(&mut self) -> io::Result<Vec<T>> {
        let len = self.number()?;
        let bytes = len.checked_mul(size_of::<T>() as u64).filter(|&bytes| bytes <= self.left);
        self.left -= bytes.ok_or(io::ErrorKind::InvalidData)?;
        let mut values = T::new_vec_zeroed(len as usize).map_err(|_| io::ErrorKind::OutOfMemory)?;
        self.file.read_exact(values.as_mut_bytes())?;
        Ok(values)
    }

    /// A list of a known length.
    pub fn numbers<T: FromBytes + IntoBytes, const N: usize>(&mut self) -> io::Result<[T; N]> {
        self.list()?.try_into().map_err(|_| io::ErrorKind::InvalidData.into())
    }

    pub fn rows<const N: usize>(&mut self) -> io::Result<Vec<[u64; N]>> {
        self.list()
    }

    pub fn text(&mut self) -> io::Result<String> {
        String::from_utf8(self.list()?).map_err(|_| io::ErrorKind::InvalidData.into())
    }
}

/// An index file that is not complete, under another name.
pub struct Unfinished {
    writer: Writer,
    part: PathBuf,
    path: PathBuf,
}

/// Start the index file with the hashes, which the analysis is about to use up.
pub fn start(path: &Path, key: &Key, hashes: &ArrayHashes) -> io::Result<Unfinished> {
    let part = path.with_extension("part");
    let mut writer = Writer(BufWriter::with_capacity(IO_BUFFER_SIZE, File::create(&part)?));
    writer.list(MAGIC)?;
    writer.number(u64::from(VERSION))?;
    writer.number(key.hash())?;
    hashes.write(&mut writer)?;
    Ok(Unfinished { writer, part, path: path.to_path_buf() })
}

impl Unfinished {
    /// Write the rest, and give the file its name.
    pub fn finish(self, dump: &Dump, graph: &Graph) -> io::Result<()> {
        let Unfinished { mut writer, part, path } = self;
        write(&mut writer, dump, graph)?;
        writer.0.flush()?;
        drop(writer);
        fs::rename(part, path)
    }
}

fn write(out: &mut Writer, dump: &Dump, graph: &Graph) -> io::Result<()> {
    out.text(&dump.header.format)?;
    out.text(dump.member.as_deref().unwrap_or_default())?;
    let Sizing { header, array_header, ref_size, mode } = dump.sizing;
    out.list(&[dump.header.id_size, header, array_header, ref_size, mode as u32])?;
    out.list(&[u8::from(dump.gzip), u8::from(dump.truncated)])?;
    out.list(&[dump.header.timestamp_ms, dump.file_size, dump.dangling_roots, dump.marked_unreachable])?;
    out.rows(dump.chunks.iter().map(|&(start, end)| [start, end]))?;
    out.rows(dump.pieces.iter().map(|piece| [piece.start, piece.end, piece.min, piece.max]))?;
    dump.names.write(out)?;
    dump.symbols.write(out)?;
    dump.classes.write(out)?;
    out.list(&dump.class_objects)?;
    dump.objects.write(out)?;
    out.number(dump.boxed.len() as u64)?;
    for Tally { class, instances, distinct, top } in &dump.boxed {
        out.list(&[u64::from(*class), *instances, *distinct])?;
        out.rows(top.iter().map(|&(bits, count)| [bits, count]))?;
    }
    out.rows(dump.roots.iter().map(|&(object, root)| {
        let Root { id, kind, thread_serial, frame, trace_serial } = root;
        [id, pair(object, kind as u32), pair(thread_serial, frame), u64::from(trace_serial)]
    }))?;
    out.rows(
        dump.threads
            .iter()
            .map(|thread| [pair(thread.object, thread.serial), u64::from(thread.trace_serial)]),
    )?;
    out.number(dump.traces.len() as u64)?;
    for (&serial, trace) in &dump.traces {
        out.number(u64::from(serial))?;
        out.list(&trace.frames)?;
    }
    out.rows(dump.frames.values().map(|frame| {
        let &Frame { id, method_id, source_id, class_serial, line } = frame;
        [id, method_id, source_id, pair(class_serial, line.cast_unsigned())]
    }))?;
    out.rows(dump.class_by_serial.iter().map(|(&serial, &class)| [pair(serial, class)]))?;
    out.list(&[dump.class_class, dump.string_class, dump.value_label, dump.name_label])?;
    out.rows(graph.weak_edges().iter().map(|&(from, to)| [pair(from, to)]))?;
    out.number(graph.dangling)
}

/// The cached index for a key, or None when there is none. With `strings` the hashes of the Strings have to
/// be in it too.
pub fn load(path: &Path, key: &Key, dump_path: &str, strings: bool) -> Option<(Dump, Graph, ArrayHashes)> {
    let file = File::open(path).ok()?;
    let left = file.metadata().ok()?.len();
    let mut input = Reader { file: BufReader::with_capacity(IO_BUFFER_SIZE, file), left };
    let magic: [u8; 8] = input.numbers().ok()?;
    if magic != *MAGIC || input.number().ok()? != u64::from(VERSION) || input.number().ok()? != key.hash() {
        return None;
    }
    let hashes = ArrayHashes::read(&mut input).ok()?;
    if strings && !hashes.has_strings() {
        return None;
    }
    let (dump, graph) = read(&mut input, dump_path).ok()?;
    Some((dump, graph, hashes))
}

fn read(input: &mut Reader, path: &str) -> io::Result<(Dump, Graph)> {
    let format = input.text()?;
    let member = Some(input.text()?).filter(|member| !member.is_empty());
    let [id_size, header, array_header, ref_size, mode] = input.numbers()?;
    let sizing = Sizing { header, array_header, ref_size, mode: one_of(&SizeMode::ALL, mode as u8)? };
    let [gzip, truncated] = input.numbers()?.map(|flag: u8| flag != 0);
    let [timestamp_ms, file_size, dangling_roots, marked_unreachable] = input.numbers()?;
    let chunks = input.rows()?.into_iter().map(|[start, end]| (start, end)).collect();
    let pieces =
        input.rows()?.into_iter().map(|[start, end, min, max]| Piece { start, end, min, max }).collect();
    let (names, symbols) = (Names::read(input)?, Symbols::read(input)?);
    let (classes, class_objects) = (Classes::read(input)?, input.list()?);
    let objects = Objects::read(input, sizing)?;
    let mut boxed = Vec::new();
    for _ in 0..input.number()? {
        let [class, instances, distinct] = input.numbers()?;
        let top = input.rows()?.into_iter().map(|[bits, count]| (bits, count)).collect();
        boxed.push(Tally { class: class as u32, instances, distinct, top });
    }
    let root = |[id, first, second, trace_serial]: [u64; 4]| {
        let ((object, kind), (thread_serial, frame)) = (split(first), split(second));
        let kind = one_of(&RootKind::ALL, kind as u8)?;
        Ok((object, Root { id, kind, thread_serial, frame, trace_serial: trace_serial as u32 }))
    };
    let roots = input.rows()?.into_iter().map(root).collect::<io::Result<_>>()?;
    let thread = |[first, trace_serial]: [u64; 2]| {
        let (object, serial) = split(first);
        Thread { object, serial, trace_serial: trace_serial as u32 }
    };
    let threads = input.rows()?.into_iter().map(thread).collect();
    let mut traces = HashMap::new();
    for _ in 0..input.number()? {
        traces.insert(input.number()? as u32, Trace { frames: input.list()? });
    }
    let frame = |[id, method_id, source_id, last]: [u64; 4]| {
        let (class_serial, line) = split(last);
        (id, Frame { id, method_id, source_id, class_serial, line: line.cast_signed() })
    };
    let frames = input.rows()?.into_iter().map(frame).collect();
    let class_by_serial = input.rows()?.into_iter().map(|[class]| split(class)).collect();
    let [class_class, string_class, value_label, name_label] = input.numbers()?;
    let dump = Dump {
        path: path.to_string(),
        file_size,
        gzip,
        member,
        header: Header { format, id_size, timestamp_ms },
        truncated,
        sizing,
        chunks,
        pieces,
        names,
        symbols,
        classes,
        class_objects,
        objects,
        boxed,
        roots,
        dangling_roots,
        marked_unreachable,
        threads,
        traces,
        frames,
        class_by_serial,
        class_class,
        string_class,
        value_label,
        name_label,
    };
    let weak = input.rows()?.into_iter().map(|[edge]| split(edge)).collect();
    let graph = Graph::new(&dump, weak, input.number()?);
    Ok((dump, graph))
}
