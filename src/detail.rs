//! Pass three: the bytes behind the numbers. One read fetches the records the report prints, hashes the
//! arrays the index pass left out, and runs `--find` / `--where`.

use std::io;

use super::dump::{Dump, FastMap};
use super::hash::{FNV_OFFSET_BASIS, FNV_PRIME, GOLDEN_RATIO};
use super::hprof::{Body, IO_BUFFER_SIZE, Piece, Sink, Ty, Value};
use super::source::Source;
use super::strings::Needle;
use crate::error::Result;

/// Fetched bodies are cut here; an inspected 100MB array shows its start.
pub const MAX_BODY_BYTES: usize = 1 << 16;

/// A fetched record body, cut at `MAX_BODY_BYTES` bytes.
pub struct RawRecord {
    pub ty: Ty,
    pub len: u32,
    pub data: Vec<u8>,
}

/// A `--where CLASS.FIELD=VALUE` filter: per class id, the field to read.
pub struct Filter {
    pub classes: FastMap<u64, (u32, Ty)>,
    pub expect: String,
}

/// What one read should collect.
#[derive(Default)]
pub struct Request {
    /// Record bodies to keep.
    pub want: Vec<u64>,
    /// String arrays to hash.
    pub hash: Vec<u64>,
    /// String arrays to search, and the text.
    pub search: Option<(Vec<u64>, Needle)>,
    pub filter: Option<Filter>,
}

#[derive(Default)]
pub struct Fetched {
    pub raw: FastMap<u64, RawRecord>,
    /// Sorted ids that were hashed, and the hashes of each as [`ArrayHash`] has them (zero: not in the file).
    pub hashed: Vec<u64>,
    pub hashes: Vec<[u64; 2]>,
    /// String arrays that matched `--find`.
    pub found: Vec<u64>,
    /// Instances that matched `--where`.
    pub matched: Vec<u64>,
}

impl Fetched {
    pub fn hashes_of(&self, id: u64) -> Option<[u64; 2]> {
        self.hashed.binary_search(&id).ok().map(|i| self.hashes[i]).filter(|&hashes| hashes != [0; 2])
    }

    /// Fold a later read's bodies and hashes into this one, for the shell.
    pub fn merge(&mut self, other: Fetched) {
        self.raw.extend(other.raw);
        if self.hashed.is_empty() {
            self.hashed = other.hashed;
            self.hashes = other.hashes;
        }
    }
}

impl Request {
    pub fn is_empty(&self) -> bool {
        self.want.is_empty() && self.records_only()
    }

    /// Whether the read only keeps record bodies.
    fn records_only(&self) -> bool {
        self.hash.is_empty() && self.by_id()
    }

    /// Whether every record the read needs is named by id, so only the pieces holding those ids are read.
    fn by_id(&self) -> bool {
        self.search.is_none() && self.filter.is_none()
    }
}

/// One read of the file that collects everything in `request`.
pub fn fetch(source: &Source, dump: &Dump, mut request: Request) -> Result<Fetched> {
    if request.is_empty() {
        return Ok(Fetched::default());
    }
    let searched = request.search.as_mut().map(|(ids, _)| ids);
    for list in [&mut request.want, &mut request.hash].into_iter().chain(searched) {
        list.sort_unstable();
        list.dedup();
    }
    let picked = pieces_for(source, dump, &request);
    if picked.as_ref().is_some_and(Vec::is_empty) {
        return Ok(Fetched::default());
    }
    let parts = source.scan(picked.as_deref().unwrap_or(&dump.chunks), "reading details", || Fetcher {
        request: &request,
        id_size: dump.header.id_size,
        want: Seeker::new(&request.want),
        hash: Seeker::new(&request.hash),
        search: Seeker::new(request.search.as_ref().map_or(&[], |(ids, _)| ids)),
        raw: FastMap::default(),
        hashes: Vec::new(),
        found: Vec::new(),
        matched: Vec::new(),
    })?;
    let mut out = Fetched { hashes: vec![[0; 2]; request.hash.len()], ..Fetched::default() };
    for part in parts {
        out.raw.extend(part.raw);
        for (i, hash) in part.hashes {
            out.hashes[i] = hash;
        }
        out.found.extend(part.found);
        out.matched.extend(part.matched);
    }
    out.hashed = request.hash;
    Ok(out)
}

/// For a read of records named by id on a seekable file, the pieces whose id range holds one, adjacent
/// ones joined; `None` reads every chunk.
fn pieces_for(source: &Source, dump: &Dump, request: &Request) -> Option<Vec<(u64, u64)>> {
    if !request.by_id() || !source.is_seekable() || dump.pieces.is_empty() {
        return None;
    }
    let holds = |ids: &[u64], piece: &Piece| {
        let i = ids.partition_point(|&id| id < piece.min);
        ids.get(i).is_some_and(|&id| id <= piece.max)
    };
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for piece in &dump.pieces {
        if [&request.want, &request.hash].into_iter().any(|ids| holds(ids, piece)) {
            match ranges.last_mut() {
                Some((_, end)) if *end == piece.start => *end = piece.end,
                _ => ranges.push((piece.start, piece.end)),
            }
        }
    }
    Some(ranges)
}

struct Fetcher<'a> {
    request: &'a Request,
    id_size: u32,
    want: Seeker<'a>,
    hash: Seeker<'a>,
    search: Seeker<'a>,
    raw: FastMap<u64, RawRecord>,
    hashes: Vec<(usize, [u64; 2])>,
    found: Vec<u64>,
    matched: Vec<u64>,
}

/// Sorted id list membership for mostly ascending ids (`HotSpot` writes by address): a cursor gallops
/// forward from the last hit; only an out-of-order id searches from the start.
struct Seeker<'a> {
    ids: &'a [u64],
    cursor: usize,
}

impl<'a> Seeker<'a> {
    fn new(ids: &'a [u64]) -> Seeker<'a> {
        Seeker { ids, cursor: 0 }
    }

    fn find(&mut self, id: u64) -> Option<usize> {
        let ids = self.ids;
        if ids.is_empty() {
            return None;
        }
        let start = if self.cursor == 0 || ids[self.cursor - 1] < id { self.cursor } else { 0 };
        let mut end = start + 1;
        while end < ids.len() && ids[end - 1] < id {
            end = start + (end - start) * 2;
        }
        let end = end.min(ids.len());
        let pos = start + ids[start..end].partition_point(|&x| x < id);
        self.cursor = pos;
        (pos < ids.len() && ids[pos] == id).then_some(pos)
    }
}

impl Sink for Fetcher<'_> {
    fn instance(&mut self, id: u64, class_id: u64, body: Body) -> io::Result<()> {
        let filter = self
            .request
            .filter
            .as_ref()
            .and_then(|filter| filter.classes.get(&class_id).map(|&field| (field, filter)));
        let wanted = self.want.find(id).is_some();
        if !wanted && filter.is_none() {
            return Ok(());
        }
        let data = body.bytes()?;
        let id_size = self.id_size;
        if let Some(((offset, ty), filter)) = filter {
            let value = data.get(offset as usize..).and_then(|bytes| Value::decode(ty, bytes, id_size));
            let hit = match value {
                Some(Value::Ref(0)) => filter.expect == "null",
                Some(value) => value.text() == filter.expect,
                None => false,
            };
            if hit {
                self.matched.push(id);
            }
        }
        if wanted {
            self.raw.insert(id, RawRecord { ty: Ty::Object, len: data.len() as u32, data: data.to_vec() });
        }
        Ok(())
    }

    fn object_array(&mut self, id: u64, _class_id: u64, len: u32, body: Body) -> io::Result<()> {
        if self.want.find(id).is_some() {
            let mut data = Vec::new();
            body.chunks(IO_BUFFER_SIZE, |chunk| {
                keep(&mut data, chunk);
                Ok(())
            })?;
            self.raw.insert(id, RawRecord { ty: Ty::Object, len, data });
        }
        Ok(())
    }

    fn primitive_array(&mut self, id: u64, ty: Ty, len: u32, body: Body) -> io::Result<()> {
        let wanted = self.want.find(id).is_some();
        let hashed = self.hash.find(id);
        let searched = self.search.find(id).is_some();
        if !wanted && hashed.is_none() && !searched {
            return Ok(());
        }
        let (mut hash, mut data, mut whole) = (ArrayHash::new(ty, len, &body), Vec::new(), Vec::new());
        body.chunks(IO_BUFFER_SIZE, |chunk| {
            if hashed.is_some() {
                hash.string(chunk);
                hash.content(chunk);
            }
            if wanted {
                keep(&mut data, chunk);
            }
            if searched {
                whole.extend_from_slice(chunk);
            }
            Ok(())
        })?;
        if let Some(i) = hashed {
            self.hashes.push((i, hash.finish(len)));
        }
        if searched && self.request.search.as_ref().is_some_and(|(_, needle)| needle.matches(ty, &whole)) {
            self.found.push(id);
        }
        if wanted {
            self.raw.insert(id, RawRecord { ty, len, data });
        }
        Ok(())
    }
}

/// An array's two hashes, fed its body in `IO_BUFFER_SIZE` chunks: FNV-1a over the bytes, the String hash
/// the report shows, and the grouping hash for equal arrays. Both fold in the length and are never zero.
pub struct ArrayHash {
    string: u64,
    content: u64,
}

impl ArrayHash {
    pub fn new(ty: Ty, len: u32, body: &Body) -> ArrayHash {
        let mut hash = ArrayHash { string: FNV_OFFSET_BASIS, content: GOLDEN_RATIO };
        // Without its elements, which some writers leave out, an array is only like others of the same size.
        if len > 0 && body.len() == 0 {
            let element = [ty.size(8) as u8];
            hash.string(&element);
            hash.content(&element);
        }
        hash
    }

    pub fn string(&mut self, chunk: &[u8]) {
        for &byte in chunk {
            self.string = (self.string ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
        }
    }

    pub fn content(&mut self, chunk: &[u8]) {
        self.content = mix_words(self.content, chunk);
    }

    /// The String hash and the grouping hash.
    pub fn finish(&self, len: u32) -> [u64; 2] {
        let len_bits = u64::from(len).rotate_left(u32::BITS);
        [(self.string ^ len_bits) | 1, (self.content ^ len_bits) | 1]
    }
}

/// Words hashed side by side in [`mix_words`], each lane its own chain of multiplies.
const HASH_LANES: usize = 4;

/// Groups arrays by content, eight bytes a step through a folded 128-bit multiply. The words go round
/// [`HASH_LANES`] independent lanes, folded together at the end of the chunk, so the multiplies overlap.
/// Only compared, so unlike the shown String hash it need not be FNV-1a.
fn mix_words(hash: u64, bytes: &[u8]) -> u64 {
    let mix = |x: u64| {
        let product = u128::from(x) * u128::from(GOLDEN_RATIO);
        product as u64 ^ (product >> u64::BITS) as u64
    };
    let (rounds, rest) = bytes.as_chunks::<{ HASH_LANES * 8 }>();
    let mut lanes: [u64; HASH_LANES] = std::array::from_fn(|lane| hash.rotate_left(lane as u32 * 16));
    for round in rounds {
        for (lane, &word) in lanes.iter_mut().zip(round.as_chunks::<8>().0) {
            *lane = mix(*lane ^ u64::from_le_bytes(word));
        }
    }
    let mut hash = lanes.into_iter().fold(hash, |folded, lane| mix(folded ^ lane));
    let (words, rest) = rest.as_chunks::<8>();
    for &word in words {
        hash = mix(hash ^ u64::from_le_bytes(word));
    }
    let mut tail = [0u8; 8];
    tail[..rest.len()].copy_from_slice(rest);
    mix(hash ^ u64::from_le_bytes(tail))
}

/// Keep the first `MAX_BODY_BYTES` bytes of a body.
fn keep(data: &mut Vec<u8>, chunk: &[u8]) {
    if data.len() < MAX_BODY_BYTES {
        data.extend_from_slice(&chunk[..chunk.len().min(MAX_BODY_BYTES - data.len())]);
    }
}
