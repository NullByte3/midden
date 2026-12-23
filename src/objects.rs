//! Every object of the dump by index: the blocks with their references, and the ids behind the indices.
//! Objects whose ids ascend through the file are numbered in that order; class objects come last.

use std::cmp::{Ordering, Reverse};
use std::io;

use super::blocks::{Block, Edges, GONE, Shape, Shapes};
use super::cache::{Reader, Writer};
use super::dump::{FastMap, Kind};
use super::ids::{IdMap, IdMaps, Ids};
use super::parallel;
use super::sizes::Sizing;

/// Objects by class: how many, and their shallow bytes.
pub type ByClass = FastMap<u32, (u64, u64)>;

/// Add one tally to another.
pub fn add_up(sums: &mut ByClass, part: ByClass) {
    for (class, (count, bytes)) in part {
        let sums = sums.entry(class).or_default();
        *sums = (sums.0 + count, sums.1 + bytes);
    }
}

/// One heap object, but for its id. `len` is the elements of an array, zero for anything else.
#[derive(Clone, Copy, Debug)]
pub struct Object {
    pub class: u32,
    pub len: u32,
    pub shallow: u32,
    pub kind: Kind,
}

/// Finds the object of an id.
#[derive(Default)]
struct Directory {
    /// Blocks with ascending ids that no other block's fall between: lowest and highest id, and the block.
    ranges: Vec<(u64, u64, u32)>,
    /// Other blocks with ascending ids, each looked into when an id is within its range.
    spanning: Vec<(u64, u64, u32)>,
    /// The objects of all other blocks, by id.
    rest: Vec<(u64, u32)>,
}

impl Directory {
    fn find_in_rest(&self, id: u64) -> Option<u32> {
        self.rest.binary_search_by_key(&id, |&(id, _)| id).ok().map(|at| self.rest[at].1)
    }
}

/// Finds objects by id without looking into their blocks, as long as those have maps.
#[derive(Clone, Copy)]
pub struct Finder<'o> {
    directory: &'o Directory,
    maps: &'o [IdMaps],
    map_of: &'o [Option<(usize, IdMap)>],
    firsts: &'o [u32],
}

impl Finder<'_> {
    /// The object with this id.
    #[inline]
    pub fn lookup(&self, id: u64) -> Option<u32> {
        self.find_in_blocks(id, None, |_| None).or_else(|| self.directory.find_in_rest(id))
    }

    /// The object with this id in a block with ascending ids, but for the one at `except`. `unmapped` finds
    /// the place in a block without a map.
    #[inline]
    fn find_in_blocks(
        &self,
        id: u64,
        except: Option<u32>,
        unmapped: impl Fn(usize) -> Option<u32>,
    ) -> Option<u32> {
        let look_into = |&(lowest, highest, block): &(u64, u64, u32)| {
            if id < lowest || id > highest || Some(block) == except {
                return None;
            }
            let at = block as usize;
            let place = match self.map_of.get(at) {
                Some(&Some((run, map))) => self.maps[run].find(map, id),
                _ => unmapped(at),
            };
            Some(self.firsts[at] + place?)
        };
        let Directory { ranges, spanning, .. } = self.directory;
        let at = ranges.partition_point(|&(lowest, ..)| lowest <= id);
        ranges[..at].last().and_then(look_into).or_else(|| spanning.iter().find_map(look_into))
    }
}

/// More blocks than this are not worth looking into one by one: their objects are listed.
const MAX_SPANNING: usize = 32;

/// Objects per entry of the table that finds an object's block.
const STRETCH: usize = 1 << 12;

pub struct Objects {
    blocks: Vec<Block>,
    ids: Vec<Ids>,
    /// Quicker to look ids up in than `ids`, while there is much of that to do: the maps of the blocks, by
    /// the run of the file they were read in, and which one is each block's.
    maps: Vec<IdMaps>,
    map_of: Vec<Option<(usize, IdMap)>>,
    shapes: Shapes,
    directory: Directory,
    /// The first object of each block, and the block of every [`STRETCH`]th object.
    firsts: Vec<u32>,
    stretches: Vec<u32>,
    count: usize,
    /// Below this index, objects are numbered by ascending id.
    ordered: u32,
    /// Arrays whose shallow size is at the limit of four bytes.
    oversized: Vec<u32>,
}

/// A block as it was read, with its ids and their map.
pub struct Part {
    pub block: Block,
    pub ids: Ids,
    pub map: Option<(usize, IdMap)>,
}

/// Times the usual work of a block that make it a heavy one.
const HEAVY: usize = 2;

impl Objects {
    /// Number the blocks' objects: those with ascending ids first, by id. Also returns which part each block
    /// was. The class objects' blocks come from [`Objects::push_class_block`].
    pub fn new(parts: Vec<Part>, maps: Vec<IdMaps>, shapes: Shapes) -> (Objects, Vec<usize>) {
        let (mut ordered, mut others) = (Vec::new(), Vec::new());
        for (number, part) in parts.into_iter().enumerate() {
            match part.ids.range(&part.block, &shapes) {
                Some((lowest, highest)) => ordered.push((lowest, highest, number, part)),
                None => others.push((number, part)),
            }
        }
        // As many blocks as possible that no other's ids fall between: always the next one to end. A block
        // with objects from all over the heap gives way to the ones it spans.
        ordered.sort_by_key(|&(_, highest, ..)| highest);
        let mut end = None;
        let (ordered, spanning): (Vec<_>, Vec<_>) =
            ordered.into_iter().partition(|&(lowest, highest, ..)| {
                let apart = end.is_none_or(|end| lowest > end);
                if apart {
                    end = Some(highest);
                }
                apart
            });
        let listed = others.len() + spanning.len() > MAX_SPANNING;
        others.extend(spanning.into_iter().map(|(_, _, number, part)| (number, part)));
        others.sort_by_key(|&(number, _)| number);
        let mut order = Vec::with_capacity(ordered.len() + others.len());
        let mut objects = Objects {
            blocks: Vec::with_capacity(ordered.len() + others.len()),
            ids: Vec::with_capacity(ordered.len() + others.len()),
            maps,
            map_of: Vec::with_capacity(ordered.len() + others.len()),
            shapes,
            directory: Directory::default(),
            firsts: Vec::new(),
            stretches: Vec::new(),
            count: 0,
            ordered: 0,
            oversized: Vec::new(),
        };
        for (lowest, highest, number, part) in ordered {
            order.push(number);
            objects.directory.ranges.push((lowest, highest, objects.blocks.len() as u32));
            objects.push(part);
        }
        objects.ordered = objects.count as u32;
        for (number, part) in others {
            order.push(number);
            objects.push_apart(part, listed);
        }
        objects.directory.rest.sort_unstable();
        (objects, order)
    }

    /// Add a block that others may share ids or their range with.
    fn push_apart(&mut self, part: Part, listed: bool) {
        if let Some((lowest, highest)) = part.ids.range(&part.block, &self.shapes).filter(|_| !listed) {
            self.directory.spanning.push((lowest, highest, self.blocks.len() as u32));
        } else {
            let mut object = self.count as u32;
            part.ids.each(&part.block, &self.shapes, |id| {
                self.directory.rest.push((id, object));
                object += 1;
            });
        }
        self.push(part);
    }

    fn push(&mut self, part: Part) {
        let Part { mut block, ids, map } = part;
        block.first = self.count as u32;
        self.firsts.push(block.first);
        self.count += block.len();
        while self.stretches.len() * STRETCH < self.count {
            self.stretches.push(self.blocks.len() as u32);
        }
        self.blocks.push(block);
        self.ids.push(ids);
        self.map_of.push(map);
    }

    /// Ids that more than one object has, ascending.
    pub fn repeated(&self) -> Vec<u64> {
        let rest = &self.directory.rest;
        let mut repeated: Vec<u64> =
            rest.windows(2).filter(|pair| pair[0].0 == pair[1].0).map(|pair| pair[0].0).collect();
        repeated.extend(rest.iter().map(|&(id, _)| id).filter(|&id| self.find_in_blocks(id, None).is_some()));
        let spanning = parallel::items(&self.directory.spanning, |&(.., block)| {
            let (at, mut repeated) = (block as usize, Vec::new());
            self.ids[at].each(&self.blocks[at], &self.shapes, |id| {
                if self.find_in_blocks(id, Some(block)).is_some() {
                    repeated.push(id);
                }
            });
            repeated
        });
        repeated.extend(spanning.into_iter().flatten());
        repeated.sort_unstable();
        repeated.dedup();
        repeated
    }

    /// Add a block of class objects, whose ids ascend and belong to no other object, with the maps it uses.
    pub fn push_class_block(&mut self, mut part: Part, maps: IdMaps) {
        part.map = part.map.map(|(_, map)| (self.maps.len(), map));
        self.push_apart(part, false);
        self.maps.push(maps);
    }

    /// The blocks to fill in, what finds the objects to fill in, and the shapes. Not after the maps are gone.
    pub fn resolver(&mut self) -> (&mut [Block], Finder<'_>, &Shapes) {
        let Objects { blocks, maps, map_of, directory, firsts, shapes, .. } = self;
        (blocks, Finder { directory, maps, map_of, firsts }, shapes)
    }

    /// Drop the maps: from here on few ids are looked up.
    pub fn drop_maps(&mut self) {
        self.maps = Vec::new();
        self.map_of = Vec::new();
    }

    pub fn shapes(&self) -> &Shapes {
        &self.shapes
    }

    pub fn shapes_mut(&mut self) -> &mut Shapes {
        &mut self.shapes
    }

    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The block holding `object`, by position.
    #[inline]
    pub fn block_of(&self, object: u32) -> usize {
        let mut at = self.stretches[object as usize / STRETCH] as usize;
        while self.firsts.get(at + 1).is_some_and(|&next| next <= object) {
            at += 1;
        }
        at
    }

    /// Look something up for each far target of a block, by its block and place: `touch` starts fetching what
    /// `value` reads, some targets ahead of it. `gone` is for those the dump does not contain.
    pub fn look_up_far<T: Copy>(
        &self,
        far: &[u32],
        gone: T,
        touch: impl Fn(usize, u32),
        value: impl Fn(usize, u32) -> T,
        out: &mut Vec<T>,
    ) {
        const BATCH: usize = 32;
        let mut found = [(0, 0); BATCH];
        for some in far.chunks(BATCH) {
            for (found, &object) in found.iter_mut().zip(some).filter(|(_, object)| **object != GONE) {
                let at = self.block_of(object);
                *found = (at, object - self.firsts[at]);
                touch(found.0, found.1);
            }
            let known = some.iter().zip(&found);
            out.extend(
                known.map(|(&object, &(at, place))| if object == GONE { gone } else { value(at, place) }),
            );
        }
    }

    #[inline]
    fn at(&self, object: u32) -> (&Block, u32) {
        let at = self.block_of(object);
        (&self.blocks[at], object - self.firsts[at])
    }

    pub fn id(&self, object: usize) -> u64 {
        let at = self.block_of(object as u32);
        self.ids[at].id(&self.blocks[at], &self.shapes, object as u32 - self.firsts[at])
    }

    /// The object with this id in a block with ascending ids, but for the one at `except`.
    fn find_in_blocks(&self, id: u64, except: Option<u32>) -> Option<u32> {
        self.finder().find_in_blocks(id, except, |at| self.ids[at].find(&self.blocks[at], &self.shapes, id))
    }

    fn finder(&self) -> Finder<'_> {
        Finder { directory: &self.directory, maps: &self.maps, map_of: &self.map_of, firsts: &self.firsts }
    }

    /// The index of the object with this id.
    pub fn lookup(&self, id: u64) -> Option<u32> {
        self.find_in_blocks(id, None).or_else(|| self.directory.find_in_rest(id))
    }

    /// Objects in the order of their ids.
    pub fn order(&self, a: u32, b: u32) -> Ordering {
        if a.max(b) < self.ordered { a.cmp(&b) } else { self.id(a as usize).cmp(&self.id(b as usize)) }
    }

    /// The number of an object's shape, unless it is written out.
    #[inline]
    pub fn shape_id(&self, object: u32) -> Option<u32> {
        let (block, place) = self.at(object);
        block.shape_id(place)
    }

    pub fn class(&self, object: usize) -> u32 {
        let (block, place) = self.at(object as u32);
        block.shape(&self.shapes, place).class
    }

    pub fn kind(&self, object: usize) -> Kind {
        let (block, place) = self.at(object as u32);
        block.shape(&self.shapes, place).kind
    }

    pub fn shallow(&self, object: usize) -> u32 {
        let (block, place) = self.at(object as u32);
        block.shallow(&self.shapes, place)
    }

    pub fn shallow_range(&self, start: usize, end: usize) -> impl Iterator<Item = u32> + '_ {
        (start..end).map(|object| self.shallow(object))
    }

    /// Everything about one object.
    pub fn get(&self, object: usize) -> Object {
        let (block, place) = self.at(object as u32);
        let (shape, len) = block.object(&self.shapes, place);
        let shallow = self.shapes.shallow(shape, len);
        Object { class: shape.class, len, shallow, kind: shape.kind }
    }

    /// An object's references, as `(object, label)` in slot order.
    pub fn edges(&self, object: u32) -> Edges<'_> {
        let (block, place) = self.at(object);
        block.edges(&self.shapes, place)
    }

    /// The object `object`'s reference labelled `label` points at.
    pub fn field(&self, object: u32, label: u32) -> Option<u32> {
        self.field_before(object, label, None)
    }

    /// [`Objects::field`] among the slots before any labelled `until`.
    pub fn field_before(&self, object: u32, label: u32, until: Option<u32>) -> Option<u32> {
        let (block, place) = self.at(object);
        block.field(&self.shapes, place, label, until)
    }

    /// How many references an object has.
    pub fn degree(&self, object: u32) -> usize {
        let (block, place) = self.at(object);
        block.degree(&self.shapes, place)
    }

    /// The label of the first reference from `from` to `to`.
    pub fn label_of(&self, from: u32, to: u32) -> Option<u32> {
        self.labels_of(from, &[to])[0]
    }

    /// The label of the first reference from `from` to each of `to`, which has none twice.
    pub fn labels_of(&self, from: u32, to: &[u32]) -> Vec<Option<u32>> {
        let mut slots: FastMap<u32, usize> =
            to.iter().enumerate().map(|(slot, &object)| (object, slot)).collect();
        let mut labels = vec![None; to.len()];
        for (target, label) in self.edges(from) {
            if slots.is_empty() {
                break;
            }
            if let Some(slot) = slots.remove(&target) {
                labels[slot] = Some(label);
            }
        }
        labels
    }

    /// The places of the blocks in the order for workers to take them in: first those with far more to do than
    /// others, so that no worker is left with one at the end.
    pub fn places(&self) -> Vec<usize> {
        let work = |at: usize| self.blocks[at].len() + self.blocks[at].edge_count() as usize;
        let count = self.blocks.len();
        let usual = (0..count).map(work).sum::<usize>() / count.max(1);
        let (mut heavy, others): (Vec<usize>, Vec<usize>) =
            (0..count).partition(|&at| work(at) > usual * HEAVY);
        heavy.sort_by_key(|&at| Reverse(work(at)));
        heavy.extend(others);
        heavy
    }

    /// Run `work` over the blocks on the workers, a result each, in order. Every worker makes one `scratch`
    /// and keeps it from block to block.
    pub fn each_block<S, T: Send>(
        &self,
        scratch: impl Fn() -> S + Sync,
        work: impl Fn(&mut S, usize, &Block) -> T + Sync,
    ) -> Vec<T> {
        let work = |scratch: &mut S, &at: &usize| (at, work(scratch, at, &self.blocks[at]));
        let mut results = parallel::items_with(&self.places(), scratch, work);
        results.sort_unstable_by_key(|&(at, _)| at);
        results.into_iter().map(|(_, result)| result).collect()
    }

    /// The tallies of all blocks as one. Every worker adds up those of the blocks it gets.
    pub fn tally_blocks<S: Send>(
        &self,
        scratch: impl Fn() -> S + Sync,
        tally: impl Fn(&mut S, usize, &Block) -> ByClass + Sync,
    ) -> ByClass {
        let start = || (scratch(), ByClass::default());
        let parts = parallel::fold(&self.places(), start, |(scratch, sums), &at| {
            add_up(sums, tally(scratch, at, &self.blocks[at]));
        });
        let mut parts = parts.into_iter().map(|(_, sums)| sums);
        let mut all = parts.next().unwrap_or_default();
        parts.for_each(|part| add_up(&mut all, part));
        all
    }

    /// Look for the arrays at the size limit, for [`Objects::oversized`].
    pub fn find_oversized(&mut self) {
        let shapes = &self.shapes;
        let some = self.blocks.iter().filter(|block| block.has_long_arrays()).map(|block| {
            let mut long = Vec::new();
            block.each_object(shapes, |place, shape, len| {
                if len > 0 && shapes.shallow(shape, len) == u32::MAX {
                    long.push(block.first + place);
                }
            });
            long
        });
        self.oversized = some.flatten().collect();
    }

    pub fn oversized(&self) -> &[u32] {
        &self.oversized
    }

    /// Visit the objects of the shapes `wanted` accepts on the workers: a result per block, in order. `visit`
    /// gets it, the block's position, and the object.
    pub fn each_of<T: Send>(
        &self,
        wanted: impl Fn(&Shape) -> bool + Sync,
        start: impl Fn() -> T + Sync,
        visit: impl Fn(&mut T, usize, u32) + Sync,
    ) -> Vec<T> {
        self.each_block(
            || (),
            |(), at, block| {
                let mut out = start();
                block.places_of(&self.shapes, &wanted, |place| visit(&mut out, at, block.first + place));
                out
            },
        )
    }

    /// Whether every object but a class object is numbered by id.
    pub fn is_ordered(&self, object: u32) -> bool {
        object < self.ordered
    }

    pub fn write(&self, out: &mut Writer) -> io::Result<()> {
        self.shapes.write(out)?;
        out.number(self.blocks.len() as u64)?;
        for (block, ids) in self.blocks.iter().zip(&self.ids) {
            block.write(out)?;
            ids.write(out)?;
        }
        let Directory { ranges, spanning, rest } = &self.directory;
        for blocks in [ranges, spanning] {
            out.rows(blocks.iter().map(|&(lowest, highest, block)| [lowest, highest, u64::from(block)]))?;
        }
        out.rows(rest.iter().map(|&(id, object)| [id, u64::from(object)]))?;
        out.list(&self.firsts)?;
        out.list(&self.stretches)?;
        out.number(self.count as u64)?;
        out.number(u64::from(self.ordered))?;
        out.list(&self.oversized)
    }

    pub fn read(input: &mut Reader, sizing: Sizing) -> io::Result<Objects> {
        let shapes = Shapes::read(input, sizing)?;
        let (mut blocks, mut ids) = (Vec::new(), Vec::new());
        for _ in 0..input.number()? {
            blocks.push(Block::read(input)?);
            ids.push(Ids::read(input)?);
        }
        let mut read_ranges = || {
            let ranges =
                input.rows()?.into_iter().map(|[lowest, highest, block]| (lowest, highest, block as u32));
            io::Result::Ok(ranges.collect())
        };
        let (ranges, spanning) = (read_ranges()?, read_ranges()?);
        let rest = input.rows()?.into_iter().map(|[id, object]| (id, object as u32)).collect();
        Ok(Objects {
            blocks,
            ids,
            maps: Vec::new(),
            map_of: Vec::new(),
            shapes,
            directory: Directory { ranges, spanning, rest },
            firsts: input.list()?,
            stretches: input.list()?,
            count: input.number()? as usize,
            ordered: input.number()? as u32,
            oversized: input.list()?,
        })
    }
}
