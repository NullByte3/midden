//! Strings as text: which array backs a `java.lang.String`, decoding it from
//! fetched bytes, previews safe for a terminal line, and `--find` needles.

use super::blocks::Shape;
use super::detail::{Fetched, RawRecord};
use super::dump::{Dump, Kind};
use super::hprof::Ty;

pub fn string_array(dump: &Dump, string: u32) -> Option<u32> {
    let array = dump.objects.field(string, dump.value_label)?;
    (dump.objects.kind(array as usize) == Kind::PrimitiveArray).then_some(array)
}

/// Every String with its backing array, by id.
pub fn strings(dump: &Dump) -> Vec<(u32, u32)> {
    let is_string = |shape: &Shape| shape.class == dump.string_class;
    let parts = dump.objects.each_of(is_string, Vec::new, |strings, _, string| {
        strings.extend(string_array(dump, string).map(|array| (string, array)));
    });
    let mut strings = parts.concat();
    // Already so where the file has the objects by id.
    if strings.last().is_some_and(|&(string, _)| !dump.objects.is_ordered(string)) {
        strings.sort_by(|a, b| dump.objects.order(a.0, b.0));
    }
    strings
}

/// The ids to fetch so String `string` can be shown.
pub fn string_ids(dump: &Dump, string: u32, want: &mut Vec<u64>) {
    want.push(dump.objects.id(string as usize));
    if let Some(array) = string_array(dump, string) {
        want.push(dump.objects.id(array as usize));
    }
}

/// Decode a String: JDK 9+ has a `byte[]` and a `coder` (0 latin-1, 1 utf-16), older JDKs a `char[]`.
pub fn string_text(dump: &Dump, fetched: &Fetched, string: u32) -> Option<String> {
    let backing = string_array(dump, string)?;
    let array = fetched.raw.get(&dump.objects.id(backing as usize))?;
    let coder = fetched.raw.get(&dump.objects.id(string as usize)).and_then(|raw| {
        let (offset, _) = dump
            .field_offset(dump.objects.class(string as usize), "coder")
            .filter(|&(_, ty)| ty == Ty::Byte)?;
        raw.data.get(offset as usize).copied()
    });
    let text = decode(array, array.ty == Ty::Char || coder == Some(1));
    Some(if (array.data.len() as u32) < array.len * array.ty.size(8).max(1) { text + "…" } else { text })
}

fn decode(array: &RawRecord, utf16: bool) -> String {
    if utf16 {
        let units: Vec<u16> =
            array.data.as_chunks::<2>().0.iter().map(|unit| u16::from_be_bytes(*unit)).collect();
        String::from_utf16_lossy(&units)
    } else {
        array.data.iter().map(|&byte| char::from(byte)).collect()
    }
}

/// A char[] or byte[] shown as text, for the inspector.
pub fn text_of_array(raw: &RawRecord, max: usize) -> Option<String> {
    match raw.ty {
        Ty::Char | Ty::Byte => Some(preview(&decode(raw, raw.ty == Ty::Char), max)),
        _ => None,
    }
}

/// A string made safe and short for one line.
pub fn preview(text: &str, max: usize) -> String {
    let mut out = String::with_capacity(max + 4);
    for (i, c) in text.chars().enumerate() {
        if i >= max {
            out.push('…');
            break;
        }
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push('�'),
            c => out.push(c),
        }
    }
    out
}

/// Text to look for inside string arrays, in both encodings a String uses.
pub struct Needle {
    latin: Vec<u8>,
    utf16: Vec<u8>,
}

impl Needle {
    pub fn new(text: &str) -> Needle {
        let latin = text.chars().map(|c| if (c as u32) < 256 { c as u32 as u8 } else { b'?' }).collect();
        let utf16 = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
        Needle { latin, utf16 }
    }

    /// ASCII case-insensitive containment in an array's bytes.
    pub fn matches(&self, ty: Ty, data: &[u8]) -> bool {
        match ty {
            Ty::Byte => contains(data, &self.latin, 1) || contains(data, &self.utf16, 2),
            Ty::Char => contains(data, &self.utf16, 2),
            _ => false,
        }
    }
}

/// Substring search, ASCII letters in either case; `unit` is the code unit width so utf-16 stays aligned.
fn contains(haystack: &[u8], needle: &[u8], unit: usize) -> bool {
    let Some(last) = haystack.len().checked_sub(needle.len()) else { return false };
    (0..=last)
        .step_by(unit)
        .any(|i| haystack[i..i + needle.len()].iter().zip(needle).all(|(a, b)| a.eq_ignore_ascii_case(b)))
}
