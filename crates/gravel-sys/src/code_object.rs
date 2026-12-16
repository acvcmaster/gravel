//! Reads the kernel table of an AMD GPU code object: each kernel's name and the size of its explicit parameters.
//!
//! HIP has no `cuFuncGetParamInfo`, yet [`crate::cuda::Stream::launch`] checks a parameter struct's size against the
//! compiled kernel's. The size is in the code object's metadata: an ELF note of type `NT_AMDGPU_METADATA` (32), owner
//! `AMDGPU`, whose body is a `MessagePack` map. Its key `amdhsa.kernels` is an array of maps, each with `.name` and `.args`,
//! an array of maps with `.size` and `.value_kind`; the kernel's own parameters are the arguments whose kind is not one
//! of the `hidden_*` ones the compiler adds. See `docs/spec/amd.md`.

use std::collections::HashMap;

/// The ELF note type of AMD GPU metadata.
const NT_AMDGPU_METADATA: u32 = 32;
/// The ELF section type of notes.
const SHT_NOTE: u32 = 7;

/// A value of the subset of `MessagePack` that code object metadata uses.
#[derive(Debug, PartialEq)]
enum Value<'a> {
    /// `nil`, `true` or `false`, which nothing here reads.
    Other,
    /// A non-negative integer.
    Unsigned(u64),
    /// A negative integer.
    Signed(i64),
    /// A string.
    Text(&'a str),
    /// An array.
    Array(Vec<Value<'a>>),
    /// A map, in the order written.
    Map(Vec<(Value<'a>, Value<'a>)>),
}

/// A cursor over `MessagePack` bytes.
struct Reader<'a> {
    /// The bytes.
    bytes: &'a [u8],
    /// The position of the next byte.
    at: usize,
}

impl<'a> Reader<'a> {
    /// Takes the next `count` bytes.
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let slice = self.bytes.get(self.at..self.at.checked_add(count)?)?;
        self.at += count;
        Some(slice)
    }

    /// Reads a big-endian unsigned integer of `width` bytes.
    fn unsigned(&mut self, width: usize) -> Option<u64> {
        Some(
            self.take(width)?
                .iter()
                .fold(0u64, |value, byte| value << 8 | u64::from(*byte)),
        )
    }

    /// Reads a length of `width` bytes.
    fn length(&mut self, width: usize) -> Option<usize> {
        usize::try_from(self.unsigned(width)?).ok()
    }

    /// Reads a string of `length` bytes.
    fn text(&mut self, length: usize) -> Option<Value<'a>> {
        std::str::from_utf8(self.take(length)?)
            .ok()
            .map(Value::Text)
    }

    /// Reads `count` values as an array.
    fn array(&mut self, (count, depth): (usize, u32)) -> Option<Value<'a>> {
        (0..count)
            .map(|_| self.value(depth + 1))
            .collect::<Option<Vec<_>>>()
            .map(Value::Array)
    }

    /// Reads `count` pairs as a map.
    fn map(&mut self, (count, depth): (usize, u32)) -> Option<Value<'a>> {
        (0..count)
            .map(|_| Some((self.value(depth + 1)?, self.value(depth + 1)?)))
            .collect::<Option<Vec<_>>>()
            .map(Value::Map)
    }

    /// Skips `length` bytes of binary or extension data.
    fn skip(&mut self, length: usize) -> Option<Value<'a>> {
        self.take(length).map(|_| Value::Other)
    }

    /// Reads one value, refusing nesting deeper than any metadata has.
    fn value(&mut self, depth: u32) -> Option<Value<'a>> {
        if depth > 16 {
            return None;
        }

        let marker = *self.take(1)?.first()?;
        match marker {
            0x00..=0x7f => Some(Value::Unsigned(u64::from(marker))),
            0x80..=0x8f => self.map((usize::from(marker & 0x0f), depth)),
            0x90..=0x9f => self.array((usize::from(marker & 0x0f), depth)),
            0xa0..=0xbf => self.text(usize::from(marker & 0x1f)),
            0xc0 | 0xc2 | 0xc3 => Some(Value::Other),
            0xc4 => {
                let length = self.length(1)?;
                self.skip(length)
            }
            0xc5 => {
                let length = self.length(2)?;
                self.skip(length)
            }
            0xc6 => {
                let length = self.length(4)?;
                self.skip(length)
            }
            0xca => self.skip(4),
            0xcb => self.skip(8),
            0xcc => self.unsigned(1).map(Value::Unsigned),
            0xcd => self.unsigned(2).map(Value::Unsigned),
            0xce => self.unsigned(4).map(Value::Unsigned),
            0xcf => self.unsigned(8).map(Value::Unsigned),
            0xd0 => self.signed(1),
            0xd1 => self.signed(2),
            0xd2 => self.signed(4),
            0xd3 => self.signed(8),
            0xd9 => {
                let length = self.length(1)?;
                self.text(length)
            }
            0xda => {
                let length = self.length(2)?;
                self.text(length)
            }
            0xdb => {
                let length = self.length(4)?;
                self.text(length)
            }
            0xdc => {
                let count = self.length(2)?;
                self.array((count, depth))
            }
            0xdd => {
                let count = self.length(4)?;
                self.array((count, depth))
            }
            0xde => {
                let count = self.length(2)?;
                self.map((count, depth))
            }
            0xdf => {
                let count = self.length(4)?;
                self.map((count, depth))
            }
            0xe0..=0xff => Some(Value::Signed(i64::from(marker.cast_signed()))),
            _ => None,
        }
    }

    /// Reads a big-endian signed integer of `width` bytes.
    fn signed(&mut self, width: usize) -> Option<Value<'a>> {
        let raw = self.unsigned(width)?;
        let shift = 64 - 8 * u32::try_from(width).ok()?;
        Some(Value::Signed(((raw << shift).cast_signed()) >> shift))
    }
}

impl<'a> Value<'a> {
    /// The value of `key` in a map.
    fn get(&self, key: &str) -> Option<&Value<'a>> {
        let Value::Map(pairs) = self else {
            return None;
        };

        pairs
            .iter()
            .find(|(name, _)| *name == Value::Text(key))
            .map(|(_, value)| value)
    }

    /// The text of a string.
    fn text(&self) -> Option<&'a str> {
        match self {
            Value::Text(text) => Some(text),
            _ => None,
        }
    }

    /// The value of an unsigned integer.
    fn unsigned(&self) -> Option<u64> {
        match self {
            Value::Unsigned(value) => Some(*value),
            _ => None,
        }
    }
}

/// Reads a little-endian unsigned integer of `width` bytes at `offset`.
fn field((image, offset, width): (&[u8], usize, usize)) -> Option<u64> {
    let bytes = image.get(offset..offset.checked_add(width)?)?;
    Some(
        bytes
            .iter()
            .rev()
            .fold(0u64, |value, byte| value << 8 | u64::from(*byte)),
    )
}

/// Reads a little-endian field as a `usize`.
fn place((image, offset, width): (&[u8], usize, usize)) -> Option<usize> {
    usize::try_from(field((image, offset, width))?).ok()
}

/// The size of an ELF64 file from its header: the end of its section table, which comes last in a linked code object.
#[must_use]
pub fn elf_size(header: &[u8]) -> Option<usize> {
    if !header.starts_with(b"\x7fELF\x02\x01") {
        return None;
    }

    let table = place((header, 40, 8))?;
    let entry = place((header, 58, 2))?;
    let entries = place((header, 60, 2))?;
    table.checked_add(entry.checked_mul(entries)?)
}

/// The bodies of the `AMDGPU` metadata notes of an ELF64 image.
fn metadata_notes(image: &[u8]) -> Option<Vec<&[u8]>> {
    let table = place((image, 40, 8))?;
    let entry = place((image, 58, 2))?;
    let entries = place((image, 60, 2))?;
    let mut found = Vec::new();
    for index in 0..entries {
        let section = table.checked_add(index.checked_mul(entry)?)?;
        if field((image, section + 4, 4))? != u64::from(SHT_NOTE) {
            continue;
        }

        let start = place((image, section + 24, 8))?;
        let size = place((image, section + 32, 8))?;
        let notes = image.get(start..start.checked_add(size)?)?;
        let mut at = 0;
        while at + 12 <= notes.len() {
            let name_size = place((notes, at, 4))?;
            let body_size = place((notes, at + 4, 4))?;
            let kind = field((notes, at + 8, 4))?;
            let name_at = at + 12;
            let body_at = name_at + name_size.next_multiple_of(4);
            let name = notes.get(name_at..name_at + name_size)?;
            let body = notes.get(body_at..body_at.checked_add(body_size)?)?;
            if kind == u64::from(NT_AMDGPU_METADATA) && name == b"AMDGPU\0" {
                found.push(body);
            }

            at = body_at + body_size.next_multiple_of(4);
        }
    }

    Some(found)
}

/// The size in bytes of the explicit parameters of every kernel of a code object, by kernel name: the end of the last
/// argument that is not one the compiler adds (`hidden_*`). `None` if the image is not a code object with readable
/// metadata.
#[must_use]
pub fn parameter_sizes(image: &[u8]) -> Option<HashMap<String, usize>> {
    let mut sizes = HashMap::new();
    for body in metadata_notes(image)? {
        let root = Reader { bytes: body, at: 0 }.value(0)?;
        let Some(Value::Array(kernels)) = root.get("amdhsa.kernels") else {
            continue;
        };

        for kernel in kernels {
            let name = kernel.get(".name")?.text()?;
            let explicit = match kernel.get(".args") {
                Some(Value::Array(arguments)) => arguments
                    .iter()
                    .filter(|argument| {
                        !argument
                            .get(".value_kind")
                            .and_then(Value::text)
                            .is_some_and(|kind| kind.starts_with("hidden_"))
                    })
                    .map(|argument| {
                        Some(
                            argument.get(".offset")?.unsigned()?
                                + argument.get(".size")?.unsigned()?,
                        )
                    })
                    .try_fold(0u64, |end, argument| Some(end.max(argument?)))?,
                _ => 0,
            };
            sizes.insert(name.to_owned(), usize::try_from(explicit).ok()?);
        }
    }

    Some(sizes)
}

#[cfg(test)]
mod tests {
    use super::{Reader, Value, elf_size, parameter_sizes};

    /// Writes a `MessagePack` string.
    fn text(out: &mut Vec<u8>, value: &str) {
        let length = u8::try_from(value.len()).unwrap();
        if length < 32 {
            out.push(0xa0 | length);
        } else {
            out.push(0xd9);
            out.push(length);
        }

        out.extend_from_slice(value.as_bytes());
    }

    /// The metadata of two kernels: one with a 48-byte struct and hidden arguments, one without arguments.
    fn metadata() -> Vec<u8> {
        let mut out = vec![0x82];
        text(&mut out, "amdhsa.version");
        out.extend_from_slice(&[0x92, 0x01, 0x02]);
        text(&mut out, "amdhsa.kernels");
        out.push(0x92);
        out.push(0x82);
        text(&mut out, ".name");
        text(&mut out, "moe_down");
        text(&mut out, ".args");
        out.push(0x92);
        out.push(0x83);
        text(&mut out, ".offset");
        out.push(0x00);
        text(&mut out, ".size");
        out.push(0x30);
        text(&mut out, ".value_kind");
        text(&mut out, "by_value");
        out.push(0x83);
        text(&mut out, ".offset");
        out.push(0x30);
        text(&mut out, ".size");
        out.extend_from_slice(&[0xcd, 0x01, 0x00]);
        text(&mut out, ".value_kind");
        text(&mut out, "hidden_block_count_x");
        out.push(0x81);
        text(&mut out, ".name");
        text(&mut out, "noop");
        out
    }

    /// A minimal ELF64 image whose only section is a note section holding `body` as `AMDGPU` metadata.
    fn image(body: &[u8]) -> Vec<u8> {
        let mut notes = Vec::new();
        notes.extend_from_slice(&7u32.to_le_bytes());
        notes.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
        notes.extend_from_slice(&32u32.to_le_bytes());
        notes.extend_from_slice(b"AMDGPU\0\0");
        notes.extend_from_slice(body);
        while notes.len() % 4 != 0 {
            notes.push(0);
        }

        let mut out = vec![0u8; 64];
        out[..6].copy_from_slice(b"\x7fELF\x02\x01");
        let notes_at = out.len();
        out.extend_from_slice(&notes);
        let table = out.len();
        out[40..48].copy_from_slice(&(table as u64).to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes());
        out[60..62].copy_from_slice(&1u16.to_le_bytes());
        let mut section = vec![0u8; 64];
        section[4..8].copy_from_slice(&7u32.to_le_bytes());
        section[24..32].copy_from_slice(&(notes_at as u64).to_le_bytes());
        section[32..40].copy_from_slice(&(notes.len() as u64).to_le_bytes());
        out.extend_from_slice(&section);
        out
    }

    mod parameter_sizes {
        use super::{image, metadata, parameter_sizes};

        #[test]
        fn counts_the_explicit_arguments_and_not_the_hidden_ones() {
            let sizes = parameter_sizes(&image(&metadata())).unwrap();
            assert_eq!(sizes.get("moe_down"), Some(&48));
            assert_eq!(sizes.get("noop"), Some(&0));
            assert_eq!(sizes.len(), 2);
        }

        #[test]
        fn refuses_cut_metadata() {
            let body = metadata();
            assert_eq!(parameter_sizes(&image(&body[..body.len() - 3])), None);
        }

        #[test]
        fn finds_nothing_in_an_image_without_metadata() {
            assert_eq!(parameter_sizes(&image(&[])).map(|sizes| sizes.len()), None);
        }
    }

    mod elf_size {
        use super::{elf_size, image};

        #[test]
        fn ends_at_the_section_table() {
            let bytes = image(&[0x80]);
            assert_eq!(elf_size(&bytes), Some(bytes.len()));
            assert_eq!(
                elf_size(b"not an elf file at all, no header here......................"),
                None
            );
        }
    }

    mod value {
        use super::{Reader, Value};

        #[test]
        fn reads_signed_and_wide_integers() {
            let bytes = [0xd1, 0xff, 0x00, 0xff, 0xcf, 0, 0, 0, 1, 0, 0, 0, 0];
            let mut reader = Reader {
                bytes: &bytes,
                at: 0,
            };
            assert_eq!(reader.value(0), Some(Value::Signed(-256)));
            assert_eq!(reader.value(0), Some(Value::Signed(-1)));
            assert_eq!(reader.value(0), Some(Value::Unsigned(1 << 32)));
        }
    }
}
