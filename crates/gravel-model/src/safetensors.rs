//! A streaming reader for safetensors checkpoints that never loads tensor bytes on its own.
//!
//! Opening a checkpoint reads the headers only: the index, one header per shard, and nothing else.
//! Each header is validated against its file's size, so a truncated shard fails at open. Bytes move
//! only when asked for, through positioned reads into a buffer owned by the caller.
//!
//! This module also holds the crate's [`Error`].

use gravel_metrics::units;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The file name of a checkpoint's shard index.
const INDEX_FILE: &str = "model.safetensors.index.json";
/// The file name of an unsharded checkpoint.
const SINGLE_FILE: &str = "model.safetensors";
/// Bytes of the little-endian header length that starts a safetensors file.
const HEADER_PREFIX: u64 = 8;
/// The largest header accepted. The largest real shard header is under 4 MiB.
const MAX_HEADER: u64 = 256 * 1024 * 1024;
/// The header key that holds free-form metadata rather than a tensor.
const METADATA_KEY: &str = "__metadata__";

/// The crate's error type, shared by the checkpoint reader, the pack and the converter.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file operation failed.
    #[error("I/O error on {}: {source}", path.display())]
    Io {
        /// The file involved.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// A checkpoint file is malformed or inconsistent.
    #[error("invalid checkpoint file {}: {reason}", path.display())]
    Checkpoint {
        /// The file involved.
        path: PathBuf,
        /// What is wrong with it.
        reason: String,
    },
    /// The directory holds neither a shard index nor a single checkpoint file.
    #[error("no {INDEX_FILE} or {SINGLE_FILE} in {}", .0.display())]
    NoCheckpoint(PathBuf),
    /// A tensor name is not in the checkpoint.
    #[error("tensor not found: {0}")]
    TensorNotFound(String),
    /// A read does not fit the tensor it targets.
    #[error("read of {name}: {requested} bytes at offset {offset}, but the tensor has {available}")]
    ReadRange {
        /// The tensor.
        name: String,
        /// The offset within the tensor.
        offset: usize,
        /// The bytes requested.
        requested: usize,
        /// The tensor's size in bytes.
        available: usize,
    },
    /// A checkpoint or pack does not match what the model requires.
    #[error(
        "validation failed with {total} problem(s), showing {}:\n{}",
        .problems.len(),
        .problems.join("\n")
    )]
    Validation {
        /// How many problems were found.
        total: usize,
        /// The first problems, each naming the tensor, what was expected and what was found.
        problems: Vec<String>,
    },
    /// A pack file is malformed, corrupt or from another format version.
    #[error("invalid pack file {}: {reason}", path.display())]
    Pack {
        /// The file involved.
        path: PathBuf,
        /// What is wrong with it.
        reason: String,
    },
    /// The converter refuses to replace an existing pack.
    #[error("output already exists: {}", .0.display())]
    OutputExists(PathBuf),
    /// Another conversion is writing the same output.
    #[error("another conversion to the same output is running: it is writing {}", .0.display())]
    ConversionRunning(PathBuf),
    /// The output's filesystem has no room for the pack.
    #[error(
        "not enough disk space for {}: the pack needs {}, but its filesystem has {} available ({} free and {} in the \
         partial file of an interrupted conversion), {} short",
        path.display(),
        units::bytes(*needed),
        units::bytes(free.saturating_add(*reclaimable)),
        units::bytes(*free),
        units::bytes(*reclaimable),
        units::bytes(needed.saturating_sub(free.saturating_add(*reclaimable)))
    )]
    NoSpace {
        /// The pack to create.
        path: PathBuf,
        /// The size of the pack in bytes.
        needed: u64,
        /// The bytes an unprivileged user can still write.
        free: u64,
        /// The bytes that overwriting an old partial file frees.
        reclaimable: u64,
    },
}

/// A tensor element type, as named in safetensors headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// `BOOL`.
    Bool,
    /// `U8`, which also holds packed NVFP4 codes.
    U8,
    /// `I8`.
    I8,
    /// `U16`.
    U16,
    /// `I16`.
    I16,
    /// `U32`.
    U32,
    /// `I32`.
    I32,
    /// `U64`.
    U64,
    /// `I64`.
    I64,
    /// `F8_E4M3`.
    F8E4M3,
    /// `F16`.
    F16,
    /// `BF16`.
    Bf16,
    /// `F32`.
    F32,
    /// `F64`.
    F64,
}

impl Dtype {
    /// Every element type, in the order of their stable pack codes.
    pub const ALL: [Self; 14] = [
        Self::Bool,
        Self::U8,
        Self::I8,
        Self::U16,
        Self::I16,
        Self::U32,
        Self::I32,
        Self::U64,
        Self::I64,
        Self::F8E4M3,
        Self::F16,
        Self::Bf16,
        Self::F32,
        Self::F64,
    ];

    /// Parses a safetensors dtype name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|dtype| dtype.name() == name)
    }

    /// The safetensors name of this type.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F8E4M3 => "F8_E4M3",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
        }
    }

    /// Bytes per element.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

/// Where a tensor is and what it holds, from its shard's header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// The element type.
    pub dtype: Dtype,
    /// The shape; empty for a scalar.
    pub shape: Vec<usize>,
    /// The size in bytes.
    pub byte_len: usize,
    /// The index of the shard holding the tensor.
    shard: usize,
    /// The absolute offset of the tensor's first byte in its shard.
    file_offset: u64,
}

/// One open shard.
#[derive(Debug)]
struct Shard {
    /// The shard's path, for error messages.
    path: PathBuf,
    /// The open file.
    file: File,
}

/// A checkpoint's tensor directory, across all its shards.
#[derive(Debug)]
pub struct SafetensorsIndex {
    /// The open shards.
    shards: Vec<Shard>,
    /// Every tensor by name, in byte order of the names.
    tensors: BTreeMap<String, TensorInfo>,
}

impl SafetensorsIndex {
    /// Opens the checkpoint in `dir`: `model.safetensors.index.json` if present, otherwise
    /// `model.safetensors`.
    ///
    /// # Errors
    ///
    /// Fails if a file is missing, unreadable or truncated, if a header is malformed or does not
    /// match its file's size, or if the index and the shard headers disagree on any tensor.
    pub fn open(dir: &Path) -> Result<Self, Error> {
        let index_path = dir.join(INDEX_FILE);
        if index_path.is_file() {
            return Self::open_sharded(dir, &index_path);
        }

        let single = dir.join(SINGLE_FILE);
        if !single.is_file() {
            return Err(Error::NoCheckpoint(dir.to_path_buf()));
        }

        let mut index = Self {
            shards: Vec::new(),
            tensors: BTreeMap::new(),
        };
        index.add_shard(single)?;
        Ok(index)
    }

    /// Opens a sharded checkpoint and cross-checks its index against the shard headers.
    fn open_sharded(dir: &Path, index_path: &Path) -> Result<Self, Error> {
        let weight_map = read_weight_map(index_path)?;
        let mut index = Self {
            shards: Vec::new(),
            tensors: BTreeMap::new(),
        };
        let mut files: Vec<&str> = weight_map.values().map(String::as_str).collect();
        files.sort_unstable();
        files.dedup();
        let mut shard_names = Vec::with_capacity(files.len());
        for file in files {
            if Path::new(file).file_name().and_then(|name| name.to_str()) != Some(file) {
                return Err(checkpoint_error(
                    index_path,
                    format!("shard name is not a plain file name: {file}"),
                ));
            }

            index.add_shard(dir.join(file))?;
            shard_names.push(file);
        }

        if weight_map.len() != index.tensors.len() {
            let stray = index
                .tensors
                .keys()
                .find(|name| !weight_map.contains_key(*name));
            return Err(checkpoint_error(
                index_path,
                format!("a shard holds a tensor missing from the index: {stray:?}"),
            ));
        }

        for (name, file) in &weight_map {
            let info = index.tensors.get(name).ok_or_else(|| {
                checkpoint_error(
                    index_path,
                    format!("{name} is in no shard, index says {file}"),
                )
            })?;
            if shard_names[info.shard] != file {
                return Err(checkpoint_error(
                    index_path,
                    format!(
                        "{name} is in {}, index says {file}",
                        shard_names[info.shard]
                    ),
                ));
            }
        }

        Ok(index)
    }

    /// Opens a shard and adds its tensors to the directory.
    fn add_shard(&mut self, path: PathBuf) -> Result<(), Error> {
        let shard = self.shards.len();
        let (file, tensors) = read_shard_header(&path)?;
        for (name, info) in tensors {
            let info = TensorInfo { shard, ..info };
            if self.tensors.insert(name.clone(), info).is_some() {
                return Err(checkpoint_error(&path, format!("{name} is in two shards")));
            }
        }

        self.shards.push(Shard { path, file });
        Ok(())
    }

    /// Looks up a tensor.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Iterates over all tensor names in byte order, so `layers.10` comes before `layers.2`.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// The number of tensors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the checkpoint has no tensors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Reads a whole tensor into `out`, whose length must be the tensor's byte length.
    ///
    /// # Errors
    ///
    /// Fails if the tensor does not exist, `out` has the wrong size, or the read fails.
    pub fn read(&self, (name, out): (&str, &mut [u8])) -> Result<(), Error> {
        let info = self.lookup(name)?;
        if out.len() != info.byte_len {
            return Err(Error::ReadRange {
                name: name.to_owned(),
                offset: 0,
                requested: out.len(),
                available: info.byte_len,
            });
        }

        self.read_range((name, 0, out))
    }

    /// Reads `out.len()` bytes of a tensor starting at byte `offset`, for streaming large tensors.
    ///
    /// # Errors
    ///
    /// Fails if the tensor does not exist, the range is out of bounds, or the read fails.
    pub fn read_range(&self, (name, offset, out): (&str, usize, &mut [u8])) -> Result<(), Error> {
        let info = self.lookup(name)?;
        if offset
            .checked_add(out.len())
            .is_none_or(|end| end > info.byte_len)
        {
            return Err(Error::ReadRange {
                name: name.to_owned(),
                offset,
                requested: out.len(),
                available: info.byte_len,
            });
        }

        let shard = &self.shards[info.shard];
        shard
            .file
            .read_exact_at(out, info.file_offset + offset as u64)
            .map_err(|source| Error::Io {
                path: shard.path.clone(),
                source,
            })
    }

    /// Looks up a tensor that must exist.
    fn lookup(&self, name: &str) -> Result<&TensorInfo, Error> {
        self.tensor(name)
            .ok_or_else(|| Error::TensorNotFound(name.to_owned()))
    }
}

/// Builds a [`Error::Checkpoint`].
fn checkpoint_error(path: &Path, reason: String) -> Error {
    Error::Checkpoint {
        path: path.to_path_buf(),
        reason,
    }
}

/// Builds the adapter from [`std::io::Error`] to [`Error::Io`] for a path.
pub(crate) fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Reads an index file's map from tensor name to shard file name.
fn read_weight_map(path: &Path) -> Result<BTreeMap<String, String>, Error> {
    let text = std::fs::read_to_string(path).map_err(io_error(path))?;
    let root: Value = serde_json::from_str(&text)
        .map_err(|error| checkpoint_error(path, format!("not valid JSON: {error}")))?;
    let map = root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| checkpoint_error(path, "no weight_map object".to_owned()))?;
    map.iter()
        .map(|(name, file)| {
            let file = file
                .as_str()
                .ok_or_else(|| checkpoint_error(path, format!("{name}: shard is not a string")))?;
            Ok((name.clone(), file.to_owned()))
        })
        .collect()
}

/// Opens a shard, validates its header against its size, and returns its tensors.
fn read_shard_header(path: &Path) -> Result<(File, Vec<(String, TensorInfo)>), Error> {
    let mut file = File::open(path).map_err(io_error(path))?;
    let file_len = file.metadata().map_err(io_error(path))?.len();
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(io_error(path))?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len > MAX_HEADER || header_len > file_len.saturating_sub(HEADER_PREFIX) {
        return Err(checkpoint_error(
            path,
            format!("header length {header_len} does not fit a file of {file_len} bytes"),
        ));
    }

    let mut header = vec![0u8; usize::try_from(header_len).unwrap_or(usize::MAX)];
    file.read_exact(&mut header).map_err(io_error(path))?;
    let root: Value = serde_json::from_slice(&header)
        .map_err(|error| checkpoint_error(path, format!("header is not valid JSON: {error}")))?;
    let entries = root
        .as_object()
        .ok_or_else(|| checkpoint_error(path, "header is not an object".to_owned()))?;
    let data_start = HEADER_PREFIX + header_len;
    let mut spans = Vec::with_capacity(entries.len());
    let mut tensors = Vec::with_capacity(entries.len());
    for (name, entry) in entries.iter().filter(|(name, _)| *name != METADATA_KEY) {
        let (info, begin) = parse_entry(entry, data_start)
            .map_err(|reason| checkpoint_error(path, format!("{name}: {reason}")))?;
        spans.push((begin, begin + info.byte_len as u64, name.as_str()));
        tensors.push((name.clone(), info));
    }

    check_coverage(path, (&mut spans, file_len - data_start))?;
    Ok((file, tensors))
}

/// Parses one tensor's header entry, returning its information and its offset in the data area.
fn parse_entry(entry: &Value, data_start: u64) -> Result<(TensorInfo, u64), String> {
    let dtype_name = entry
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| "no dtype".to_owned())?;
    let dtype = Dtype::parse(dtype_name).ok_or_else(|| format!("unknown dtype {dtype_name}"))?;
    let shape = entry
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| "no shape".to_owned())?
        .iter()
        .map(|dim| dim.as_u64().and_then(|dim| usize::try_from(dim).ok()))
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| "shape is not a list of sizes".to_owned())?;
    let offsets = entry
        .get("data_offsets")
        .and_then(Value::as_array)
        .and_then(|offsets| {
            offsets
                .iter()
                .map(Value::as_u64)
                .collect::<Option<Vec<u64>>>()
        })
        .ok_or_else(|| "data_offsets is not a list of offsets".to_owned())?;
    let &[begin, end] = offsets.as_slice() else {
        return Err("data_offsets does not have two values".to_owned());
    };
    let byte_len = shape
        .iter()
        .try_fold(dtype.size(), |product, &dim| product.checked_mul(dim))
        .ok_or_else(|| format!("shape {shape:?} overflows"))?;
    if end.checked_sub(begin) != Some(byte_len as u64) {
        return Err(format!(
            "data_offsets [{begin}, {end}] do not hold {byte_len} bytes of {dtype_name} {shape:?}"
        ));
    }

    let file_offset = data_start
        .checked_add(begin)
        .ok_or_else(|| "data_offsets overflow".to_owned())?;
    let info = TensorInfo {
        dtype,
        shape,
        byte_len,
        shard: 0,
        file_offset,
    };
    Ok((info, begin))
}

/// Checks that tensor spans cover the data area exactly, with no gap, overlap or truncation.
fn check_coverage(
    path: &Path,
    (spans, data_len): (&mut [(u64, u64, &str)], u64),
) -> Result<(), Error> {
    spans.sort_unstable();
    let mut position = 0;
    for &(begin, end, name) in spans.iter() {
        if begin != position {
            return Err(checkpoint_error(
                path,
                format!("{name} starts at {begin}, the previous tensor ends at {position}"),
            ));
        }

        position = end;
    }

    if position != data_len {
        return Err(checkpoint_error(
            path,
            format!("tensors end at {position}, the data area has {data_len} bytes"),
        ));
    }

    Ok(())
}

/// Helpers that build small checkpoints for this crate's tests.
#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};

    use serde_json::{Map, Value, json};

    /// A temporary directory removed on drop.
    pub(crate) struct TestDir(pub(crate) PathBuf);

    impl TestDir {
        /// Creates an empty directory unique to this process and label.
        pub(crate) fn new(label: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("gravel-model-{}-{label}", std::process::id()));
            drop(std::fs::remove_dir_all(&path));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            drop(std::fs::remove_dir_all(&self.0));
        }
    }

    /// A tensor to write: name, dtype name, shape, bytes.
    pub(crate) type RawTensor = (String, &'static str, Vec<usize>, Vec<u8>);

    /// Writes one safetensors file.
    pub(crate) fn write_file(path: &Path, tensors: &[RawTensor]) {
        let mut header = Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let begin = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}),
            );
        }

        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&data);
        std::fs::write(path, file).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{RawTensor, TestDir, write_file};
    use super::{Dtype, Error, SafetensorsIndex};
    use serde_json::json;

    /// A one-dimensional `U8` tensor filled with `fill`.
    fn bytes_tensor(name: &str, (len, fill): (usize, u8)) -> RawTensor {
        (name.to_owned(), "U8", vec![len], vec![fill; len])
    }

    mod open {
        use super::*;

        #[test]
        fn reads_a_single_file() {
            let dir = TestDir::new("open-single");
            let tensors = [
                ("a".to_owned(), "F32", vec![], vec![1, 2, 3, 4]),
                ("b".to_owned(), "BF16", vec![2, 3], vec![9; 12]),
            ];
            write_file(&dir.0.join("model.safetensors"), &tensors);
            let index = SafetensorsIndex::open(&dir.0).unwrap();
            assert_eq!(index.len(), 2);
            assert_eq!(index.names().collect::<Vec<_>>(), ["a", "b"]);
            let info = index.tensor("b").unwrap();
            assert_eq!(info.dtype, Dtype::Bf16);
            assert_eq!(info.shape, [2, 3]);
            assert_eq!(info.byte_len, 12);
            assert!(index.tensor("c").is_none());
        }

        #[test]
        fn reads_a_sharded_index() {
            let dir = TestDir::new("open-sharded");
            write_file(&dir.0.join("s1.safetensors"), &[bytes_tensor("a", (3, 1))]);
            write_file(&dir.0.join("s2.safetensors"), &[bytes_tensor("b", (5, 2))]);
            let map = json!({"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}});
            std::fs::write(dir.0.join("model.safetensors.index.json"), map.to_string()).unwrap();
            let index = SafetensorsIndex::open(&dir.0).unwrap();
            let mut out = [0u8; 5];
            index.read(("b", &mut out)).unwrap();
            assert_eq!(out, [2; 5]);
        }

        #[test]
        fn refuses_an_index_that_names_the_wrong_shard() {
            let dir = TestDir::new("open-wrong-shard");
            write_file(&dir.0.join("s1.safetensors"), &[bytes_tensor("a", (3, 1))]);
            write_file(&dir.0.join("s2.safetensors"), &[bytes_tensor("b", (5, 2))]);
            let map = json!({"weight_map": {"a": "s2.safetensors", "b": "s1.safetensors"}});
            std::fs::write(dir.0.join("model.safetensors.index.json"), map.to_string()).unwrap();
            let error = SafetensorsIndex::open(&dir.0).unwrap_err().to_string();
            assert!(error.contains("index says"), "{error}");
        }

        #[test]
        fn refuses_a_tensor_missing_from_the_index() {
            let dir = TestDir::new("open-stray");
            let tensors = [bytes_tensor("a", (3, 1)), bytes_tensor("stray", (1, 1))];
            write_file(&dir.0.join("s1.safetensors"), &tensors);
            let map = json!({"weight_map": {"a": "s1.safetensors"}});
            std::fs::write(dir.0.join("model.safetensors.index.json"), map.to_string()).unwrap();
            let error = SafetensorsIndex::open(&dir.0).unwrap_err().to_string();
            assert!(error.contains("stray"), "{error}");
        }

        #[test]
        fn refuses_a_shard_path_outside_the_directory() {
            let dir = TestDir::new("open-traversal");
            let map = json!({"weight_map": {"a": "../evil.safetensors"}});
            std::fs::write(dir.0.join("model.safetensors.index.json"), map.to_string()).unwrap();
            let error = SafetensorsIndex::open(&dir.0).unwrap_err().to_string();
            assert!(error.contains("plain file name"), "{error}");
        }

        #[test]
        fn refuses_a_truncated_file() {
            let dir = TestDir::new("open-truncated");
            let path = dir.0.join("model.safetensors");
            write_file(&path, &[bytes_tensor("a", (16, 1))]);
            let len = std::fs::metadata(&path).unwrap().len();
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(len - 1)
                .unwrap();
            let error = SafetensorsIndex::open(&dir.0).unwrap_err().to_string();
            assert!(error.contains("data area"), "{error}");
        }

        #[test]
        fn refuses_a_shape_that_does_not_match_its_offsets() {
            let dir = TestDir::new("open-shape");
            let bad = ("a".to_owned(), "F32", vec![2], vec![0u8; 7]);
            write_file(&dir.0.join("model.safetensors"), &[bad]);
            let error = SafetensorsIndex::open(&dir.0).unwrap_err().to_string();
            assert!(error.contains("do not hold"), "{error}");
        }

        #[test]
        fn refuses_an_unknown_dtype() {
            let dir = TestDir::new("open-dtype");
            let bad = ("a".to_owned(), "Q4", vec![1], vec![0u8; 1]);
            write_file(&dir.0.join("model.safetensors"), &[bad]);
            let error = SafetensorsIndex::open(&dir.0).unwrap_err().to_string();
            assert!(error.contains("unknown dtype Q4"), "{error}");
        }

        #[test]
        fn reports_an_empty_directory() {
            let dir = TestDir::new("open-empty");
            let error = SafetensorsIndex::open(&dir.0).unwrap_err();
            assert!(matches!(error, Error::NoCheckpoint(_)));
        }
    }

    mod read {
        use super::*;

        #[test]
        fn returns_the_tensor_bytes() {
            let dir = TestDir::new("read-bytes");
            let tensors = [bytes_tensor("a", (3, 7)), bytes_tensor("b", (2, 8))];
            write_file(&dir.0.join("model.safetensors"), &tensors);
            let index = SafetensorsIndex::open(&dir.0).unwrap();
            let mut out = [0u8; 2];
            index.read(("b", &mut out)).unwrap();
            assert_eq!(out, [8, 8]);
        }

        #[test]
        fn refuses_a_buffer_of_the_wrong_size() {
            let dir = TestDir::new("read-size");
            write_file(
                &dir.0.join("model.safetensors"),
                &[bytes_tensor("a", (3, 7))],
            );
            let index = SafetensorsIndex::open(&dir.0).unwrap();
            let error = index.read(("a", &mut [0u8; 2])).unwrap_err();
            assert!(matches!(error, Error::ReadRange { .. }));
        }

        #[test]
        fn refuses_an_unknown_tensor() {
            let dir = TestDir::new("read-unknown");
            write_file(
                &dir.0.join("model.safetensors"),
                &[bytes_tensor("a", (3, 7))],
            );
            let index = SafetensorsIndex::open(&dir.0).unwrap();
            let error = index.read(("z", &mut [0u8; 2])).unwrap_err();
            assert!(matches!(error, Error::TensorNotFound(_)));
        }
    }

    mod read_range {
        use super::*;

        #[test]
        fn returns_the_requested_slice() {
            let dir = TestDir::new("range-slice");
            let tensor = ("a".to_owned(), "U8", vec![4], vec![1, 2, 3, 4]);
            write_file(&dir.0.join("model.safetensors"), &[tensor]);
            let index = SafetensorsIndex::open(&dir.0).unwrap();
            let mut out = [0u8; 2];
            index.read_range(("a", 1, &mut out)).unwrap();
            assert_eq!(out, [2, 3]);
        }

        #[test]
        fn refuses_a_range_past_the_end() {
            let dir = TestDir::new("range-end");
            write_file(
                &dir.0.join("model.safetensors"),
                &[bytes_tensor("a", (4, 1))],
            );
            let index = SafetensorsIndex::open(&dir.0).unwrap();
            let error = index.read_range(("a", 3, &mut [0u8; 2])).unwrap_err();
            assert!(matches!(error, Error::ReadRange { .. }));
        }
    }
}
