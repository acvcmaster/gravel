# The `.gravel` pack format

A pack is one file holding everything the engine loads for Qwen4-35B-A3B. `gravel_model::convert` writes it,
`gravel_model::pack::Pack` reads it. Any format change bumps `PACK_VERSION` and is recorded under [History](#history).

All integers and floats are little-endian. `PAGE` is 4096 bytes.

## Layout

```
offset 0      header page
offset 4096   sections, in this order, each starting on a page boundary:
              Experts, NgramTable, NgramScale, Dense, Mtp, Vision, Dflash, Blobs, Directory
end           zero padding up to a page boundary
```

The bytes between sections are zero and belong to no section. The file's length is exactly the end of the last section,
rounded up to a page, so a truncated file is refused at open.

## Header page

| Offset | Size | Field |
|---|---|---|
| 0 | 8 | Magic, `GRAVELPK` |
| 8 | 4 | Format version: 2 for NVFP4 packs, 3 for packs of another [recipe](#recipe). Versions 1 to 3 are read |
| 12 | 4 | Section count |
| 16 | 8 | XXH64 of this page, computed with this field zeroed |
| 24 | 8 | Validation record: manifest digest |
| 32 | 8 | Validation record: NVFP4 checkpoint tensors checked |
| 40 | 8 | Validation record: `DFlash` 2 tensors checked |
| 48 | 4 | Version 3: the [recipe](#recipe)'s code. Before version 3: zero, and the recipe is NVFP4 |
| 52 | 12 | Reserved, zero |
| 64 | 32 each | Section entries, in file order |

The rest of the page is zero. A section entry is:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | Section code, from the table below |
| 4 | 4 | Reserved, zero |
| 8 | 8 | Absolute offset, a multiple of `PAGE` |
| 16 | 8 | Length in bytes, with no padding after the section's last byte |
| 24 | 8 | XXH64 of the section's bytes, seed 0 |

### Recipe

How the weights are encoded, and so which platforms run the pack (owner, 2026-12-16: a pack per platform, with no
emulation, `AGENTS.md`). The engine refuses a pack whose recipe its runtime does not run, and names the recipe it needs.
`gravel_model::recipe::Recipe`.

| Code | Name | Checkpoint | Runs on |
|---|---|---|---|
| 1 | `nvfp4` | `RadixArk/Qwen4-35B-A3B-NVFP4` (and fine-tunes in the same recipe) | NVIDIA cards; the CPU mode on Linux and Windows |
| 2 | `mlx-affine4` | `mlx-community/Qwen4-35B-A3B-4bit` at `8f55c0174eea7d6ee46ccaefdc1b59b219800209` | Apple Silicon: MLX, and the CPU mode on macOS |
| 3 | `int4-g32` | the AMD pack (a1, `docs/spec/amd.md`) | AMD cards |

The NVFP4 converter writes version 2 without the field, so its packs are byte for byte as before; every other recipe
writes version 3. Each recipe has its own manifest, so its own validation record, and the layout of the `Experts`,
`NgramTable` and `NgramScale` sections below depends on it. The named sections keep the checkpoint's tensors, whatever
their dtype, unchanged.

### Validation record

The converter refuses a checkpoint unless it matches a manifest fixed at compile time, then records what it checked.
The digest is the XXH64 over every expected tensor, in manifest order, of `name`, `0x00`, `dtype name`, `0x00`, then each
dimension as a `u64`. NVFP4 tensors come first and `DFlash` 2 tensors after them. The expected value is
`pack::MANIFEST_DIGEST`, and a unit test recomputes it from the manifest.

## Sections

| Code | Name | Content | Directory entries |
|---|---|---|---|
| 1 | `Experts` | Routed experts, fixed stride | No |
| 2 | `NgramTable` | The n-gram table, FP8 E4M3 | No |
| 3 | `NgramScale` | The table's F32 scale, 4 bytes | No |
| 4 | `Dense` | Text-decoder tensors, including the three `I64` n-gram hash buffers | Yes |
| 5 | `Mtp` | MTP tensors | Yes |
| 6 | `Vision` | Vision tensors | Yes |
| 7 | `Dflash` | `DFlash` 2 tensors | Yes |
| 8 | `Blobs` | Opaque files as `U8` tensors | Yes |
| 9 | `Directory` | The table of named tensors | No |

### `Experts`

10,240 blobs in layer-then-expert order, so expert `e` of layer `l` starts at
`section.offset + (l * 256 + e) * 1,773,568`. The stride is 433 pages. Codes and scales are the checkpoint's bytes,
unchanged.

| Offset in blob | Size | Content | Source tensor under `model.language_model.layers.L.mlp.experts.E` |
|---|---|---|---|
| 0 | 524,288 | Gate codes | `gate_proj.weight`, U8 `[512, 1024]` |
| 524,288 | 524,288 | Up codes | `up_proj.weight`, U8 `[512, 1024]` |
| 1,048,576 | 524,288 | Down codes | `down_proj.weight`, U8 `[2048, 256]` |
| 1,572,864 | 65,536 | Gate block scales | `gate_proj.weight_scale`, F8_E4M3 `[512, 128]` |
| 1,638,400 | 65,536 | Up block scales | `up_proj.weight_scale`, F8_E4M3 `[512, 128]` |
| 1,703,936 | 65,536 | Down block scales | `down_proj.weight_scale`, F8_E4M3 `[2048, 32]` |
| 1,769,472 | 4 + 4 | Gate global and input scale | `gate_proj.weight_scale_2`, `gate_proj.input_scale`, F32 scalar |
| 1,769,480 | 4 + 4 | Up global and input scale | `up_proj.weight_scale_2`, `up_proj.input_scale`, F32 scalar |
| 1,769,488 | 4 + 4 | Down global and input scale | `down_proj.weight_scale_2`, `down_proj.input_scale`, F32 scalar |
| 1,769,496 | 4,072 | Zero padding | |

All six code and block-scale parts start on a page boundary. Together they are the first 1,769,472 bytes (432 pages), so a
tier can upload them with one aligned read and skip the scalar page. Giving the scalars a page in each blob costs 40 MiB
across the model.

### `Experts` of `mlx-affine4`

The same order and count of blobs, with a stride of 1,769,472 bytes (432 pages). A blob holds the expert's slices of the
layer's `model.layers.L.mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}` (first dimension the expert), copied
unchanged: MLX's affine 4-bit with groups of 64, `value = code * scale + bias`, eight codes per little-endian `U32`, the
lowest nibble first.

| Offset in blob | Size | Content | Source slice |
|---|---|---|---|
| 0 | 524,288 | Gate codes | `gate_proj.weight`, U32 `[512, 256]` |
| 524,288 | 524,288 | Up codes | `up_proj.weight`, U32 `[512, 256]` |
| 1,048,576 | 524,288 | Down codes | `down_proj.weight`, U32 `[2048, 64]` |
| 1,572,864 | 32,768 | Gate scales | `gate_proj.scales`, BF16 `[512, 32]` |
| 1,605,632 | 32,768 | Up scales | `up_proj.scales`, BF16 `[512, 32]` |
| 1,638,400 | 32,768 | Down scales | `down_proj.scales`, BF16 `[2048, 8]` |
| 1,671,168 | 32,768 | Gate biases | `gate_proj.biases`, BF16 `[512, 32]` |
| 1,703,936 | 32,768 | Up biases | `up_proj.biases`, BF16 `[512, 32]` |
| 1,736,704 | 32,768 | Down biases | `down_proj.biases`, BF16 `[2048, 8]` |

### `NgramTable` and `NgramScale` of `mlx-affine4`

The checkpoint stores the table as 16 tensors, one per head, `model.layers.1.ple.ple_embedding.ngram_embedding.H.{weight,
scales,biases}` with `NGRAM_HEAD_SIZES[H]` rows, quantized like the experts (U32 `[rows, 16]`, BF16 `[rows, 2]` twice).
The pack concatenates the heads in order, which gives each row the index that the head offsets of `geometry` give it,
then 498 zero rows up to `NGRAM_ROWS` (160,003,584), the padding that the NVFP4 table's last shard has. A row is 72 bytes:
64 bytes of codes, the two scales, the two biases. 56 rows fill a page, followed by 64 zero bytes, so no row straddles a
page; the section ends after its last row. Row `r` is at `section.offset + (r / 56) * 4096 + (r % 56) * 72`.
`NgramScale` holds the F32 1.0: the checkpoint has no separate scale.

The `Mtp` and `Dflash` sections are empty (the checkpoint has neither); `Vision` holds its BF16 vision tower, and `Blobs`
its `README.md`, `chat_template.jinja`, `config.json`, `generation_config.json`, `merges.txt`, `tokenizer.json`,
`tokenizer_config.json`, `vocab.json` and `preprocessor_config.json`, and `gravel/model.json`.

### `NgramTable` and `NgramScale`

The 128 checkpoint shards `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`, each
`[1250028, 128]`, concatenated in shard order: 160,003,584 rows of 128 bytes, 20,480,458,752 bytes in total. Row `r` is at
`section.offset + r * 128`. The section starts on a page and 128 divides 4096, so 32 rows fit each page and no row straddles
one.

The scale, `...ngram_embedding.weight_scale`, has shape `[1]` in the checkpoint and is stored as its own 4-byte section so
the table section contains rows and nothing else.

### Named sections

Each tensor starts on a page boundary, with zero padding between tensors that counts toward the section's length and
checksum. Tensors keep the checkpoint's name, dtype, shape and bytes. Names are unique within a section, not across
sections: `DFlash` 2 uses names such as `norm.weight`.

`Blobs` holds files by their path relative to the checkpoint, as `U8 [length]`. They are never executed. Files from the
`DFlash` 2 checkpoint get the prefix `dflash2/`. The list is `QWEN_BLOBS` and `DFLASH_BLOBS` in `convert.rs`: licences,
configuration, `tiktoken.model`, tokenizer and chat files. READMEs and upstream tests are left out.

The last blob, from version 2 on, is `gravel/model.json`, written by the converter and not copied from a checkpoint: a JSON object
`{"id": ..., "owned_by": ...}` with the model's name (`gravel_model::identity`). `gravel convert --model-id ID --owned-by NAME`
sets it, `qwen4-35b-a3b` and `Qwen` by default. The id has 1 to 64 bytes of lowercase ASCII letters, digits, `-`, `.` and `_`,
and the owner 1 to 64 bytes without control characters. The APIs report the id and owner, unless `gravel serve --model-name`
replaces the id. `Pack::open` refuses a pack of version 2 without this blob or with a name it would refuse, and gives a pack of
version 1, which has none, the default name.

### `Directory`

```
u32 entry count
entries, packed with no alignment:
  u32 section code
  u32 dtype code
  u32 rank
  u32 name length
  u64 offset from the start of the section, a multiple of PAGE
  u64 length in bytes
  u64 dimension, repeated rank times
  name, UTF-8, not terminated
```

Dtype codes are positions in `Dtype::ALL`: 0 `BOOL`, 1 `U8`, 2 `I8`, 3 `U16`, 4 `I16`, 5 `U32`, 6 `I32`, 7 `U64`, 8 `I64`,
9 `F8_E4M3`, 10 `F16`, 11 `BF16`, 12 `F32`, 13 `F64`.

## Checksums

Sections use XXH64, seed 0, computed while writing, so conversion reads each source byte once and the checksum needs no
second pass.

- **Not the bottleneck:** verifying the whole 47.7 GB pack, reading and hashing, took 9.2 to 9.8 s in two runs, against 40 to
  44 s to convert it. These are single runs with the files largely in the page cache, not a benchmark of the hash.
- **64 bits:** sections reach 20 GB, where a 32-bit CRC's 1 in 4 billion miss rate is a weaker guarantee.
- **No dependency:** it is about 100 lines of safe Rust in `pack.rs`, written from the public specification and tested
  against published vectors.

It detects corruption, not tampering. A pack is as trustworthy as the disk it sits on.

## What is checked when

| When | Checks |
|---|---|
| `convert::validate`, and `convert` before creating any file | Every expected tensor by name, dtype and shape, with none extra; total n-gram rows; values of the n-gram multipliers, head sizes, head offsets and scale; both `config.json` files against the constants; presence of every opaque file |
| `Pack::open` | Magic, version 1 or 2, header checksum, validation record, one of each section, alignment and order, file size, expert and n-gram section sizes, directory checksum and every directory entry |
| `Pack::verify` | Every section's checksum. This reads the whole file |
| `Pack::scan_values`, `convert::scan_checkpoint`, and `convert` while copying | Every expert block scale, expert scalar and n-gram value, as described under [Value rules](#value-rules). This reads about 23 GB |

`Pack::open` does not read tensor data, so it stays fast. Run `Pack::verify` to detect corruption in the data itself. A
checksum only says the bytes have not changed since they were written, so `Pack::scan_values` is the check on what they
mean.

`convert::validate` stays header-only and takes well under a second, so `convert::scan_checkpoint` is a separate call.

Validation takes its expected values from `gravel_model::geometry` and explicit tables in `convert.rs`, never from the
checkpoint. The checkpoint's `config.json` files are only compared against those constants. Beyond headers and `config.json`,
it reads four small tensors, whose values define the n-gram hash: the three `I64` buffers and the scale.

The converter writes to `<output>.partial`, flushes, and renames only on success. It removes the partial file on failure and
refuses an output that already exists, both at the start and when renaming.

- **Space:** before writing, it works out the exact size of the pack and refuses if the filesystem has less available to an
  unprivileged user. The blocks of a partial file left by an interrupted conversion count as available. The space is not
  reserved, so a disk that fills up later still fails the conversion, which then removes the partial file.
- **Concurrent conversions:** it holds an exclusive lock on the partial file until it is renamed or removed, and a second
  conversion to the same output is refused. The lock ends with the process, so a partial file left by an interrupted
  conversion is overwritten.

## Value rules

The same E4M3 bit pattern is read two ways, so the rules differ by section.

| Values | Format | Refused |
|---|---|---|
| Expert block scales | Unsigned UE4M3. The tensor core ignores the sign bit and reads `0x7f` as NaN | `0x7f` and every byte from `0x80` up. `0x00` to `0x7e` are accepted |
| Expert `weight_scale_2` and `input_scale` | F32 | NaN, infinities, zero and negative values |
| N-gram values | Signed FP8 E4M3. Negative values are legitimate | The NaN codes `0x7f` and `0xff` |
| N-gram scale | F32 | NaN, infinities, zero and negative values |

The converter scans these as it copies and refuses the conversion after the expert and n-gram sections if it finds any,
naming each location and value up to the problem cap, and leaves no output. Rust decodes block scales with
`nvfp4::decode_ue4m3`, which returns `None` for a refused byte, and n-gram values with `nvfp4::decode_e4m3`.

These rules added no format change: the bytes on disk, `PACK_VERSION` and `MANIFEST_DIGEST` are unchanged. The validation record
describes the header-level manifest only and does not say a value scan ran, so a pack written before these rules exists
with the same record. Run `Pack::scan_values` to check any pack.

## History

| Version | Change |
|---|---|
| 1 | First format |
| 2 | The blob `gravel/model.json` names the model, so that a fine-tune of the same shape can be told apart. Everything else is as in version 1 |
| 3 | The header's recipe at offset 48, and the layouts of `mlx-affine4` (2026-12-16). NVFP4 packs stay version 2 |
