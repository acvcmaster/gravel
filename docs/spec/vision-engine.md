# Images in the engine (M9)

How Gravel does what `vision.md` specifies. The code is `gravel_core::vision`, `gravel_kernels::vision` with `kernels/vision.cu`,
`gravel_core::backend::images`, and small parts of `gravel_core::decode`. The reference and the arithmetic are `gravel_model::vision`.

## From a request to the model

1. **On the caller's thread:** the headers of all images are read, the prompt gets its image tokens, and the context is checked. Only then are
   images decoded and resized. `count_tokens` needs the headers only.
2. **With the prompt:** the images travel in `GenerationOptions::images`, as `PromptImages`, with their places among the tokens.
3. **On the engine's thread:** an image runs through the tower when the first pass or window with one of its tokens comes, and its rows stay in RAM
   until the last one ran. A reused image never runs through the tower.
4. **Rows:** a pass and a window look embeddings up as always, pads included, and the image's rows are then written over them. A window with such
   rows runs launch by launch instead of as its captured graph, because the write has to come before the first layer.
5. **Positions:** `ImagePositions` gives the three rotary positions of a token from its index and the images alone, so going back to a
   snapshot or continuing an answer needs nothing more. Every window and pass gives the card the positions of its rows and of the 3 tokens
   before them, because an indexer group is rotated by its first token. For text they are the indexes, and the rotations are the same to the bit
   (`parity_vision`).

## Several slots and a second card

- **Each slot has its own images,** encoded rows and positions (`SequenceImages`). The tower is the only shared part, and it keeps nothing between two
  runs. A mixed window writes the positions of every segment, and the rows of several images can be in one window.
- **The positions of a mixed window** go through the same kernel as those of one sequence, with the 11 rows that a segment has room for and `NO_PLACE` in the
  unused ones. `qsa_rotations_batch` is left for windows without images in the kernel tests; the engine does not launch it any more.
- **An image that fails** takes only its own request with it: the window runs again with each segment alone.
- **The tower stops everybody.** It needs the stream and the ring, so nobody else gets a token while it runs, which is up to 25 s for the largest image. The time
  counts as part of the pass, so the others get as much before the next pass.
- **A slot drops its pixels when its request ends** (`release_images`) and keeps the identities of the images, which prefix reuse needs. Otherwise idle slots
  would hold the 512 MiB below, and everyone else would be refused.
- **A request goes to the slot that reuses the most of it,** and the images count in that: `Engine::reusable` takes them.
- **In peer mode** the second card runs experts only. Images change nothing there, and with `ReplyForm::Outputs` the bits are those of one card.

## Limits

| | |
|---|---|
| Formats | PNG, JPEG, GIF (first frame), WebP, told by their first bytes and not by the media type |
| Files that end early | Refused. The JPEG decoder would fill the rest with grey, so a JPEG also needs an end marker after its last scan |
| File | 64 MiB. The server's limit on a request, 64 MiB with base64, comes first |
| Pixels | 20,000 on a side, 50 million in all, checked from the header |
| Memory of a decoder | 256 MiB, and only one image is decoded and resized at a time |
| Images of a request | 100 |
| Pixels of all requests that run or wait | 512 MiB after resizing, about 170,000 image tokens. More are refused as overload |
| Tokens of an image | 64 to 16,384, from its size. They count towards the context like any others |
| URLs | Refused. See below |

**URLs are a question for the owner.** Fetching an address that a client names lets it reach what this machine can, such as services on its own
network. It would need TLS, limits on redirects and time, and a list of what may be reached.

**The decoder is the `image` crate** (MIT or Apache-2.0) with only these four formats. It and its decoders are written in Rust, and it handles
palettes, 16 bits, CMYK, GIF frames and EXIF orientation, which would all have to be written by hand over single decoders. It adds 21 entries to
`Cargo.lock`, all permissive. A panic in a decoder would end the server, since release builds abort; a test feeds it damaged files of
every format, which is no proof that none exists.

## The tower borrows the ring

The tower has no memory of its own on the card. It runs in the prompt path's ring of expert slots, which holds nothing between
passes, and `Space` lays it out:

| Part | Bytes |
|---|---|
| The weights of one block, replaced 27 times | 30.5 MB |
| Scratch | 19 MB |
| The rows of every patch, FP32 | 4,608 per patch |
| Keys and values of one image | 4,608 per patch |

- **Cost in expert slots: none.** The kernels are loaded after the memory plan and come out of the reserve.
- **Room:** 288 slots are 511 MB, which is about 12,500 tokens with FP32 rows. A larger image has its rows in BF16, 2,304 bytes per patch, and then
  the largest one the model takes fits. Images that fit together run together.
- **The weights stay on disk.** 0.83 GiB are read from the pack for every batch of images, normally from the page cache. Keeping them in pinned RAM would be
  faster, and the machine has none to spare.
- **Time, single runs and not a benchmark (5070, LTO off):** a request with one picture of 144 tokens took about 0.9 s, most of it the weights. The
  largest image, 16,384 tokens, took 25 s. Attention is over all patches, so it grows with the square of the pixels. Nothing else
  runs meanwhile, and a cancelled request ends only after its images.

## How close it is

Relative error of a token's row against the official FP32 run, 5070:

| Image | Gravel, typical / worst | Official BF16 run, `sdpa` | Official BF16 run, `eager` |
|---|---|---|---|
| `small.png` | 0.8% / 6% | 2.1% / 17% | 2.1% / 11% |
| `tall.png` | 1.0% / 5% | 2.8% / 17% | 3.0% / 13% |
| `alpha.png` | 1.2% / 11% | 2.4% / 38% | 2.6% / 19% |
| `photo.jpg` | 1.2% / 10% | 2.5% / 26% | 3.1% / 28% |

- **The limit of the test:** over all tokens of an image, the typical error is at most that of the official default, and the worst at most that
  of the worse of the two official runs.
- **How it came about.** The first limit was the official run's worst token among every 4th one. One image failed it. The official runs themselves
  differ by up to 2 times in their worst token, so it was replaced by the limit above, before the engine's numbers for it were known. The engine, with BF16
  rows then, failed that too, and the rows became FP32.
- **Where the error comes from:** the operands of the products are BF16. The reference with its operands rounded the same way is off by as much for
  every block.
- **Pixels:** PNG, GIF and WebP give the official patches to the bit, resizing and transparency included. JPEG decoders differ in their rounding: up to
  4 levels here, which moves the exact embeddings by 3.3% typically and 11% at worst. The limit is what one level of noise on 40% of the values
  does to the official FP32 tower in the worst of 8 draws. It replaced the tower's own limit, which the JPEG failed.

## Two images with the same tokens

`ImageId` is a hash of the resized pixels and the grid, 128 bits with a key that is random for each process. It means nothing in another process, so it must
not be stored. `PromptImages::shared_prefix` cuts a common prefix of tokens to what is really the same, and `History::start` uses it, so prefix
reuse ends before an image that differs and goes on through one that is the same. **Anything else that compares prompts by their tokens
has to do the same.**

## What drafting has to know

Read from the code of the drafting branch, not tested:

- **The target is safe.** A window of drafts takes its positions from `ImagePositions`, also past the end of the prompt, so verification uses the right ones.
  A merge must keep `places` in `ControlWords` and write it for every row of a draft window.
- **MTP rotates by position.** After an image the rotary position is behind the token count, so its cells and queries need `ImagePositions::at`. Over an image
  its input is the tower's row and not the embedding of the pad. Its code makes cell 0 any position because only differences matter; across an image the
  differences are not those of the indexes.
- **DFlash 2** has the same question for its context cells (**inferred**).
- **A window with rows of an image runs launch by launch,** not as its graph. Whatever a drafter reads between layers has to be queued there too.
- **Going back:** a drafter's state has to go back to what `Engine::resume` returns, which has compared the images. It must not compare tokens itself.
- **Until that is built,** a request with images should run without drafts, and say so. A wrong draft costs only speed, because the target decides.

## Not done

- Drafting does not know about these positions. MTP rotates by position, and DFlash 2 probably does.
- The tower cannot be interrupted or run in slices, so a large image is a pause for every slot.
- Video. A patch already has two times, and `ImagePositions` would need a time that grows.
- The detail levels of the `OpenAI` API are not applied. Every image is taken at its own size.
