#!/usr/bin/env python3
"""Runs the official image path on CPU and stores what `gravel_model::vision` and the kernels are checked against.

    tools/golden/.venv/bin/python -I tools/golden/vision.py

Writes tests/golden/vision/: the test images, `expected/` and `tiny-text/`. Everything comes from formulas, so a run repeats it byte
for byte, apart from the JPEG and WebP files, which depend on Pillow's encoders. See tools/golden/README.md.
"""

import json
import pathlib

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as tvF
from transformers import AutoConfig, DynamicCache, Qwen2VLImageProcessor
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeModel,
    Qwen4MoeTextRotaryEmbedding,
    Qwen4MoeVisionModel,
)

REPO = pathlib.Path(__file__).resolve().parents[2]
CHECKPOINT = REPO / "models/Qwen4-35B-A3B-NVFP4"
OUT = REPO / "tests/golden/vision"
KEEP = 4  # One token in this many is stored.
TOWER = ("small.png", "tall.png", "alpha.png", "photo.jpg")  # The images that run through the tower.


def pattern(height: int, width: int) -> np.ndarray:
    """Gradients, a disc and stripes, uint8 [height, width, 3]. The Rust tests have the same formula."""
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    red = (x * 255) // max(width - 1, 1)
    green = (y * 255) // max(height - 1, 1)
    blue = ((x // 7 + y // 5) % 2) * 200 + (x * y) % 56
    inside = (2 * x - width) ** 2 + (2 * y - height) ** 2 < (min(height, width) * 3 // 4) ** 2
    image = np.stack([np.where(inside, 255 - red, red), green, blue], axis=-1)
    return image.astype(np.uint8)


def fnv(data: bytes) -> int:
    """FNV-1a, 64 bits."""
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def signed(value: int) -> int:
    """The same 64 bits as an i64."""
    return value - (1 << 64) if value >= 1 << 63 else value


def write_images() -> dict[str, Image.Image]:
    """Writes the test images and returns them as Pillow reads them back."""
    for directory in ("expected", "tiny-text"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    alpha = np.dstack([pattern(200, 210), (np.mgrid[0:200, 0:210][1] * 255 // 209).astype(np.uint8)])
    grey = pattern(260, 300)
    files = {
        "small.png": Image.fromarray(pattern(24, 40)),
        "wide.png": Image.fromarray(pattern(90, 620)),
        "tall.png": Image.fromarray(pattern(420, 170)),
        "alpha.png": Image.fromarray(alpha),
        "grey.png": Image.fromarray(grey[..., 1] // 2 + grey[..., 2] // 2),
        "photo.jpg": Image.fromarray(pattern(240, 320)),
        "lossless.webp": Image.fromarray(pattern(96, 128)),
        "indexed.gif": Image.fromarray(pattern(64, 80)).quantize(16),
    }
    for name, image in files.items():
        options = {"photo.jpg": {"quality": 92}, "lossless.webp": {"lossless": True}}.get(name, {})
        image.save(OUT / name, **options)

    # Orientation 6: the viewer turns it 90 degrees clockwise.
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(pattern(48, 80)).save(OUT / "turned.jpg", quality=95, exif=exif)
    return {name: Image.open(OUT / name) for name in files}


def load_tower(dtype: torch.dtype) -> Qwen4MoeVisionModel:
    """The official tower with the checkpoint's weights."""
    config = AutoConfig.from_pretrained(CHECKPOINT).vision_config
    with torch.device("meta"):
        tower = Qwen4MoeVisionModel(config)
    index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    names = [name for name in index if name.startswith(prefix)]
    weights = {}
    for file in {index[name] for name in names}:
        with safe_open(CHECKPOINT / file, "pt") as shard:
            for name in names:
                if index[name] == file:
                    weights[name.removeprefix(prefix)] = shard.get_tensor(name).to(dtype)
    missing, unexpected = tower.load_state_dict(weights, assign=True, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    # Not part of the checkpoint: computed by the module, and FP32 in any case, as after `from_pretrained`.
    tower.rotary_emb = type(tower.rotary_emb)(config)
    assert tower.rotary_emb.inv_freq.dtype == torch.float32
    return tower.eval()


def worst_and_typical(got: torch.Tensor, want: torch.Tensor) -> tuple[float, float]:
    """The largest and the median relative error of a token's row."""
    got, want = got.float(), want.float()
    errors = (got - want).norm(dim=-1) / want.norm(dim=-1)
    return errors.max().item(), errors.median().item()


def positions(expected: dict[str, torch.Tensor]) -> None:
    """The three positions of every token of a prompt with two images of different shapes."""

    class Holder:
        """What the method needs of the model."""

        config = AutoConfig.from_pretrained(CHECKPOINT)
        get_vision_position_ids = Qwen4MoeModel.get_vision_position_ids

    grids = torch.tensor([[1, 4, 6], [1, 10, 2]])
    pads = [int(grid.prod()) // 4 for grid in grids]
    kinds = [0] * 5 + [1] * pads[0] + [0] * 3 + [1] * pads[1] + [0] * 4
    ids = torch.tensor([[Holder.config.image_token_id if kind else 7 for kind in kinds]])
    found, deltas = Qwen4MoeModel.get_rope_index(Holder(), ids, torch.tensor([kinds]), image_grid_thw=grids)
    expected["positions.grids"] = grids
    expected["positions.tokens"] = ids[0]
    expected["positions.expected"] = found[:, 0].T.contiguous()
    expected["positions.delta"] = deltas[0]


def rotations(expected: dict[str, torch.Tensor]) -> None:
    """The text model's cosines and sines at positions whose three parts differ."""
    config = AutoConfig.from_pretrained(CHECKPOINT).text_config
    where = torch.tensor([[0, 0, 0], [7, 7, 7], [5, 9, 13], [1000, 1003, 1060], [30000, 30001, 30127]])
    cosines, sines = Qwen4MoeTextRotaryEmbedding(config)(torch.zeros(1, dtype=torch.float32), where.T[:, None])
    expected["rotations.positions"] = where
    expected["rotations.cosines"] = cosines[0, :, :32].contiguous()
    expected["rotations.sines"] = sines[0, :, :32].contiguous()


def text_with_images() -> None:
    """Runs the tiny text model of tests/golden/tiny-f32 over a prompt with the rows of two images."""
    directory = REPO / "tests/golden/tiny-f32"
    config = Qwen4MoeTextConfig.from_pretrained(directory, attn_implementation="eager")
    model = Qwen4MoeForCausalLM(config).eval()
    with safe_open(directory / "model.safetensors", "pt") as file:
        weights = {name.replace("model.language_model.", "model."): file.get_tensor(name) for name in file.keys()}
    model.load_state_dict(weights)
    pad, generator = 50, torch.Generator().manual_seed(20261211)
    # Merged grids of 2x3 and 4x2 tokens. The first ends in the middle of an indexer group.
    layout = [(6, None), (6, (2, 3)), (3, None), (8, (4, 2)), (13, None)]
    tokens, places, images, position = [], [], [], 0
    for count, grid in layout:
        if grid is None:
            tokens += torch.randint(0, 100, (count,), generator=generator).tolist()
            places += [[position + i] * 3 for i in range(count)]
            position += count
            continue

        images.append([len(tokens), *grid])
        tokens += [pad] * count
        places += [[position, position + row, position + column] for row in range(grid[0]) for column in range(grid[1])]
        position += max(grid)
    rows = torch.randn((sum(count for count, grid in layout if grid), config.hidden_size), generator=generator)
    embedded = model.model.embed_tokens(torch.tensor(tokens)).detach().clone()
    embedded[torch.tensor(tokens) == pad] = rows
    cache, logits = DynamicCache(config=config), []
    with torch.no_grad():
        for index, token in enumerate(tokens):
            out = model(
                inputs_embeds=embedded[None, index : index + 1],
                ple_input_ids=torch.tensor([[token]]),
                position_ids=torch.tensor(places[index])[:, None, None],
                cache=cache,
                use_cache=True,
            )
            cache = out.cache
            logits.append(out.logits[0, 0].clone())
    stored = {
        "tokens": torch.tensor(tokens),
        "images": torch.tensor(images),
        "positions": torch.tensor(places),
        "rows": rows,
        "logits": torch.stack(logits),
    }
    save_file(stored, OUT / "tiny-text/model.safetensors")


def main() -> None:
    """Writes everything and prints how far the official BF16 run is from the official FP32 run."""
    torch.set_num_threads(4)
    images = write_images()
    processor = Qwen2VLImageProcessor.from_pretrained(CHECKPOINT)
    expected: dict[str, torch.Tensor] = {}
    report = {}

    for height, width, to in ((500, 400, (128, 96)), (37, 61, (256, 448)), (300, 260, (288, 256)), (64, 200, (64, 96))):
        source = torch.from_numpy(pattern(height, width)).permute(2, 0, 1)
        resized = tvF.resize(source, list(to), interpolation=InterpolationMode.BICUBIC, antialias=True)
        data = resized.permute(1, 2, 0).contiguous().numpy().tobytes()
        expected[f"resize.{height}x{width}.{to[0]}x{to[1]}"] = torch.tensor([signed(fnv(data))])

    exact, rounded, eager = load_tower(torch.float32), load_tower(torch.bfloat16), load_tower(torch.bfloat16)
    eager.set_attn_implementation("eager")
    for name, image in images.items():
        features = processor(images=[image], return_tensors="pt")
        patches, grid = features["pixel_values"], features["image_grid_thw"]
        levels = (patches.double() * 127.5 + 127.5).round().to(torch.uint8)
        assert torch.equal((levels.float() - 127.5) / 127.5, patches), "patches are not the normalized 8-bit values"
        expected[f"{name}.grid"] = grid[0]
        # The two times of a patch are equal, so one is enough.
        once = levels.view(-1, 3, 2, 256)[:, :, 0].contiguous()
        expected[f"{name}.patches"] = torch.tensor([signed(fnv(once.numpy().tobytes()))])
        if name == "photo.jpg":
            # Decoders differ here, so values are stored and not only their hash.
            expected[f"{name}.levels"] = once

        if name not in TOWER:
            continue

        with torch.no_grad():
            want = exact(patches, grid_thw=grid).pooler_output
            errors = [
                worst_and_typical(tower(patches.to(torch.bfloat16), grid_thw=grid).pooler_output, want)
                for tower in (rounded, eager)
            ]
        report[name] = {"tokens": len(want), "bf16_sdpa": errors[0], "bf16_eager": errors[1]}
        expected[f"{name}.bf16_error"] = torch.tensor(errors)
        expected[f"{name}.embeddings"] = want[::KEEP].contiguous()
        if name == "photo.jpg":
            pixels = np.array(image.convert("RGB")).astype(np.int64)
            draws = []
            for seed in range(8):
                noise = np.random.default_rng(seed).choice([-1, 0, 1], p=[0.2, 0.6, 0.2], size=pixels.shape)
                noisy = Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
                values = processor(images=[noisy], return_tensors="pt")["pixel_values"]
                with torch.no_grad():
                    draws.append(worst_and_typical(exact(values, grid_thw=grid).pooler_output, want))
            report["noise"] = draws
            expected[f"{name}.noise_error"] = torch.tensor(draws).max(dim=0).values

    positions(expected)
    rotations(expected)
    text_with_images()
    save_file(expected, OUT / "expected/model.safetensors")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
