"""Replay MONAI issue #9224 on a deterministic synthetic segmentation."""

from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


CASE_ID = "monai-9224"
MONAI_VERSION = "1.6.1"
EXPECTED_SHAPE = [1, 72, 72, 72]
PREVIEW_NAME = "mask-before-after.png"


def run_probe(output_dir: Path) -> dict:
    """Replay the reported failure and verify the per-label override."""

    import monai
    import torch
    from monai.data import MetaTensor
    from monai.transforms import Compose, Rotated, Spacingd, SpatialPadd

    if monai.__version__ != MONAI_VERSION:
        raise RuntimeError(
            f"The issue replay requires MONAI {MONAI_VERSION}. "
            f"Found {monai.__version__}."
        )

    label = torch.zeros((1, 64, 64, 64), dtype=torch.float32)
    label[:, 16:48, 16:48, 16:48] = 1.0
    fixture_hash = hashlib.sha256(label.numpy().tobytes()).hexdigest()

    def resample(overrides: dict | None = None) -> Tensor:
        pipeline = Compose(
            [
                Spacingd("label", pixdim=1.3, mode="nearest"),
                Rotated("label", angle=(0.0, 0.0, 0.4), mode="nearest", keep_size=True),
                SpatialPadd("label", spatial_size=72),
            ],
            lazy=True,
            overrides=overrides,
        )
        image = MetaTensor(label.clone(), affine=torch.eye(4))
        return pipeline({"label": image})["label"].as_tensor()

    before_mask = resample()
    candidate_override = {"label": {"mode": "nearest"}}
    after_mask = resample(candidate_override)

    before = _observe_mask(before_mask)
    after = _observe_mask(after_mask)
    checks = {
        "original_has_fractional_voxels": before["fractional_voxels"] > 0,
        "candidate_has_only_binary_voxels": after["non_binary_voxels"] == 0,
        "candidate_preserves_both_classes": after["class_values"] == [0, 1],
        "candidate_has_expected_shape": after["shape"] == EXPECTED_SHAPE,
    }

    preview = None
    if before["shape"] == after["shape"] == EXPECTED_SHAPE:
        write_mask_preview(output_dir / PREVIEW_NAME, before_mask, after_mask)
        preview = PREVIEW_NAME

    return {
        "case_id": CASE_ID,
        "monai_version": str(monai.__version__),
        "torch_version": str(torch.__version__),
        "fixture_sha256": fixture_hash,
        "candidate_override": candidate_override,
        "before": before,
        "after": after,
        "checks": checks,
        "verified": all(checks.values()),
        "preview": preview,
    }


def _observe_mask(mask: Tensor) -> dict:
    background = mask == 0
    foreground = mask == 1
    class_values = [
        value
        for value, present in ((0, background), (1, foreground))
        if present.any().item()
    ]
    return {
        "shape": list(mask.shape),
        "fractional_voxels": ((mask > 0) & (mask < 1)).sum().item(),
        "non_binary_voxels": (~(background | foreground)).sum().item(),
        "unique_value_count": mask.unique().numel(),
        "class_values": class_values,
    }


def write_mask_preview(path: Path, before: Tensor, after: Tensor) -> None:
    """Write mid-slices side by side, with non-binary voxels in red."""

    def pixels(mask: Tensor) -> list[list[float]]:
        return mask[0, :, :, mask.shape[-1] // 2].tolist()

    def color(value: float) -> bytes:
        if value == 0:
            return bytes((15, 23, 42))
        if value == 1:
            return bytes((241, 245, 249))
        return bytes((239, 68, 68))

    panels = zip(pixels(before), pixels(after), strict=True)
    gap = bytes((100, 116, 139)) * 3
    rows = [
        b"".join(map(color, left)) + gap + b"".join(map(color, right))
        for left, right in panels
    ]

    def chunk(kind: bytes, data: bytes) -> bytes:
        payload = kind + data
        return (
            struct.pack(">I", len(data))
            + payload
            + struct.pack(">I", zlib.crc32(payload))
        )

    header = struct.pack(">IIBBBBB", before.shape[2] * 2 + 3, len(rows), 8, 2, 0, 0, 0)
    scanlines = b"".join(b"\x00" + row for row in rows)
    with path.open("xb") as file:
        file.write(b"\x89PNG\r\n\x1a\n")
        file.write(chunk(b"IHDR", header))
        file.write(chunk(b"IDAT", zlib.compress(scanlines)))
        file.write(chunk(b"IEND", b""))
