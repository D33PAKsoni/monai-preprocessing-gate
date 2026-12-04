"""Replay the affine regression described in MONAI PR #9333."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .probe import MONAI_VERSION, PREVIEW_NAME, write_mask_preview

if TYPE_CHECKING:
    from monai.data import MetaTensor


CASE_ID = "affine-geometry"
FIXTURE_MANIFEST = {
    "output_grid": "analytic",
    "target_spacing_mm": (1.0, 1.0, 1.0),
    "landmark_mm": (74.4, -104.7, 51.0),
    "landmark_tolerance_mm": 1.5,
}


def run_affine_geometry(output_dir: Path) -> dict:
    """Compare the original and analytic output grids on a synthetic pair."""
    if FIXTURE_MANIFEST.get("output_grid") != "analytic":
        return {"hold_reason": "The fixture manifest does not permit the analytic output grid."}

    import monai
    import torch
    from monai.data import MetaTensor
    from monai.transforms import Spacingd

    if monai.__version__ != MONAI_VERSION:
        raise RuntimeError(
            f"The affine replay requires MONAI {MONAI_VERSION}. Found {monai.__version__}."
        )

    input_affine = torch.tensor(
        [
            [-1.2, 0.0, 0.0, 90.0],
            [0.0, 0.9, 0.0, -120.0],
            [0.0, 0.0, 1.5, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    label = torch.zeros((1, 32, 36, 28), dtype=torch.float32)
    # The cuboid is centred at voxel (13, 17, 14), the declared world landmark.
    label[:, 8:19, 13:22, 10:19] = 1.0
    background = torch.linspace(0.0, 0.25, 32).view(1, 32, 1, 1)
    image = label + background

    def resample(recompute_affine: bool) -> dict[str, MetaTensor]:
        spacing = Spacingd(
            keys=("image", "label"),
            pixdim=FIXTURE_MANIFEST["target_spacing_mm"],
            mode=("bilinear", "nearest"),
            diagonal=False,
            recompute_affine=recompute_affine,
        )
        data = {
            "image": MetaTensor(image.clone(), affine=input_affine.clone()),
            "label": MetaTensor(label.clone(), affine=input_affine.clone()),
        }
        return spacing(data)

    original = resample(recompute_affine=True)
    staged = resample(recompute_affine=False)
    landmark = FIXTURE_MANIFEST["landmark_mm"]
    tolerance = FIXTURE_MANIFEST["landmark_tolerance_mm"]
    before = _observe_geometry(original["image"], original["label"], landmark)
    after = _observe_geometry(staged["image"], staged["label"], landmark)
    before_error = before["landmark_error_mm"]
    after_error = after["landmark_error_mm"]
    checks = {
        "original_loses_negative_x_direction": before["label_x_step_mm"] > 0,
        "original_misses_landmark": before_error is not None and before_error > tolerance,
        "candidate_shares_grid": after["shared_grid"],
        "candidate_preserves_negative_x_direction": after["label_x_step_mm"] < 0,
        "candidate_centroid_within_tolerance": after_error is not None and after_error <= tolerance,
    }

    preview = None
    if before["label_shape"] == after["label_shape"]:
        write_mask_preview(
            output_dir / PREVIEW_NAME, original["label"].as_tensor(), staged["label"].as_tensor()
        )
        preview = PREVIEW_NAME

    return {
        "case_id": CASE_ID,
        "monai_version": str(monai.__version__),
        "torch_version": str(torch.__version__),
        "fixture_manifest": FIXTURE_MANIFEST.copy(),
        "input_shape": list(label.shape[1:]),
        "input_affine": input_affine.tolist(),
        "original_settings": {"recompute_affine": True},
        "candidate_override": {"recompute_affine": False},
        "before": before,
        "after": after,
        "checks": checks,
        "verified": all(checks.values()),
        "preview": preview,
    }


def _observe_geometry(
    image: MetaTensor, label: MetaTensor, landmark_mm: tuple[float, float, float]
) -> dict:
    """Measure the reported grids and map the foreground through the label affine."""
    import torch

    image_shape = list(image.shape[1:])
    label_shape = list(label.shape[1:])
    image_affine = image.affine
    label_affine = label.affine
    foreground = (label.as_tensor()[0] == 1).nonzero()
    world_centroid = None
    landmark_error = None
    if len(foreground):
        centroid = foreground.to(label_affine).mean(dim=0)
        world = label_affine[:3, :3] @ centroid + label_affine[:3, 3]
        world_centroid = world.tolist()
        landmark_error = torch.linalg.vector_norm(world - world.new_tensor(landmark_mm)).item()

    return {
        "image_shape": image_shape,
        "label_shape": label_shape,
        "image_affine": image_affine.tolist(),
        "label_affine": label_affine.tolist(),
        "shared_grid": image_shape == label_shape and torch.allclose(image_affine, label_affine, atol=1e-6, rtol=0),
        "label_x_step_mm": label_affine[0, 0].item(),
        "foreground_voxels": len(foreground),
        "foreground_centroid_mm": world_centroid,
        "landmark_error_mm": landmark_error,
    }
