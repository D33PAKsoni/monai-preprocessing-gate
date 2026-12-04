"""Replay the NIfTI sidecar regression reported in MONAI issue #9165."""

from hashlib import sha256
from pathlib import Path

from .probe import MONAI_VERSION


CASE_ID = "spacing-metadata"
FIXTURE_NAME = "spacing-fixture.nii.gz"
TARGET_SPACING_MM = (2.0, 3.0, 4.0)


def run_spacing_metadata(output_dir: Path) -> dict:
    """Verify that scoping Spacingd preserves the sidecars and refreshes metadata."""
    import monai
    import nibabel as nib
    import numpy as np
    import torch
    from monai.transforms import LoadImaged, Spacingd

    if monai.__version__ != MONAI_VERSION:
        raise RuntimeError(
            f"The spacing metadata replay requires MONAI {MONAI_VERSION}. Found {monai.__version__}."
        )

    fixture_path = output_dir / FIXTURE_NAME
    input_shape = (9, 7, 5)
    voxels = np.arange(np.prod(input_shape), dtype=np.float32).reshape(input_shape)
    input_affine = np.diag([1.0, 1.5, 2.0, 1.0])
    input_affine[:3, 3] = (11.0, -7.0, 4.0)
    nib.save(nib.Nifti1Image(voxels, input_affine), fixture_path)

    sidecars = {"image_path": FIXTURE_NAME, "image_index": 7}
    source = {"image": str(fixture_path), **sidecars}
    load = LoadImaged("image", reader="NibabelReader", image_only=False, ensure_channel_first=True)
    spacing = Spacingd("image", pixdim=TARGET_SPACING_MM, mode="bilinear")

    original_input = load(source)
    before = {"completed": True}
    try:
        spacing(original_input)
    except AttributeError as exc:
        if exc.name != "update" or exc.obj is not original_input["image_path"]:
            raise RuntimeError(f"Unexpected error in the original spacing replay: {exc}") from exc
        before = {
            "completed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "sidecar_key": "image_path",
        }

    loaded = load(source)
    meta_before = torch.as_tensor(loaded["image_meta_dict"]["affine"]).clone()
    transform_keys = ("image", "image_meta_dict")
    transformed = spacing({key: loaded[key] for key in transform_keys})
    staged = {**loaded, **transformed}

    output_image = staged["image"]
    output_affine = output_image.affine
    meta_after = torch.as_tensor(staged["image_meta_dict"]["affine"])
    output_sidecars = {key: staged[key] for key in sidecars}
    checks = {
        "original_crashes_on_scalar_sidecar": not before["completed"],
        "candidate_preserves_image_path": (
            type(output_sidecars["image_path"]) is str and output_sidecars["image_path"] == sidecars["image_path"]
        ),
        "candidate_preserves_image_index": (
            type(output_sidecars["image_index"]) is int and output_sidecars["image_index"] == sidecars["image_index"]
        ),
        "candidate_metadata_affine_matches_output": torch.equal(meta_after, output_affine),
        "candidate_metadata_affine_refreshed": not torch.equal(meta_before, meta_after),
    }

    return {
        "case_id": CASE_ID,
        "monai_version": str(monai.__version__),
        "torch_version": str(torch.__version__),
        "nibabel_version": str(nib.__version__),
        "fixture": FIXTURE_NAME,
        "fixture_sha256": sha256(fixture_path.read_bytes()).hexdigest(),
        "input_shape": list(input_shape),
        "input_metadata_affine": meta_before.tolist(),
        "input_sidecars": sidecars,
        "target_spacing_mm": list(TARGET_SPACING_MM),
        "candidate_scope": list(transform_keys),
        "before": before,
        "after": {
            "completed": True,
            "output_shape": list(output_image.shape[1:]),
            "output_affine": output_affine.tolist(),
            "metadata_affine": meta_after.tolist(),
            "sidecars": output_sidecars,
        },
        "checks": checks,
        "verified": all(checks.values()),
        "preview": None,
    }
