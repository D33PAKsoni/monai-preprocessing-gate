# Infer-a-Thon handoff

Continue the Track 2 MONAI preprocessing gate in `E:\Inferathon`. The supplied organizer brief gives **December 7, 2026** as the submission date. Optimize for a working CLI and recorded evidence.

## Starting state

- Local `main` tracks `origin/main`. Check current status before editing.
- The Windows `.venv` has MONAI 1.6.1, PyTorch 2.14.1+cpu, and NiBabel 5.5.0 for the NIfTI fixture. `pip check` passed. Use the existing environment.
- The CPU replay of [MONAI #9224](https://github.com/Project-MONAI/MONAI/issues/9224) passed. The per-label nearest-neighbor override reduced fractional voxels from **2,469 to zero**, preserved `{0,1}`, and produced the expected `72 × 72 × 72` spatial shape. The recorded run used the local ranker. See [report](docs/evidence/report.json), [preview](docs/evidence/mask-before-after.png), and [log](docs/evidence/actions.jsonl).
- The live SIE milestone passed on December 4, 2026. `Qwen/Qwen3-Reranker-0.6B` ranked `monai-9224` first with a score of `0.999726` for the same symptom, and the CPU replay passed `LZ-01` and `LZ-02` again. The report includes all three scores and records a null request ID. [Live report](docs/evidence/sie/report.json) · [Action log](docs/evidence/sie/actions.jsonl)
- The local `affine-geometry` replay passed `AF-01`. It uses the analytic grid only when the fixture manifest permits it. The staged image and mask shared a `38 × 32 × 42` grid with a negative x-axis, and the centroid error dropped from `141.73 mm` to `0.224 mm`. [Report](docs/evidence/affine-geometry/report.json) · [Action log](docs/evidence/affine-geometry/actions.jsonl)
- The local `spacing-metadata` replay passed `MD-01`. The original run crashed on `image_path`. The staged run preserved both scalar sidecars and refreshed `image_meta_dict` to match the resampled image affine exactly. [Report](docs/evidence/spacing-metadata/report.json) · [Action log](docs/evidence/spacing-metadata/actions.jsonl) · [NIfTI fixture](docs/evidence/spacing-metadata/spacing-fixture.nii.gz)
- `RANK-01` recorded live SIE at **9/9** and local ranking at **6/9** first-attempt passes on nine held-out symptoms. The two wrong selections and one hold count in the denominator. [Comparison report](docs/evidence/rank-01/report.json) · [Action log](docs/evidence/rank-01/actions.jsonl)
- `SAFE-01` recorded the CLI denying `--action round-labels` before ranking or replay. The denial report and log include the reason. [Denial report](docs/evidence/safe-01/report.json) · [Action log](docs/evidence/safe-01/actions.jsonl)
- For future live runs, load only `SIE_API_KEY` from the ignored root `.env` into the demo process. The CLI reads the process environment. Use a new output directory for each run.

## Remaining work

Record the submission demo. Show the original fractional-label failure, live SIE selection, staged change, and independent verification. Show the affine and spacing metadata results, held-out comparison, and rounding denial. Keep tools confined to local demo outputs and require human approval before any system or shared-branch change.

## Code and submission

- [README](README.md) has the Windows setup, CLI commands, and required opening lines and republishing sentence. [Technical design](docs/technical-design.md) has the detailed acceptance checks.
- `monai_gate/__main__.py` owns the catalog, ranking, dispatch, and audit output. The three runners are in `monai_gate/probe.py`, `monai_gate/affine_geometry.py`, and `monai_gate/spacing_metadata.py`. `runs/` and `.venv/` are ignored. Showcase evidence is under `docs/evidence/`.
- Keep the repository public under its existing MIT license. Use original synthetic fixtures and link the public upstream artifacts. Leave unrelated user files and credentials alone. Update the README with measured outcomes as each runner is verified.
