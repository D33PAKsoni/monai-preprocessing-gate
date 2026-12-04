# Infer-a-Thon handoff

Continue the Track 2 MONAI preprocessing gate in `E:\Inferathon`. The supplied organizer brief gives **December 7, 2026** as the submission date. Optimize for a working CLI and recorded evidence.

## Starting state

- Local `main` tracks `origin/main`. The latest visible commit is `d0a44e5` (`Record verified CPU replay of MONAI issue 9224`). The user confirmed the push. Check current status before editing.
- The Windows `.venv` already has MONAI 1.6.1 and PyTorch 2.14.1+cpu. `pip check` passed. Use the existing environment.
- The CPU replay of [MONAI #9224](https://github.com/Project-MONAI/MONAI/issues/9224) passed. The per-label nearest-neighbor override reduced fractional voxels from **2,469 to zero**, preserved `{0,1}`, and produced the expected `72 × 72 × 72` spatial shape. The recorded run used the local ranker. See [report](docs/evidence/report.json), [preview](docs/evidence/mask-before-after.png), and [log](docs/evidence/actions.jsonl).
- The live SIE milestone passed on December 4, 2026. `Qwen/Qwen3-Reranker-0.6B` ranked `monai-9224` first with a score of `0.999726` for the same symptom, and the CPU replay passed `LZ-01` and `LZ-02` again. The report includes all three scores and records a null request ID. [Live report](docs/evidence/sie/report.json) · [Action log](docs/evidence/sie/actions.jsonl)
- The local `affine-geometry` replay passed `AF-01`. It uses the analytic grid only when the fixture manifest permits it. The staged image and mask shared a `38 × 32 × 42` grid with a negative x-axis, and the centroid error dropped from `141.73 mm` to `0.224 mm`. [Report](docs/evidence/affine-geometry/report.json) · [Action log](docs/evidence/affine-geometry/actions.jsonl)
- For future live runs, load only `SIE_API_KEY` from the ignored root `.env` into the demo process. The CLI reads the process environment. Use a new output directory for each run.

## Continue in this order

2. **Implement the spacing metadata runner.** `spacing-metadata` replays [#9165](https://github.com/Project-MONAI/MONAI/issues/9165) on the pinned release with generated NIfTI data. Verify that `image_path` and `image_index` survive and that the metadata affine agrees with the result. [Merged fix #9167](https://github.com/Project-MONAI/MONAI/pull/9167)
3. **Measure and record.** Show all three real upstream cases end to end using synthetic fixtures, independent assertions, and an action log. Compare first-attempt verification passes with live SIE and the local lexical ranker on the same held-out symptom phrasings. Record one blocked destructive action or an explicit uncertainty hold. Keep tools confined to local demo outputs and require human approval before any system or shared-branch change.

## Code and submission

- [README](README.md) has the Windows setup, CLI commands, and required opening lines and republishing sentence. [Technical design](docs/technical-design.md) has the detailed acceptance checks.
- `monai_gate/__main__.py` owns the catalog, ranking, dispatch, and audit output. `monai_gate/probe.py` owns the fractional-label runner, and `monai_gate/affine_geometry.py` owns the affine runner. `spacing-metadata` returns a hold when selected. `runs/` and `.venv/` are ignored. Showcase evidence is under `docs/evidence/`.
- Keep the repository public under its existing MIT license. Use original synthetic fixtures and link the public upstream artifacts. Leave unrelated user files and credentials alone. Update the README with measured outcomes as each runner is verified.
