Workflow: An imaging ML engineer investigates preprocessing failures before releasing a MONAI pipeline.\
Input: A plain-language symptom and a generated 3D segmentation mask on MONAI 1.6.1.\
Action: Rank public incident evidence, replay the original pipeline, and run a staged per-label interpolation override.\
Proof: Count fractional voxels, check the output class set and shape, and save a before-and-after image and action log.

# MONAI Preprocessing Gate

Infer-a-Thon 2026 · Track 2 · Agentic Engineering

Superlinked has permission to republish this project as an example.

[Watch the 2:14 submission demo](docs/demo/monai-preprocessing-gate-demo.mp4) · [Demo walkthrough and evidence](docs/demo.md)

The starter replays a reported issue where lazy spacing, rotation, and padding turn a binary segmentation mask into fractional labels. The second run applies a nearest-neighbor override to the label key. The verifier expects the staged output to contain both classes `{0, 1}`, zero fractional voxels, and spatial shape `72 × 72 × 72`. [Upstream issue #9224](https://github.com/Project-MONAI/MONAI/issues/9224) · [Upstream workaround](https://github.com/Project-MONAI/MONAI/pull/9164)

## Verified CPU replay

On MONAI 1.6.1 and PyTorch 2.14.1+cpu, the original output contained **2,469 fractional voxels**. The override brought that count to **zero**, with both classes present and a `72 × 72 × 72` spatial shape. This run used the local ranker. [Verification report](docs/evidence/report.json) · [Action log](docs/evidence/actions.jsonl)

![Original mask with red fractional values on the left and verified binary mask on the right](docs/evidence/mask-before-after.png)

## Quick start on Windows

From the repository root, use Python 3.12 and install the pinned CPU dependencies into a virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install monai==1.6.1
.\.venv\Scripts\python.exe -m monai_gate --rank local --out runs\local-01
```

Each run requires a new output directory. A successful replay writes `report.json` and `actions.jsonl`. The fractional-label and affine cases also save `mask-before-after.png`, with the original mask on the left and the candidate on the right. Red marks non-binary voxels. The spacing metadata case saves its generated NIfTI fixture. Exit codes are `0` for a successful replay or rank-only run, `1` for an execution error or failed check, and `2` for a hold or a denied action.

For a quick command that uses only the standard library, run `py -3.12 -m monai_gate --rank-only --out runs\rank-01`. It reports the selected case and its public source.

## Affine geometry replay

On MONAI 1.6.1, `Spacingd` with `recompute_affine=True` lost the fixture's x-axis flip and moved its reported foreground centroid **141.73 mm** from the known world-space landmark. The staged run kept the grid used for resampling by setting `recompute_affine=False`, as allowed by the fixture manifest. The image and mask shared a `38 × 32 × 42` grid, the x-axis step was `−1.0 mm`, and the centroid was **0.224 mm** from the landmark, within `AF-01`'s `1.5 mm` limit. [Verification report](docs/evidence/affine-geometry/report.json) · [Action log](docs/evidence/affine-geometry/actions.jsonl)

```powershell
.\.venv\Scripts\python.exe -m monai_gate --rank local --symptom 'Recompute_affine loses the flipped axis and nonzero origin after anisotropic spacing.' --out runs\affine-01
```

## Spacing metadata replay

On MONAI 1.6.1, the original `Spacingd` run raised `AttributeError` when it tried to update the scalar `image_path` as metadata. The staged run passed only `image` and `image_meta_dict` to the transform, then restored `image_path` and `image_index` with their original values and types. The `9 × 7 × 5` NIfTI resampled to `5 × 4 × 3`, and the refreshed metadata affine exactly matched the output affine. [Verification report](docs/evidence/spacing-metadata/report.json) · [Action log](docs/evidence/spacing-metadata/actions.jsonl) · [NIfTI fixture](docs/evidence/spacing-metadata/spacing-fixture.nii.gz)

```powershell
.\.venv\Scripts\python.exe -m pip install nibabel==5.5.0
.\.venv\Scripts\python.exe -m monai_gate --rank local --symptom 'Spacingd crashes on scalar sidecar values image_path and image_index.' --out runs\spacing-01
```

## Live SIE run

The live `Qwen/Qwen3-Reranker-0.6B` run ranked `monai-9224` first with a score of `0.999726`. The replay passed the same checks as the local CPU run. The report includes all three scores and records a null request ID. [Live report](docs/evidence/sie/report.json) · [Action log](docs/evidence/sie/actions.jsonl)

Set `SIE_API_KEY` in your environment using a [Superlinked console key](https://console.superlinked.com). The command uses the ranked case ID to select the registered replay. Enter only synthetic or public symptoms. [SIE reranker request contract](https://superlinked.com/models/qwen-qwen3-reranker-0-6b)

```powershell
.\.venv\Scripts\python.exe -m monai_gate --rank sie --out runs\sie-01
```

## Submission progress

| Case | Status |
|---|---|
| [Fractional labels](https://github.com/Project-MONAI/MONAI/issues/9224) | Verified on CPU with both the local and live SIE rankers |
| [Affine geometry](https://github.com/Project-MONAI/MONAI/pull/9333) | `AF-01` verified on CPU with the local ranker |
| [Spacing metadata](https://github.com/Project-MONAI/MONAI/issues/9165) | `MD-01` verified on CPU with the local ranker |

## Held-out ranking comparison

Both rankers received the same nine held-out symptoms and case descriptions. A first attempt passed when the selected case matched the expected case and its replay verified. Holds and wrong selections counted in the denominator. [Held-out inputs](docs/evidence/rank-01/cases.json) · [Per-request results](docs/evidence/rank-01/report.json) · [Action log](docs/evidence/rank-01/actions.jsonl)

| Expected case | Local passes | Live SIE passes |
|---|---:|---:|
| Fractional labels | 2/3 | 3/3 |
| Affine geometry | 3/3 | 3/3 |
| Spacing metadata | 1/3 | 3/3 |
| **Total** | **6/9** | **9/9** |

Local ranking held one fractional-label request on a tie and sent two spacing metadata requests to the affine runner. Both affine replays verified their own fixture, so the expected-case check was needed to count those selections as misses.

## Denied action

The CLI denied the request to round labels before ranking or replay. The action log records the reason and the CLI returns exit code `2`. Rounding would hide the interpolation regression from the verifier. [Denial report](docs/evidence/safe-01/report.json) · [Action log](docs/evidence/safe-01/actions.jsonl)

```powershell
.\.venv\Scripts\python.exe -m monai_gate --rank sie --action round-labels --out runs\deny-rounding-01
```

See the [technical design](docs/technical-design.md) for acceptance checks, the SIE comparison, and the submission milestones. The repo’s original code and generated fixtures use the [MIT license](LICENSE). MONAI is installed separately under its [Apache-2.0 license](https://github.com/Project-MONAI/MONAI/blob/1.6.1/LICENSE).
