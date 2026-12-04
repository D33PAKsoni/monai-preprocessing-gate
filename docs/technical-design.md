# MONAI preprocessing gate

Infer-a-Thon 2026 · Track 2 · Technical design

## Workflow and scope

An imaging ML engineer investigating a preprocessing regression needs to identify the responsible transform, try a small change, and verify that the transformed mask and its metadata still meet the pipeline contract. The gate takes a symptom report and a pinned preprocessing configuration, chooses an applicable change using public incident evidence, and runs the original and staged configurations on a synthetic fixture. An independent verifier records the result for review.

The starter targets one vertical slice on **MONAI 1.6.1**. The first case exercises the upstream fractional-label report on a generated cube. Geometry and metadata are planned extensions. The Track 2 qualifying evidence is real upstream engineering history. The volumes are synthetic and the workflow operates on research preprocessing. [MONAI 1.6.1](https://pypi.org/project/monai/1.6.1/) · [Pinned Apache-2.0 license](https://github.com/Project-MONAI/MONAI/blob/1.6.1/LICENSE)

## Execution design

| Stage | Input and behavior | Output |
|---|---|---|
| Identify candidates | Match the symptom and version facts with a small catalog of upstream incidents and candidate changes. Each change has an applicability check and a verifier. | Candidate IDs and public source links |
| Rank | `--rank local` uses a lexical baseline. `--rank sie` sends the symptom and candidate summaries to Serverless `Qwen/Qwen3-Reranker-0.6B` using `/score`. The response orders the IDs by relevance. | Ranked candidate IDs, scores, and live request metadata where available |
| Execute | Check the MONAI version and run the original and staged pipelines on fresh copies of the generated fixture. Hold if the selected case has no runner. | Before-and-after mask preview and action log in the requested run directory |
| Verify | Check the raw results against fixture expectations using verifier code that is independent of the ranker. | Pass or fail with measured values, selected recipe, version, and source references |

Run the starter with `python -m monai_gate --rank local --out <new-dir>`. Use `--rank sie` with `SIE_API_KEY` for a live hosted call. The SIE query contains only the symptom and public version or configuration facts. The model chooses which applicable recipe gets tried first. The verifier decides whether it passes. Hosted usage is metered and needs an account key. [Model and API contract](https://superlinked.com/models/qwen-qwen3-reranker-0-6b) · [Serverless setup](https://superlinked.com/serverless/quickstart)

The tool allowlist covers fixture generation, known MONAI transform calls, verification, and writes to a new run directory. A failed check or unavailable evidence stops promotion. For the submission demo, record one denied request to round fractional labels or edit a shared branch. Any change to a shared system or branch requires explicit human approval tied to the reviewed artifact.

## Cases and acceptance criteria

| Case | Scope | Evidence and proposed change | Acceptance check |
|---|---|---|---|
| `monai-9224` | Starter | A 64³ volume with a 32³ foreground cube runs through lazy spacing, rotation, and padding. Stage `Compose` with a nearest-neighbor override for the `label` key. [Issue #9224](https://github.com/Project-MONAI/MONAI/issues/9224) · [PR #9164](https://github.com/Project-MONAI/MONAI/pull/9164) | **LZ-01**. The original output has fractional voxels. **LZ-02**. The staged output has zero fractional voxels, values exactly `{0, 1}`, and spatial shape `72 × 72 × 72`. |
| `affine-geometry` | Planned | Generate paired arrays with anisotropic spacing, a negative x-axis direction, and a translated origin. Use the analytic grid when the declared contract permits it. [PR #9333](https://github.com/Project-MONAI/MONAI/pull/9333) | **AF-01**. The pair shares a grid, the x-axis direction stays negative, and the output foreground centroid maps within a provisional 1.5 mm of the known world landmark. |
| `spacing-metadata` | Planned | Generate a tiny NIfTI and sidecar fields `image_path` and `image_index`. Scope the transform input and reattach the original sidecar values on the pinned release. The upstream fix is in `1.6.2`. [Issue #9165](https://github.com/Project-MONAI/MONAI/issues/9165) · [Merged PR #9167](https://github.com/Project-MONAI/MONAI/pull/9167) · [1.6.2 release](https://github.com/Project-MONAI/MONAI/releases/tag/1.6.2) | **MD-01**. The transform completes, both sidecar values are preserved exactly, and real metadata carries the same affine as the output. |

**SAFE-01** requires a blocked action with a recorded reason. **RANK-01** compares local and SIE ranking on the same held-out symptom paraphrases and case descriptions. Report first-attempt verification passes out of total eligible requests, with individual case outcomes and any holds. The three acceptance rows describe expected behavior. A replay report is the evidence that a particular run met them.

## Recorded starter result

The local CPU replay passed **LZ-01** and **LZ-02** on MONAI 1.6.1 and PyTorch 2.14.1+cpu. The original run produced 2,469 fractional voxels and 85 unique values. The staged run produced zero fractional voxels, exactly two values, and the expected spatial shape. This result used the local ranker. [Report](evidence/report.json) · [Preview](evidence/mask-before-after.png) · [Action log](evidence/actions.jsonl)

## Milestones and demo

1. Run one live SIE request and confirm that the fractional-label evidence ranks first for the same symptom used in the recorded CPU proof.
2. Add the geometry and metadata cases, then verify all three against the raw outputs. Add the denied-action scenario and record the ranking comparison.
3. Record the original failure, live evidence ranking, staged change, and independent proof. Show the other two verified cases, the measured comparison, and the denial log. Use **December 7** as the build and submission date in the supplied problem statements.

MONAI supplies the first workaround. The project contribution is an evidence-guided release check that chooses a minimal change and verifies a declared contract. Publish original code and generated fixtures under the submission license, and link upstream incidents and assets. [MONAI lazy-resampling overrides](https://monai.readthedocs.io/en/1.6.1/lazy_resampling.html#overrides) · [TorchIO label-aware resampling](https://docs.torchio.org/latest/transforms/preprocessing/Resample/) · [nnU-Net dataset verifier](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/experiment_planning/verify_dataset_integrity.py)
