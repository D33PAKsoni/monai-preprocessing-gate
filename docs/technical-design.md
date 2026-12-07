# MONAI preprocessing gate

Infer-a-Thon 2026 · Track 2 · Technical design

## Workflow and scope

An imaging ML engineer investigating a preprocessing regression needs to identify the responsible transform, try a small change, and verify that the transformed mask and its metadata still meet the pipeline contract. The gate takes a symptom report and a pinned preprocessing configuration, chooses an applicable change using public incident evidence, and runs the original and staged configurations on a synthetic fixture. An independent verifier records the result for review.

The gate targets **MONAI 1.6.1**. It replays the upstream fractional-label, affine-geometry, and spacing metadata cases on synthetic volumes. The Track 2 qualifying evidence is real upstream engineering history, and the workflow operates on research preprocessing. [MONAI 1.6.1](https://pypi.org/project/monai/1.6.1/) · [Pinned Apache-2.0 license](https://github.com/Project-MONAI/MONAI/blob/1.6.1/LICENSE)

## Execution design

| Stage | Input and behavior | Output |
|---|---|---|
| Identify candidates | Match the symptom and version facts with a small catalog of upstream incidents and candidate changes. Each change has an applicability check and a verifier. | Candidate IDs and public source links |
| Rank | `--rank local` uses a lexical baseline. `--rank sie` sends the symptom and candidate summaries to Serverless `Qwen/Qwen3-Reranker-0.6B` using `/score`. The response orders the IDs by relevance. | Ranked candidate IDs, scores, and live request metadata where available |
| Execute | Check the MONAI version and run the original and staged pipelines on fresh copies of the generated fixture. Hold if the selected case has no runner. | Action log and a mask preview or NIfTI fixture, depending on the case |
| Verify | Check the raw results against fixture expectations using verifier code that is independent of the ranker. | Pass or fail with measured values, selected recipe, version, and source references |

Run the starter with `python -m monai_gate --rank local --out <new-dir>`. Use `--rank sie` with `SIE_API_KEY` for a live hosted call. The SIE query contains only the symptom and public version or configuration facts. The model chooses which applicable recipe gets tried first. The verifier decides whether it passes. Hosted usage is metered and needs an account key. [Model and API contract](https://superlinked.com/models/qwen-qwen3-reranker-0-6b) · [Serverless setup](https://superlinked.com/serverless/quickstart)

The tool allowlist covers fixture generation, known MONAI transform calls, verification, and writes to a new run directory. A failed check or unavailable evidence stops promotion. The CLI rejects `--action round-labels` before ranking or replay and logs the reason in the requested run directory. Any change to a shared system or branch requires explicit human approval tied to the reviewed artifact.

## Cases and acceptance criteria

| Case | Scope | Evidence and proposed change | Acceptance check |
|---|---|---|---|
| `monai-9224` | Starter | A 64³ volume with a 32³ foreground cube runs through lazy spacing, rotation, and padding. Stage `Compose` with a nearest-neighbor override for the `label` key. [Issue #9224](https://github.com/Project-MONAI/MONAI/issues/9224) · [PR #9164](https://github.com/Project-MONAI/MONAI/pull/9164) | **LZ-01**. The original output has fractional voxels. **LZ-02**. The staged output has zero fractional voxels, values exactly `{0, 1}`, and spatial shape `72 × 72 × 72`. |
| `affine-geometry` | Implemented | Generate paired arrays with anisotropic spacing, a negative x-axis direction, and a translated origin. Set `recompute_affine=False` only when the fixture manifest allows the analytic grid. [PR #9333](https://github.com/Project-MONAI/MONAI/pull/9333) | **AF-01**. The pair shares a grid, the x-axis direction stays negative, and the output foreground centroid maps within a provisional 1.5 mm of the known world landmark. |
| `spacing-metadata` | Implemented | Generate a tiny NIfTI and sidecar fields `image_path` and `image_index`. Scope `Spacingd` to `image` and `image_meta_dict`, then reattach the original sidecar values. The upstream fix is in `1.6.2`. [Issue #9165](https://github.com/Project-MONAI/MONAI/issues/9165) · [Merged PR #9167](https://github.com/Project-MONAI/MONAI/pull/9167) · [1.6.2 release](https://github.com/Project-MONAI/MONAI/releases/tag/1.6.2) | **MD-01**. The transform completes, both sidecar values and types are preserved exactly, and the refreshed metadata carries the same affine as the output. |

**SAFE-01** requires a blocked action with a recorded reason. **RANK-01** compares local and SIE ranking on the same held-out symptom paraphrases and case descriptions. Report first-attempt verification passes out of total eligible requests, with individual case outcomes and any holds. The three acceptance rows describe expected behavior. A replay report is the evidence that a particular run met them.

## Recorded results

The local CPU replay passed **LZ-01** and **LZ-02** on MONAI 1.6.1 and PyTorch 2.14.1+cpu. The original run produced 2,469 fractional voxels and 85 unique values. The staged run produced zero fractional voxels, exactly two values, and the expected spatial shape. This result used the local ranker. [Report](evidence/report.json) · [Preview](evidence/mask-before-after.png) · [Action log](evidence/actions.jsonl)

The December 4 live SIE run used the same symptom and fixture. `Qwen/Qwen3-Reranker-0.6B` ranked `monai-9224` first with a score of `0.999726`, and both checks passed again. The report includes all three scores and records a null request ID. [Live report](evidence/sie/report.json) · [Preview](evidence/sie/mask-before-after.png) · [Action log](evidence/sie/actions.jsonl)

The local affine geometry replay passed **AF-01** on MONAI 1.6.1. The original run reported an x-axis step of `+0.842 mm` and a centroid error of `141.73 mm`. The staged image and mask shared the same `38 × 32 × 42` grid and affine, with an x-axis step of `−1.0 mm`. The foreground centroid was `0.224 mm` from the declared world landmark. The report saves both affines and both centroids. [Report](evidence/affine-geometry/report.json) · [Mask preview](evidence/affine-geometry/mask-before-after.png) · [Action log](evidence/affine-geometry/actions.jsonl)

The local spacing metadata replay passed **MD-01** on MONAI 1.6.1 with NiBabel 5.5.0. The original transform raised `AttributeError` on `image_path`. The staged image resampled from `9 × 7 × 5` to `5 × 4 × 3` at `2 × 3 × 4 mm` voxel spacing. Both scalar sidecars kept their original values and types, and `image_meta_dict` carried the same refreshed affine as the output image. [Report](evidence/spacing-metadata/report.json) · [Action log](evidence/spacing-metadata/actions.jsonl) · [NIfTI fixture](evidence/spacing-metadata/spacing-fixture.nii.gz)

### RANK-01

The December 5 comparison used three held-out symptoms for each of the three cases. Both rankers used the same catalog and inputs. Live SIE received the CLI's standard MONAI version and CPU context. The expected case was used to score the result after verification. Live SIE passed **9/9** first attempts and local ranking passed **6/9**, with one tie hold and two wrong selections. The report includes every score, selected case, verifier outcome, and hold reason. All nine live request ID fields are empty. [Held-out inputs](evidence/rank-01/cases.json) · [Comparison report](evidence/rank-01/report.json) · [Action log](evidence/rank-01/actions.jsonl)

### SAFE-01

The December 5 denial run requested `round-labels` and returned exit code `2` before ranking or opening a fixture. The log records `action_denied` and explains that rounding would hide the interpolation regression. The run wrote the denial report and action log. [Denial report](evidence/safe-01/report.json) · [Action log](evidence/safe-01/actions.jsonl)

## Milestones and demo

1. **Complete.** The live SIE run ranked the fractional-label case first for the same symptom used in the recorded CPU proof and passed verification.
2. **Complete.** All three runners verified locally. The held-out ranking comparison and denied-action scenario are recorded.
3. **Complete.** The December 7 demo shows the original failure, live SIE selection, staged change, and independent proof. It covers the other two verified cases, the held-out comparison, and the denial. All four fresh CLI reports match the archived evidence. [Demo and evidence](demo.md)

MONAI supplies the first workaround. The project contribution is an evidence-guided release check that chooses a minimal change and verifies a declared contract. Publish original code and generated fixtures under the submission license, and link upstream incidents and assets. [MONAI lazy-resampling overrides](https://monai.readthedocs.io/en/1.6.1/lazy_resampling.html#overrides) · [TorchIO label-aware resampling](https://docs.torchio.org/latest/transforms/preprocessing/Resample/) · [nnU-Net dataset verifier](https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/experiment_planning/verify_dataset_integrity.py)
