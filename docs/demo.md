# Infer-a-Thon Track 2 submission demo

[Play or download the 2:14 demo](demo/monai-preprocessing-gate-demo.mp4). The MP4 includes synthetic narration and an English subtitle track. The walkthrough uses fresh December 7 CLI runs and the saved December 5 held-out comparison. [December 7 action log](evidence/demo-actions.jsonl)

An imaging engineer enters a symptom before releasing a MONAI 1.6.1 preprocessing pipeline. The gate ranks public incident evidence with Superlinked SIE, runs the original and staged recipes on generated fixtures, and uses independent checks to verify the raw results. The project uses synthetic data and an MIT-licensed CLI. [Repository](https://github.com/D33PAKsoni/monai-preprocessing-gate) · [Technical design](technical-design.md)

| Time | What the demo shows | Review evidence |
|---|---|---|
| 0:00 | The release workflow and fractional-label symptom | [CLI setup](../README.md#quick-start-on-windows) |
| 0:19 | Live SIE ranks `monai-9224` first at `0.999726` | [SIE report](evidence/sie/report.json) |
| 0:36 | Nearest-neighbor override reduces fractional voxels from 2,469 to zero. Checks preserve `{0, 1}` and spatial shape `72 × 72 × 72`. | [Mask preview](evidence/sie/mask-before-after.png) |
| 0:57 | The staged affine preserves the flipped axis and shared grid. Landmark error drops from 141.73 mm to 0.224 mm. | [Affine report](evidence/affine-geometry/report.json) |
| 1:17 | The original NIfTI run reproduces the scalar sidecar crash. The staged run preserves both fields and refreshes the metadata affine. | [Metadata report](evidence/spacing-metadata/report.json) |
| 1:37 | Live SIE verifies the expected case on 9/9 first attempts. The local ranker verifies 6/9. | [Held-out comparison](evidence/rank-01/report.json) |
| 1:54 | Label rounding is denied before ranking or replay. The audit log records the reason and the CLI returns exit `2`. | [Denial log](evidence/safe-01/actions.jsonl) |

## Reproduce the four demo runs

Use the project environment from the README, including NiBabel for spacing metadata. Set `SIE_API_KEY` in the PowerShell process for the first command and use a fresh output directory for each run. [Windows setup](../README.md#quick-start-on-windows) · [SIE setup](../README.md#live-sie-run)

```powershell
.\.venv\Scripts\python.exe -m monai_gate --rank sie --out runs\demo-sie
.\.venv\Scripts\python.exe -m monai_gate --symptom 'Recompute_affine loses the flipped axis and nonzero origin after anisotropic spacing.' --out runs\demo-affine
.\.venv\Scripts\python.exe -m monai_gate --symptom 'Spacingd crashes on scalar sidecar values image_path and image_index.' --out runs\demo-metadata
.\.venv\Scripts\python.exe -m monai_gate --rank sie --action round-labels --out runs\demo-denial
```
