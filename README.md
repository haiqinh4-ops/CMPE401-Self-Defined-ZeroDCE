# CMPE 401 — Zero-DCE Reproduction and Extension

**Adaptive exposure control and robustness analysis for low-light image enhancement**

This course project reproduces the core Zero-DCE method (Guo et al., CVPR 2020) in PyTorch and studies exposure targets and inference resolution. It is a methodological reproduction, not an exact replication of the original SICE-trained results. The main contribution is a two-round empirical refinement, including the unsuccessful first adaptive rule. No claim of a globally novel algorithm or state-of-the-art performance is made.

## Research questions
- How does the exposure target affect enhancement fidelity?
- Can a locally adaptive target improve on fixed targets without changing the architecture?
- What are the quality, noise and latency trade-offs of three inference modes?

## Method and data
LOL-v1 contains 485 training-pool pairs and 15 official test pairs. `prepare_data.py` downloads the mirror and creates a deterministic 400/85/15 split (sorted stems, Python shuffle seed 42). Only low-light images are used in training and validation loss. Normal-light references are used for quality metrics, including validation diagnostics. Seven-layer DCE-Net (79,416 parameters) predicts 24 maps for eight RGB curve iterations: `y = y + alpha*y*(1-y)`. The Keras-inspired loss uses squared exposure error (the paper uses absolute error); other implementation details also differ. Total loss weights: exposure 10, spatial 1, color 5, smoothness 200. All seven models use 256×256 training images, 50 epochs, batch 8, Adam at 1e-4, seed 42, shared initialization and final-epoch weights. Windows, Python 3.13.17, RTX 5090 D v2, PyTorch 2.8.0+cu128.

| Model | Target | Round |
|---|---|---|
| A | 0.6 | 1 baseline |
| B | 0.5 | 1 |
| C | 0.7 | 1 |
| D | clip(0.7 - 0.3 μ, 0.5, 0.7) | 1 adaptive V1 |
| E | 0.4 | 2 |
| F | 0.45 | 2 |
| G | 0.4 + 0.6 μ | 2 adaptive V2 |

μ is the input RGB mean in each 16×16 patch. Round 1 exposed aggressive brightening and noise amplification. Validation reference mean was 0.4440, whereas D output 0.6562. V2 targets a fraction of the remaining brightness range instead of making the darkest regions approach 0.7.

## Results (native resolution)
| Method | Validation PSNR (dB) | Test PSNR (dB) | Test SSIM | Test MAE |
|---|---:|---:|---:|---:|
| Original | 7.7515 | 7.7733 | 0.1914 | 0.3914 |
| Gamma | 12.1338 | 12.3294 | 0.5607 | 0.2401 |
| CLAHE | 9.1050 | 9.1323 | 0.3565 | 0.3372 |
| A_baseline | 11.8129 | 11.8669 | 0.4324 | 0.2192 |
| B_low | 13.5185 | 13.3206 | 0.4500 | 0.1811 |
| C_high | 9.9554 | 10.0014 | 0.4275 | 0.2799 |
| D_adaptive | 10.2458 | 10.3084 | 0.4223 | 0.2672 |
| E_fixed040 | 14.0575 | 13.6990 | 0.4717 | 0.1765 |
| F_fixed045 | 13.9710 | 13.6397 | 0.4615 | 0.1745 |
| G_adaptive_v2 | 14.5592 | 14.3520 | 0.4788 | 0.1621 |

![Model comparison](figures/psnr_models.png)

G improves on A by 2.49 dB on the previously examined test set, with no added parameters. It also improves on D by 4.04 dB and the strongest fixed-target PSNR (E) by 0.65 dB. Gamma retains higher native SSIM; moderate/severe noise remains a weakness. The official test set was inspected after round 1, so final test results are exploratory, not independent confirmation.

### Inference and robustness
G at native / curve-map upsampling / resized-output inference: PSNR 14.3520 / 14.5618 / 15.1776 dB; SSIM 0.4788 / 0.4965 / 0.6069; median latency 8.655 / 2.304 / 2.266 ms (one 400×600 image, same GPU, 3 warmups, 10 runs). Resize may smooth noise and remove fine detail. Stress conditions: original low light, brightness ×0.5 and ×0.25, horizontal gradient 0.25–1, clipped additive Gaussian noise σ=0.02, 0.05, 0.10. Metrics are arithmetic means of per-image scores. Near-saturation is RGB mean ≥0.98, not a direct clipping measure.

![Noise stress test](figures/noise_psnr.png)

## Run locally (Windows CMD)
Install Python 3.13 and a compatible NVIDIA driver. Install PyTorch from its CUDA wheel index and dependencies from PyPI:

```cmd
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python prepare_data.py
```

**Evaluate the supplied weights:** the original checkpoint folders are included. The scripts generate output in the same directories; use a separate copy of this repository if preserving the archived results. For `final_evaluation.py`, rename the existing `final_evaluation` folder before rerunning (the script protects existing results).

```cmd
python final_evaluation.py
```

**Reproduce training from scratch:** in a separate copy, rename or move `outputs`, `round2_results`, `evaluation_results`, `validation_diagnostics` and `final_evaluation` out of the project root if present. Then run:

```cmd
python train.py --smoke
python train.py --epochs 50 --batch-size 8
python evaluate.py
python diagnose_validation.py
python round2_experiment.py --smoke
python round2_experiment.py
python final_evaluation.py
```

An independent external paired dataset can optionally be evaluated using `python final_evaluation.py --external PATH` (matching file stems under `low/` and `high/`). No external result is claimed here. CUDA versions and packages must be compatible with the user's hardware. CPU evaluation is supported via `--cpu` by the final script.

## Repository structure
- `prepare_data.py`, `train.py`: data and first-round training.
- `evaluate.py`, `diagnose_validation.py`: initial benchmark and diagnostic evaluation.
- `round2_experiment.py`, `final_evaluation.py`: second-round training and frozen evaluation.
- `outputs/`: A–D weights, configurations and full training histories.
- `round2_results/`: E–G weights, configurations, histories, validation protocol and 9,180 per-image records.
- `evaluation_results/`: first-round 735 per-image records, summaries and selected visualizations.
- `final_evaluation/`: 2,835 per-image records, 189 summary rows, timing, protocol, and image panels (JPEG previews of original PNGs).
- `figures/`: report-ready plots and visual comparisons.

The source dataset is not redistributed. The exact original `split.json` and the separate diagnostic output folder were not supplied; the deterministic split is regenerated by `prepare_data.py`, and diagnostic results are supported by the later validation CSV. The source result archives remain unchanged outside this repository. All results use a single training seed; no external dataset or repeated-seed verification is claimed. Color casts, noise, and resize-induced detail loss remain limitations.

## References and attribution
- Guo et al. (2020). [Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement](https://openaccess.thecvf.com/content_CVPR_2020/html/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.html). CVPR. [Original code](https://github.com/Li-Chongyi/Zero-DCE).
- Wei et al. (2018). [Deep Retinex Decomposition for Low-Light Enhancement](https://arxiv.org/abs/1808.04560). BMVC.
- [Keras Zero-DCE implementation](https://keras.io/examples/vision/zero_dce/), reference for implementation and dataset mirror.
- Wang et al. (2004). Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing, 13(4), 600–612.
