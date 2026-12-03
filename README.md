# Lightweight CNN for Brain MRI Quality Assessment

A 25,857-parameter convolutional network for binary quality control of
structural brain MRI, trained on ABIDE I and evaluated zero-shot on MR-ART.

**Paper:** Kaur T, Cheema SS, Kaur L. Cross-Dataset Structural Brain MRI
Quality Assessment with a 25,857-Parameter CNN: Capacity Is Not the Limiting
Factor. *Magnetic Resonance Imaging*. 2026;110859.
https://doi.org/10.1016/j.mri.2026.110859

---

## The model

| | |
|---|---|
| Total parameters | 25,857 |
| Trainable parameters | 25,633 |
| Non-trainable | 224 (batch-normalisation running statistics) |
| Input | 20 axial slices per volume, 128 × 128, normalised to [0, 255] |
| Architecture | 3 × (conv 3×3 → batch norm → ReLU → 2×2 max pool), 16/32/64 filters; global average pooling; dense 32 ReLU; dropout 0.6; dense 1 sigmoid |
| Training | Adam 1e-3, binary cross-entropy, batch 64, 40 epochs, early stopping patience 10 |
| CPU inference | 86 ms per subject, single-threaded |

## Results

**ABIDE I, in-domain** — StratifiedGroupKFold, 5 folds × 10 repeats, 50 fits.
Values are means ± SD across fits.

| | AUROC | AUPRC |
|---|---|---|
| Lightweight CNN | 0.898 ± 0.050 | 0.644 ± 0.141 |
| Random forest on image quality metrics | 0.876 ± 0.068 | 0.602 ± 0.138 |

Chance AUPRC is 0.061 at the cohort prevalence of 6.1%, so the network's lift
is 10.6×. The difference from the random forest is not significant: a paired
subject-level bootstrap gives +0.032 AUROC, 95% CI [−0.024, +0.095].

**MR-ART, zero-shot** — 327 scans, no adaptation, frozen weights.

| | value |
|---|---|
| AUROC | 0.897 (95% CI 0.863–0.929) |
| AUPRC | 0.936 (95% CI 0.912–0.957), chance 0.606 |
| F1 at the inherited 0.5 threshold | 0.717 |
| F1 after recalibration on 10 labelled target subjects | 0.822 ± 0.048 |

Intervals are subject-level cluster bootstraps.

**What bounds these numbers.** Site identity alone, with no image data,
predicts ABIDE quality labels at AUROC 0.848 — most multi-site quality
classifiers are partly recognising scanners. Within site, where that route is
removed by construction, the network retains 0.826 against 0.500 for the
site-only control. Leave-one-site-out AUROC is 0.791 for the network and 0.786
for the metric-based classifier. Agreement between the two human raters is
Cohen's kappa 0.21, which bounds what any model trained on these labels can
achieve.

**Capacity.** Under a protocol matched across architectures, the network falls
0.046 AUROC short of ResNet-50 at 1/912th of its parameters, and exceeds
EfficientNet-B0 and MobileNetV3-Small by 0.049 and 0.068 with bootstrap
intervals excluding zero.

---

## Repository layout

```
code/      slice extraction and the analysis scripts
cohort/    subject lists, labels, rater notes, acquisition geometry, exclusions
models/    the trained model (.keras) and its normalisation parameters
results/   the output of each analysis script
```

## What produced what

| script | what it produces in the paper |
|---|---|
| `01_extract_slices.py` | the 20 × 128 × 128 input volumes |
| `G1_site_stratified.py` | within-site AUROC, Table 1 |
| `G2_stratified_baselines.py` | Table 2 |
| `G3_stratified_audit.py` | Supplementary Table S4, paired differences |
| `B1_intervals_and_protocol.py` | Tables 1, 2 and 4 intervals; Table 6 paired differences |
| `B2_leave_one_site_out_cnn.py` | leave-one-site-out AUROC, Figure 3b |
| `B3_prevalence_recalibration.py` | Table 5, Supplementary Tables S5 and S6 |
| `B5_interrater_kappa.py` | inter-rater agreement, kappa 0.21 |
| `M5_cpu_latency.py` | CPU inference latency |

Each writes its output to `results/` under its own prefix.

## Running the model on a new scan

The model is a full Keras archive, so it loads without any code from this
repository:

```python
from tensorflow import keras
model = keras.models.load_model("models/abide_cnn_v4.keras")
model.summary()          # 25,857 parameters, 25,633 trainable
```

Inputs are 20 axial slices per volume, resized to 128 × 128 and normalised as
specified in `models/abide_cnn_v4_norm.json`. `code/01_extract_slices.py` is
the procedure used to produce them from NIfTI volumes.

## Reproducing the analyses

The analysis scripts recompute metrics from stored intermediate results; none
needs a GPU. Random seed 42 throughout, with repeat *r* using
`random_state = 42 + r`.

Scripts were run in Google Colab and their paths reflect that environment, so
they will need adjusting to run elsewhere. They are provided as the code that
produced the reported values rather than as a packaged pipeline.

Analyses reported at submission used TensorFlow 2.20.0 under Python 3.13.15;
those added in revision used TensorFlow 2.21.0 under Python 3.13.16. Training
used an NVIDIA A100; CPU latency was measured single-threaded on an Intel Xeon
at 2.20 GHz, as a graph-compiled forward pass, median of 30 timed calls after
five warm-ups.

## Data

Neither dataset is redistributed. Both retain their own terms of use.

- **ABIDE I** — http://fcon_1000.projects.nitrc.org/indi/abide/
- **MR-ART** — https://openneuro.org/datasets/ds004173

Quality labels for ABIDE come from the manual ratings distributed with the
dataset, using agreement between two raters. No image quality metric was used
in constructing the labels.

## Citation

```bibtex
@article{kaur2026lightweight,
  title   = {Cross-Dataset Structural Brain MRI Quality Assessment with a
             25,857-Parameter CNN: Capacity Is Not the Limiting Factor},
  author  = {Tajinder Kaur, Sikander Singh Cheema and Lakhwinder Kaur},
  journal = {Magnetic Resonance Imaging},
  year    = {2027},
  volume   = {137},
  doi     = {10.1016/j.mri.2026.110859}
}
```

## Licence

Code released under the MIT License.
