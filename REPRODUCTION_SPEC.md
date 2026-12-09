# Reproduction Specification: MoS₂ RRAM-Based CNN for MNIST Classification

This document records the exact architectural, algorithmic, and physical device parameters required to reproduce and extend the target study. All unverified entries are marked `TBD — verify against paper/supplementary information` and must be populated directly from the source paper or its supplementary material before implementation.

> **Important Note on Verification Status:** Parameters populated below from the primary paper are **reported in the main paper, not independently reproduced**. Detailed CNN simulation information is referenced in **Supplementary Note II** and **Supplementary Figs. S22–S24** and must be examined before claiming exact reproduction.

---

## 1. Source Paper and References

- **Primary Paper Title:** Wafer-scale solution-processed 2D material analog resistive memory array for memory-based computing *(reported in main paper)*
- **Authors:** `TBD — verify against paper/supplementary information`
- **Venue / Journal & Year:** Nature Communications, 2022 *(reported in main paper)*
- **DOI / URL:** `10.1038/s41467-022-30519-w` *(reported in main paper)*
- **Supplementary Information / Dataset Links:** Detailed CNN simulation information is referenced in **Supplementary Note II** and **Supplementary Figs. S22–S24** (`TBD — verify against paper/supplementary information`; must be examined before claiming exact reproduction)
- **Related Prior Work / Simulator References:** `TBD — verify against paper/supplementary information`

---

## 2. CNN Architecture

- **Network Topology / Layer Sequence:** `CN1 (Convolutions + Pooling + ReLU) -> FC1 (VMM + ReLU) -> FC2 (VMM + Softmax)` *(Fig. 4g & Supplementary Table I)*; unresolved discrepancy: Fig. 4g depicts `28×28` compressed to `14×14` (`~8×8` conv maps → `~4×4` pooled maps), whereas Supplementary Table I lists `CN: (7×7, 5, 1)` and `FC: 30×605` (`5 × 11 × 11 = 605`).
- **Input Dimensions:** `28×28` compressed to `14×14` *(main text & Fig. 4g)*; CNN simulation uses `3`-bit input image resolution *(Supplementary Note II, p. 22)*.
- **Convolutional Layers (kernel size, stride, padding, channels):** Five `7×7` filters, `1` input channel *(Fig. 4g & Supplementary Table I: `CN: (7×7, 5, 1)`)*. Stride and padding: `TBD — verify against Refs. 6–7` (see `605`-dim discrepancy above).
- **Pooling Layers (type, kernel size, stride):** Max-pooling layer (`CN: Convolution Layer + Max-pool Layer`, *Fig. 4g & Supplementary Table I*); exact kernel size/stride: `TBD — verify against Refs. 6–7`.
- **Fully Connected / Classification Layers:** Two fully connected layers: `FC1` with `30` hidden neurons, `FC2` (`SM`) with `10` outputs *(Fig. 4g & Supplementary Table I: `FC: 30×605`, `SM: 10×30`)*.
- **Activation Functions:** `ReLU` after `CN1` and `FC1`; `Softmax` after `FC2` *(Fig. 4g & Supplementary Table I)*.
- **Bias Usage (enabled/disabled, mapped to RRAM or ideal):** `TBD — verify against paper/supplementary information`
- **Normalisation / Regularisation Layers (e.g., BatchNorm, Dropout):** `TBD — verify against paper/supplementary information`
- **Total Trainable Parameters:** `TBD — verify against paper/supplementary information`

---

## 3. Dataset and Preprocessing

- **Dataset:** MNIST *(reported in main paper)*
- **Train / Validation / Test Split:** Main text specifies training with `50,000` images (leaving `10,000` from the `60,000` MNIST train set, plus `10,000` MNIST test images); exact train/validation handling: `TBD — verify against paper/supplementary information`
- **Input Image Resolution / Resizing:** 28×28 compressed to 14×14 *(reported in main paper, not independently reproduced)*; compression/resizing method: `TBD — verify against paper/supplementary information`
- **Pixel Intensity Scaling / Normalisation:** `TBD — verify against paper/supplementary information`
- **Data Augmentation (if any):** `TBD — verify against paper/supplementary information`
- **Batch Size & Shuffling:** `TBD — verify against paper/supplementary information`

---

## 4. Ideal Training Methodology

- **Loss Function:** `TBD — verify against paper/supplementary information`
- **Optimizer (type and hyperparameters):** `TBD — verify against paper/supplementary information`
- **Learning Rate & Schedule:** `TBD — verify against paper/supplementary information`
- **Number of Epochs:** 100 epochs *(reported in main paper, not independently reproduced)*
- **Weight Initialization Scheme:** `TBD — verify against paper/supplementary information`
- **Precision (e.g., FP32):** `TBD — verify against paper/supplementary information`
- **Random Seed(s) / Number of Trials:** `TBD — verify against paper/supplementary information`
- **Reported Baseline Accuracy (GPU-trained CNN):** 98.24% *(reported in main paper, not independently reproduced)*

---

## 5. RRAM Device Characteristics

- **Device Material Stack & Architecture:** MoS₂-based analog resistive memory; flake size used for the reported CNN experiment: 0.48 µm *(reported in main paper, not independently reproduced)*; full stack details: `TBD — verify against paper/supplementary information`
- **Operating Mechanism:** `TBD — verify against paper/supplementary information`
- **Conductance Range ($G_{\min}$, $G_{\max}$, On/Off Ratio):** `TBD — verify against paper/supplementary information`
- **Number of Conductance States ($N_{\text{states}}$ / Pulse Count):**
  - Fig. 4e (`0.48 µm` incremental P–D): `50` potentiation pulses, `51` depression markers, on/off ratio `~10` *(main paper & digitisation)*.
  - Fig. S22 (`20`-device variability plot): `90` identical reset pulses (`-1.7 V / 100 ns`, read `0.6 V`), `2×` conductance change, discretized into `9` states *(SI Note II, p. 23)*.
  - CNN simulation: RRAM conductance divided into `16` discrete states with `4`-bit kernel / `3`-bit input resolution *(SI Note II, p. 22)*.
- **Potentiation Pulse Conditions (amplitude, width, compliance):** 1.0–1.75 V, 15 mV increments, 100 ns pulse width *(reported in main paper, not independently reproduced)*; compliance current: `TBD — verify against paper/supplementary information`
- **Depression Pulse Conditions (amplitude, width, compliance):** −1.5 to −2.25 V, 15 mV increments, 500 ns pulse width *(reported in main paper, not independently reproduced)*; compliance current: `TBD — verify against paper/supplementary information`
- **Read Voltage ($V_{\text{read}}$):** `TBD — verify against paper/supplementary information`
- **Digitisation Source (figure numbers / raw tables):** `TBD — verify against paper/supplementary information`

---

## 6. Conductance Update Model

- **Potentiation Update Equation / Functional Form:** `TBD — verify against paper/supplementary information`
- **Depression Update Equation / Functional Form:** `TBD — verify against paper/supplementary information`
- **Nonlinearity Factors ($\alpha_p$, $\alpha_d$ or $\nu_p$, $\nu_d$):** `TBD — verify against paper/supplementary information`
- **Asymmetry Definition:** `TBD — verify against paper/supplementary information`
- **Pulse-Count vs. Continuous Conductance Approximation:** `TBD — verify against paper/supplementary information`
- **Fitting Procedure & Goodness-of-Fit Metrics:** `TBD — verify against paper/supplementary information`
- **Training Update Rule (e.g., Manhattan / sign-based / pulse-quantized backpropagation):** `TBD — verify against paper/supplementary information`

---

## 7. Weight-to-Conductance Mapping

- **Synaptic Weight Representation (e.g., differential pair $W \propto G^+ - G^-$ or single-device with offset):** `TBD — verify against paper/supplementary information`
- **Scaling Factor / Weight Clipping Range:** `TBD — verify against paper/supplementary information`
- **Mapping Between Floating-Point Gradient and Conductance Pulses:** `TBD — verify against paper/supplementary information`
- **Handling of Biases (hardware-mapped vs. digital/ideal):** `TBD — verify against paper/supplementary information`
- **Inference vs. In-Situ Training Mapping:** `TBD — verify against paper/supplementary information`

---

## 8. Nonidealities

- **Cycle-to-Cycle (C2C) Variability:** `TBD — verify against paper/supplementary information`
- **Device-to-Device (D2D) Variability:** `TBD — verify against paper/supplementary information`
- **Read Noise (e.g., $1/f$, RTN, thermal):** `TBD — verify against paper/supplementary information`
- **Conductance Drift / Retention Loss:** `TBD — verify against paper/supplementary information`
- **Stuck-At Faults (stuck-at-$G_{\min}$ / stuck-at-$G_{\max}$) or Yield:** `TBD — verify against paper/supplementary information`
- **ADC / DAC Quantization & Bit Precision:** `TBD — verify against paper/supplementary information`
- **IR Drop / Parasitic Wire Resistance:** `TBD — verify against paper/supplementary information`

---

## 9. Flake-Size Investigation

- **Flake Sizes Discussed in Paper:** 0.48 µm, 1.20 µm, and 2.40 µm *(reported in main paper, not independently reproduced)*
- **Flake Size Used for Reported CNN Experiment:** 0.48 µm *(reported in main paper, not independently reproduced)*
- **Characterisation Method for Flake Dimensions:** `TBD — verify against paper/supplementary information`
- **Observed Dependence of Conductance / Nonlinearity / Variability on Flake Size:** `TBD — verify against paper/supplementary information`
- **Experimental vs. Extended / Simulated Flake-Size Conditions:** `TBD — verify against paper/supplementary information`

---

## 10. Evaluation Metrics

- **Reported Performance (Main Paper, Not Independently Reproduced):**
  - GPU-trained CNN: 98.24% *(reported in main paper, not independently reproduced)*
  - MoS₂ RRAM-based CNN: 98.02% *(reported in main paper, not independently reproduced)*
- **Primary Classification Metrics (e.g., top-1 test accuracy, per-epoch learning curves):** `TBD — verify against paper/supplementary information`
- **Device & Curve-Fitting Metrics (e.g., RMSE, $R^2$, nonlinearity $\alpha$, asymmetry):** `TBD — verify against paper/supplementary information`
- **Robustness / Variability Metrics (mean $\pm$ std across seeds/Monte Carlo runs):** `TBD — verify against paper/supplementary information`
- **Additional Metrics (e.g., confusion matrix, pulse count / energy proxy):** `TBD — verify against paper/supplementary information`

---

## 11. Assumptions and Deviations

- **Explicit Assumptions:** `TBD — verify against paper/supplementary information`
- **Deviations from Source Paper (if any):** `TBD — verify against paper/supplementary information`
- **Extension Scope Beyond Original Paper:** `TBD — verify against paper/supplementary information`
