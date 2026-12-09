# CNN Model Architecture (`src/models`)

This module implements `MoS2BaselineCNN`, a configurable PyTorch convolutional neural network matching the architecture reported in the primary paper (*Nature Communications* 2022, DOI: `10.1038/s41467-022-30519-w`) as closely as main-text information permits.

## Topology & Tensor Flow (Provisional Default Configuration)

Interpreted topology: **`Conv -> Activation -> [Optional Pool] -> Flatten -> FC(30) -> Activation -> FC(10)`**

> **Verification Notice:** This topology interpretation (`Conv -> Flatten -> FC(30) -> FC(10)`) and all provisional defaults below must be checked against **Supplementary Note II** and **Supplementary Figs. S22–S24** before claiming exact reproduction.

With the provisional defaults in [`configs/model_cnn.yaml`](../../configs/model_cnn.yaml) (`input_size=14`, `conv_stride=1`, `conv_padding=0`, `pooling_type="none"`, `conv_bias=True`, `fc_bias=True`):

| Stage / Layer | Operation | Output Tensor Shape | Weight Parameters | Bias Parameters | Trainable Params |
|---|---|---|---|---|---|
| Input | Grayscale compressed MNIST | `(B, 1, 14, 14)` | — | — | `0` |
| `conv1` | `Conv2d(1, 5, kernel_size=7, stride=1, padding=0)` | `(B, 5, 8, 8)` | `5 × 1 × 7 × 7 = 245` | `5` | `250` |
| `conv_act` | `ReLU()` *(provisional)* | `(B, 5, 8, 8)` | `0` | `0` | `0` |
| `pool` | *Disabled by default* (`pooling_type="none"`) | — | — | — | — |
| `flatten` | `Flatten()` | `(B, 320)` | `0` | `0` | `0` |
| `fc1` | `Linear(320, 30)` | `(B, 30)` | `320 × 30 = 9,600` | `30` | `9,630` |
| `fc_act` | `ReLU()` *(provisional)* | `(B, 30)` | `0` | `0` | `0` |
| `fc2` | `Linear(30, 10)` *(raw logits)* | `(B, 10)` | `30 × 10 = 300` | `10` | `310` |
| **Total** | | **`(B, 10)`** | **`10,145`** | **`45`** | **`10,190`** |

Spatial output dimensions are computed dynamically from `input_size`, `conv_kernel_size`, `conv_stride`, `conv_padding`, and optional pooling settings (`pool_kernel_size`, `pool_stride`) rather than hardcoded.

## Paper-Reported Values vs. Provisional Defaults

| Parameter | Value | Status |
|---|---|---|
| `in_channels` | `1` | MNIST grayscale input |
| `input_size` | `14` (`14×14`) | Reported in main paper (28×28 compressed to 14×14); also supports `28` |
| `conv_out_channels` | `5` | Reported in main paper (five filters) |
| `conv_kernel_size` | `7` (`7×7`) | Reported in main paper |
| `fc_hidden_dim` | `30` | Reported in main paper (30 hidden neurons) |
| `num_classes` | `10` | MNIST digit classes (`0–9`) |
| `conv_stride` | `1` | **Provisional default** — TBD in Supplementary Note II |
| `conv_padding` | `0` | **Provisional default** — TBD in Supplementary Note II |
| `conv_activation` / `fc_activation` | `"relu"` | **Provisional default** (`relu`, `sigmoid`, `tanh`, `leaky_relu`, `none`) — TBD |
| `pooling_type` | `"none"` | **Disabled by default** (`none`, `max`, `avg`) — TBD |
| `conv_bias` / `fc_bias` | `true` | **Provisional default** — TBD (hardware bias mapping unverified) |

## Verification Commands

```powershell
# Print layer-by-layer summary from configs/model_cnn.yaml
.\.venv\Scripts\python.exe -c "from src.models import build_cnn_from_config; m = build_cnn_from_config(); print(m.summary(batch_size=64).format_table())"

# Run Module 3 CNN unit tests
.\.venv\Scripts\python.exe -m unittest tests.test_cnn_model -v
```
