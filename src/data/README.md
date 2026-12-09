# MNIST Data Pipeline (`src/data`)

This module provides direct, reproducible PyTorch access to the local extracted MNIST IDX files without re-downloading or duplicating dataset storage.

## Data Flow

1. **Raw Acquisition (Module 1, optional if already present):**
   - [`download_mnist.py`](download_mnist.py) fetches the 4 `.gz` archives into `data/mnist/raw/` (skips existing files).
   - [`extract_mnist.py`](extract_mnist.py) decompresses them into `data/mnist/idx/` (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`).
   - [`inspect_idx.py`](inspect_idx.py) inspects headers and single raw samples.
2. **IDX Parsing & Validation ([`idx_io.py`](idx_io.py)):**
   - Validates IDX magic numbers (`2051` for images, `2049` for labels), header dimensions, exact payload byte lengths, and label bounds `[0, 9]`.
3. **Configurable Preprocessing ([`preprocessing.py`](preprocessing.py)):**
   - Converts raw `(28, 28)` `uint8` NumPy arrays to `(1, H, W)` `torch.float32` tensors.
   - Optionally compresses `28×28` inputs to `14×14` via configurable interpolation or pooling.
   - Applies configurable pixel scaling/normalization.
4. **PyTorch Dataset & DataLoaders ([`mnist_dataset.py`](mnist_dataset.py), [`datamodule.py`](datamodule.py)):**
   - `MNISTIDXDataset` reads either the `60,000`-sample training split (`train=True`) or the `10,000`-sample test split (`train=False`).
   - `create_mnist_dataloaders` / `create_mnist_dataloaders_from_config` splits **only** the `60,000`-sample training split into disjoint `train` and `val` subsets using `torch.Generator().manual_seed(split_seed)`, keeping the `10,000`-sample test split strictly isolated.

## Configuration Parameters (`configs/mnist.yaml`)

| Key | Supported Values | Provisional Default | Paper Verification Status |
|---|---|---|---|
| `data.image_size` | `28`, `14` | `14` | `14×14` reported in main paper; `28×28` is native MNIST |
| `data.resize_method` | `bilinear`, `bicubic`, `nearest`, `area`, `avg_pool`, `max_pool` | `bilinear` | **Provisional** — compression method TBD in Supplementary Note II |
| `data.normalization` | `none`, `zero_one`, `neg_one_one`, `standardize` | `zero_one` | **Provisional** — scaling/normalisation TBD in Supplementary Note II |
| `data.norm_mean`, `data.norm_std` | floats (`norm_std > 0`) | `0.1307`, `0.3081` | **Provisional** — standard MNIST values, not paper-verified |
| `data.val_fraction` | `[0.0, 1.0)` | `0.1` | **Provisional** — train/val split TBD in Supplementary Note II |
| `data.split_seed`, `data.shuffle_seed` | non-negative `int` | `42` | Engineering reproducibility setting |
| `data.batch_size` | positive `int` | `64` | **Provisional** — batch size TBD in Supplementary Note II |
| `data.shuffle_train` | `true`, `false` | `true` | Validation and test loaders always keep `shuffle=False` |
| `data.num_workers` | `int >= 0` | `0` | Engineering setting (uses `seed_worker` when `> 0`) |
| `data.pin_memory` | `true`, `false` | `false` | Engineering setting |

## Provisional Assumptions & Scientific Integrity

- The primary paper states MNIST images are compressed from `28×28` to `14×14`, but does **not** specify the exact downsampling operator, pixel scaling, validation split, or batch size in the main text.
- All default choices (`resize_method="bilinear"`, `normalization="zero_one"`, `val_fraction=0.1`, `batch_size=64`) are **provisional implementation defaults** and must not be cited as verified paper parameters until checked against **Supplementary Note II** and **Supplementary Figs. S22–S24**.

## Execution & Verification Commands

```powershell
# Inspect DataLoader shapes and sample ranges from configs/mnist.yaml
.\.venv\Scripts\python.exe -c "from src.data import create_mnist_dataloaders_from_config; loaders = create_mnist_dataloaders_from_config(); x, y = next(iter(loaders.train)); print('train:', len(loaders.train.dataset), 'val:', len(loaders.val.dataset), 'test:', len(loaders.test.dataset), 'batch:', tuple(x.shape), x.dtype, float(x.min()), float(x.max()), y.dtype)"

# Run Module 2 data pipeline unit tests
.\.venv\Scripts\python.exe -m unittest tests.test_mnist_pipeline -v
```
