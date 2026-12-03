# Node-Adaptive Spectral Graph Neural Networks via Multihop Homophily Profiles

Code for GramRoute.

## Setup

```bash
pip install -r requirements.txt
```

Datasets are downloaded automatically into `data/`.

## Usage

```bash
python run_models/gramroute.py --dataset roman_empire --split 0
```

- `--dataset`: `amazon_ratings`, `roman_empire`, `minesweeper`, `questions`, `computers`, `photo`, `cs`, `physics`
- `--split`: split index 0–9 (for `computers`, `photo`, `cs`, `physics` it sets the seed)
- `--mode`: `full` (default), `structural`, `semantic`, `bias_only`, `precise_full` (exact Gram matrices)

Hyperparameters are in `configs/gramroute.yaml` and can be overridden from the command line.
