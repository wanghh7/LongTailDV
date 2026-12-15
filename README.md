# Long-Tail Data Valuation in Real–Synthetic Mixtures

This repository implements the data valuation method described in the paper **"Finding Needles in the Haystack: Long-Tail Data Valuation in Real–Synthetic Mixtures"**.

## Code Structure

```
├── main_gradient.py    # Extract embeddings and model outputs for the NTK
├── main_valuation.py   # Compute the four terms in Eq. (4)
├── utils.py            # Load prepared data and compute MK-MMD
└── requirements.txt
```

## Usage

Install the dependencies with Python 3.10 or later.

```bash
python3 -m pip install -r requirements.txt
```

Prepare your dataset as described in Step 1, then run valuation from the repository root.

```bash
python3 main_valuation.py --data "data/<dataset>" --model "<checkpoint>"
```

Replace `<dataset>` with the prepared directory name and `<checkpoint>` with a Hugging Face model ID or a local checkpoint directory. 

## Data valuation

### Step 1. Prepare the Data

Download the sources for your task and place the raw files under `data/raw/<dataset>/`. Apply your task's preprocessing and divide training rows into disjoint contributors. Save the prepared inputs under `data/<dataset>/`.

- `contributors/*.csv` contains one file per contributor with `text,label,source` columns. Set `source` to `real` or `synthetic`. The filename identifies the contributor.
- `validation.csv` contains the reference texts in a `text` column. 
- `config.json` contains the `labels` list. For a sequence classifier, use the checkpoint's output order. For a causal LM classifier, set `verbalizers` to a list of distinct single-token strings in label order. The optional `prompt` contains `{text}` and defaults to the raw text.

### Step 2. Compute Model Features

`main_gradient.py` computes the per-sample gradient vectors and loss values required by different data valuation methods.

Features and run metadata are saved as `features.pt` and `run.json` under `runs/<dataset>/<backbone>/<run-id>/`.

### Step 3. Compute Data Valuation Scores

`main_valuation.py` computes data valuation scores for each data contributor. It prints the four terms in Eq. (4) for each contributor and saves them to `scores.json` in the run directory.

- `loss`
- `mmd`
- `ntk`
- `sample_complexity`