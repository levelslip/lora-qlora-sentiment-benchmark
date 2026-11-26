# LoRA vs QLoRA Sentiment Classification Benchmark

Controlled empirical benchmark comparing **LoRA** (16-bit BF16/FP16) and **QLoRA** (4-bit NF4 + double quantization) across encoder-only and decoder-only Transformers on English binary sentiment classification (`SST-2`, `IMDb`).

## Experimental Design (`5 × 2 × 2 × 3 = 60` Runs per GPU)

| Family | Model | HF Checkpoint | Target Modules | Datasets | Methods | Seeds |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Encoder-only | `distilbert-base` | `distilbert/distilbert-base-uncased` | `["q_lin", "v_lin"]` | `sst2`, `imdb` | `lora`, `qlora` | `42, 123, 456` |
| Encoder-only | `bert-base` | `google-bert/bert-base-uncased` | `["query", "value"]` | `sst2`, `imdb` | `lora`, `qlora` | `42, 123, 456` |
| Encoder-only | `roberta-base` | `FacebookAI/roberta-base` | `["query", "value"]` | `sst2`, `imdb` | `lora`, `qlora` | `42, 123, 456` |
| Decoder-only | `opt-1.3b` | `facebook/opt-1.3b` | `["q_proj", "v_proj"]` | `sst2`, `imdb` | `lora`, `qlora` | `42, 123, 456` |
| Decoder-only | `llama-3.2-1b` | `meta-llama/Llama-3.2-1B` | `["q_proj", "v_proj"]` | `sst2`, `imdb` | `lora`, `qlora` | `42, 123, 456` |

- **Fixed Hyperparameters**: `epochs=3`, effective `batch_size=16`, `lr=2e-4`, `lora_r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `max_length=128` (`sst2`) / `512` (`imdb`), `eval_strategy="no"`, `save_strategy="no"`.

## Structure

```text
.
├── src/
│   ├── __init__.py
│   └── run_experiment.py
├── notebooks/
│   ├── run_experiments.ipynb
│   └── analysis_and_statistics.ipynb
├── scripts/
│   └── run_notebook.py
├── requirements.txt
└── .env.example
```

## Usage

### CLI

```bash
pip install -r requirements.txt
export HF_TOKEN="hf_..."

# Run full 60-run suite on the current GPU
python3 src/run_experiment.py

# Filter models / datasets / methods or adjust micro-batch size while keeping effective batch_size=16
python3 src/run_experiment.py --models decoder --datasets imdb --methods qlora --batch-size 8
```

### Jupyter / Colab

Open `notebooks/run_experiments.ipynb` to configure and invoke `src.run_experiment.run_suite()`. Results are isolated per GPU under `results/<gpu_slug>/` (or Drive in Colab) and resumed automatically per completed seed from `*_runs.jsonl`.

### Statistical Analysis

Run `notebooks/analysis_and_statistics.ipynb` against collected `*_runs.jsonl` and `predictions/*.npz` files to generate summary tables, Shapiro-Wilk normality checks, Paired *t*-test / Wilcoxon signed-rank tests, McNemar's tests, and 300 DPI figures.
