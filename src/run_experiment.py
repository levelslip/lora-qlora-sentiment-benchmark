#!/usr/bin/env python3
"""Controlled LoRA vs QLoRA sentiment classification benchmark runner."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

MODELS: dict[str, dict] = {
    "distilbert-base": {
        "slug": "distilbert_base",
        "hf_id": "distilbert/distilbert-base-uncased",
        "arch": "encoder",
        "targets": ["q_lin", "v_lin"],
        "gated": False,
    },
    "bert-base": {
        "slug": "bert_base",
        "hf_id": "google-bert/bert-base-uncased",
        "arch": "encoder",
        "targets": ["query", "value"],
        "gated": False,
    },
    "roberta-base": {
        "slug": "roberta_base",
        "hf_id": "FacebookAI/roberta-base",
        "arch": "encoder",
        "targets": ["query", "value"],
        "gated": False,
    },
    "opt-1.3b": {
        "slug": "opt_1_3b",
        "hf_id": "facebook/opt-1.3b",
        "arch": "decoder",
        "targets": ["q_proj", "v_proj"],
        "gated": False,
    },
    "llama-3.2-1b": {
        "slug": "llama_3_2_1b",
        "hf_id": "meta-llama/Llama-3.2-1B",
        "arch": "decoder",
        "targets": ["q_proj", "v_proj"],
        "gated": True,
    },
}

DATASETS: dict[str, dict] = {
    "sst2": {
        "hf_id": "stanfordnlp/sst2",
        "splits": {
            "train": "data/train-00000-of-00001.parquet",
            "eval": "data/validation-00000-of-00001.parquet",
        },
        "eval_split": "validation",
        "text_col": "sentence",
        "max_length": 128,
    },
    "imdb": {
        "hf_id": "stanfordnlp/imdb",
        "splits": {
            "train": "plain_text/train-00000-of-00001.parquet",
            "eval": "plain_text/test-00000-of-00001.parquet",
        },
        "eval_split": "test",
        "text_col": "text",
        "max_length": 512,
    },
}

METHODS: tuple[str, ...] = ("lora", "qlora")
SEEDS: tuple[int, ...] = (42, 123, 456)

EPOCHS = 3
EFFECTIVE_BATCH_SIZE = 16
LR = 2e-4
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

IGNORE_MODEL_PATTERNS = ["*.h5", "*.msgpack", "*.ot", "*.tflite", "*.onnx*", "coreml/*", "original/*"]
DRIVE_RESULTS_DIR = Path("/content/drive/MyDrive/skripsi_results")


@dataclass(frozen=True)
class RuntimeEnv:
    """Resolved CUDA hardware and Hugging Face / storage configuration."""

    gpu_name: str
    gpu_slug: str
    vram_gb: float
    bf16_supported: bool
    in_colab: bool
    base_save_dir: Path
    save_dir: Path
    pred_dir: Path


def slugify_gpu(name: str) -> str:
    """Convert GPU device string into a filesystem-safe slug."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "unknown_gpu"


def expand_models(selection: Sequence[str] | str) -> list[str]:
    """Expand 'all', 'encoder', 'decoder', or explicit model names in canonical order."""
    items = [selection] if isinstance(selection, str) else list(selection)
    tokens = {item.strip().lower() for item in items if item.strip()}
    if not tokens or "all" in tokens:
        return list(MODELS.keys())
    valid_groups = {"encoder", "decoder"}
    unknown = tokens - set(MODELS.keys()) - valid_groups
    if unknown:
        raise ValueError(f"Unknown model(s): {sorted(unknown)}")
    return [
        name
        for name, spec in MODELS.items()
        if name in tokens or spec["arch"] in tokens
    ]


def expand_choices(selection: Sequence[str] | str, valid: tuple[str, ...], label: str) -> list[str]:
    """Expand 'all' or explicit choices while preserving canonical order."""
    items = [selection] if isinstance(selection, str) else list(selection)
    tokens = {item.strip().lower() for item in items if item.strip()}
    if not tokens or "all" in tokens:
        return list(valid)
    unknown = tokens - set(valid)
    if unknown:
        raise ValueError(f"Unknown {label}(s): {sorted(unknown)}")
    return [item for item in valid if item in tokens]


def resolve_batch_config(batch_size: int, grad_accum_steps: int | None) -> tuple[int, int]:
    """Resolve micro-batch and gradient accumulation while enforcing effective batch size = 16."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if grad_accum_steps is None:
        if EFFECTIVE_BATCH_SIZE % batch_size != 0:
            raise ValueError(
                f"batch_size={batch_size} must divide {EFFECTIVE_BATCH_SIZE} when grad_accum_steps is omitted."
            )
        grad_accum_steps = EFFECTIVE_BATCH_SIZE // batch_size
    if batch_size * grad_accum_steps != EFFECTIVE_BATCH_SIZE:
        raise ValueError(
            f"Effective batch size must equal {EFFECTIVE_BATCH_SIZE}, got {batch_size * grad_accum_steps}."
        )
    return batch_size, grad_accum_steps


def resolve_runtime_env(
    results_dir: Path | None = None,
    auto_mount_drive: bool = True,
) -> RuntimeEnv:
    """Inspect CUDA device and prepare GPU-isolated output directories."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable.")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_slug = slugify_gpu(gpu_name)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_supported = torch.cuda.is_bf16_supported()

    try:
        import google.colab  # noqa: F401
        in_colab = True
    except ImportError:
        in_colab = False

    if results_dir is not None:
        base_save_dir = Path(results_dir)
    elif os.environ.get("RESULTS_DIR"):
        base_save_dir = Path(os.environ["RESULTS_DIR"])
    elif in_colab and auto_mount_drive:
        try:
            from google.colab import drive
            if not Path("/content/drive/MyDrive").exists():
                drive.mount("/content/drive")
            base_save_dir = DRIVE_RESULTS_DIR
        except Exception as exc:
            print(f"[WARNING] Drive mount failed ({exc}); using ./results.")
            base_save_dir = Path("./results")
    else:
        base_save_dir = Path("./results")

    save_dir = base_save_dir / gpu_slug
    pred_dir = save_dir / "predictions"
    save_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    return RuntimeEnv(
        gpu_name=gpu_name,
        gpu_slug=gpu_slug,
        vram_gb=vram_gb,
        bf16_supported=bf16_supported,
        in_colab=in_colab,
        base_save_dir=base_save_dir,
        save_dir=save_dir,
        pred_dir=pred_dir,
    )


def ensure_hf_auth(needs_auth: bool) -> str | None:
    """Authenticate to Hugging Face via HF_TOKEN env var, Colab secret, or cached session."""
    from huggingface_hub import login, whoami

    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("hf")
        except Exception:
            token = None

    if token:
        login(token=token, add_to_git_credential=False)
        return whoami()["name"]

    try:
        return whoami()["name"]
    except Exception as exc:
        if needs_auth:
            raise ValueError("HF_TOKEN required for gated model(s).") from exc
        return None


def load_completed_keys(save_dir: Path) -> set[tuple[str, str, str, int]]:
    """Collect completed (model, dataset, method, seed) tuples under save_dir."""
    done: set[tuple[str, str, str, int]] = set()
    files = sorted(save_dir.glob("*_runs.jsonl"))
    if (save_dir / "runs.jsonl").exists():
        files.append(save_dir / "runs.jsonl")
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done.add((rec["model"], rec["dataset"], rec["method"], int(rec["seed"])))
    return done


def append_jsonl_sync(path: Path, record: dict) -> None:
    """Append a single JSON record and flush/fsync to persistent storage immediately."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_tokenized_dataset(ds_name: str, tokenizer):
    """Download dataset parquet splits and tokenize train/eval splits once."""
    import pandas as pd
    from datasets import Dataset

    spec = DATASETS[ds_name]
    base_hf = f"hf://datasets/{spec['hf_id']}/"
    raw_train = pd.read_parquet(base_hf + spec["splits"]["train"])
    raw_eval = pd.read_parquet(base_hf + spec["splits"]["eval"])

    text_col = spec["text_col"]
    max_len = spec["max_length"]

    def tok_fn(batch):
        return tokenizer(batch[text_col], truncation=True, max_length=max_len)

    train_ds = Dataset.from_pandas(
        raw_train[[text_col, "label"]].reset_index(drop=True),
        preserve_index=False,
    ).map(tok_fn, batched=True, remove_columns=[text_col])
    eval_ds = Dataset.from_pandas(
        raw_eval[[text_col, "label"]].reset_index(drop=True),
        preserve_index=False,
    ).map(tok_fn, batched=True, remove_columns=[text_col])
    return train_ds, eval_ds


def build_peft_model(
    local_model_dir: str,
    target_modules: list[str],
    method: str,
    pad_token_id: int,
    grad_ckpt: bool,
):
    """Load base weights offline from cache and attach uniform LoRA adapters."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if method == "qlora":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
            llm_int8_skip_modules=["classifier", "pre_classifier", "score"],
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            local_model_dir,
            num_labels=2,
            quantization_config=bnb_cfg,
            device_map="auto",
            local_files_only=True,
        )
        model.config.pad_token_id = pad_token_id
        if getattr(model.config, "use_cache", None) is not None:
            model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            local_model_dir,
            num_labels=2,
            dtype=compute_dtype,
            local_files_only=True,
        )
        model.config.pad_token_id = pad_token_id
        if getattr(model.config, "use_cache", None) is not None:
            model.config.use_cache = False
        if grad_ckpt:
            model.gradient_checkpointing_enable()

    peft_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, compute_dtype, trainable, total


def compute_metrics(eval_pred) -> dict[str, float]:
    """Compute Accuracy, Macro-Precision, Macro-Recall, and Macro-F1."""
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"accuracy": acc, "precision": p, "recall": r, "macro_f1": f1}


def run_single_seed(
    env: RuntimeEnv,
    model_name: str,
    ds_name: str,
    method: str,
    seed: int,
    local_model_dir: str,
    tokenizer,
    base_train_ds,
    base_eval_ds,
    batch_size: int,
    grad_accum_steps: int,
    grad_ckpt: bool,
    max_train_samples: int | None,
    max_eval_samples: int | None,
) -> dict:
    """Train and evaluate one (model, dataset, method, seed) configuration."""
    import numpy as np
    import torch
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

    spec = MODELS[model_name]
    ds_spec = DATASETS[ds_name]
    set_seed(seed)

    tr_ds = base_train_ds.shuffle(seed=seed)
    ev_ds = base_eval_ds
    if max_train_samples is not None:
        tr_ds = tr_ds.select(range(min(max_train_samples, len(tr_ds))))
    if max_eval_samples is not None:
        ev_ds = ev_ds.select(range(min(max_eval_samples, len(ev_ds))))

    model, compute_dtype, trainable, total = build_peft_model(
        local_model_dir=local_model_dir,
        target_modules=spec["targets"],
        method=method,
        pad_token_id=tokenizer.pad_token_id,
        grad_ckpt=grad_ckpt,
    )

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    sampling_kwargs = (
        {"train_sampling_strategy": "group_by_length"}
        if "train_sampling_strategy" in ta_params
        else {"group_by_length": True}
    )
    args = TrainingArguments(
        output_dir=f"outputs/{env.gpu_slug}/{model_name}_{ds_name}_{method}_seed{seed}",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=LR,
        seed=seed,
        fp16=compute_dtype == torch.float16,
        bf16=compute_dtype == torch.bfloat16,
        logging_steps=100,
        eval_strategy="no",
        save_strategy="no",
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        **sampling_kwargs,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=ev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    train_res = trainer.train()
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    e0 = time.perf_counter()
    pred_out = trainer.predict(ev_ds, metric_key_prefix="eval")
    torch.cuda.synchronize()
    eval_sec = time.perf_counter() - e0
    metrics = pred_out.metrics

    y_pred = np.argmax(pred_out.predictions, axis=-1).astype(np.uint8)
    y_true = np.asarray(pred_out.label_ids, dtype=np.uint8)
    pred_file = env.pred_dir / f"{model_name}_{ds_name}_{method}_seed{seed}.npz"
    np.savez_compressed(pred_file, y_pred=y_pred, y_true=y_true)

    rec = {
        "model": model_name,
        "arch": spec["arch"],
        "dataset": ds_name,
        "method": method,
        "gpu_name": env.gpu_name,
        "seed": seed,
        "max_length": ds_spec["max_length"],
        "lora_r": LORA_R,
        "epochs": EPOCHS,
        "batch_size": batch_size * grad_accum_steps,
        "lr": LR,
        "train_samples": len(tr_ds),
        "eval_samples": len(ev_ds),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 4),
        "peak_gpu_memory_mb": round(peak_mem_mb, 2),
        "training_time_sec": round(train_sec, 2),
        "throughput_samples_per_sec": round((len(tr_ds) * EPOCHS) / train_sec, 2),
        "accuracy": round(metrics["eval_accuracy"], 4),
        "precision": round(metrics["eval_precision"], 4),
        "recall": round(metrics["eval_recall"], 4),
        "macro_f1": round(metrics["eval_macro_f1"], 4),
        "train_loss": round(train_res.training_loss, 4),
        "eval_loss": round(metrics["eval_loss"], 4),
        "eval_samples_per_sec": round(len(ev_ds) / eval_sec, 2),
    }

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def summarize_results(save_dir: Path):
    """Load saved *_runs.jsonl under save_dir and aggregate mean/std per scenario."""
    import pandas as pd

    rows = []
    for path in sorted(save_dir.glob("*_runs.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(
        subset=["model", "dataset", "method", "seed"],
        keep="last",
    )
    return (
        df.groupby(["model", "dataset", "method"], sort=False)[
            [
                "accuracy", "precision", "recall", "macro_f1",
                "peak_gpu_memory_mb", "training_time_sec", "throughput_samples_per_sec",
                "trainable_params", "trainable_pct",
            ]
        ]
        .agg(["mean", "std"])
        .round(4)
    )


def run_suite(
    models: Sequence[str] | str = ("all",),
    datasets: Sequence[str] | str = ("all",),
    methods: Sequence[str] | str = ("all",),
    seeds: Iterable[int] = SEEDS,
    batch_size: int = 16,
    grad_accum_steps: int | None = None,
    results_dir: Path | None = None,
    auto_mount_drive: bool = True,
    grad_ckpt: bool = False,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    dry_run: bool = False,
):
    """Execute selected benchmark runs sequentially with per-seed auto-resume."""
    selected_models = expand_models(models)
    selected_datasets = expand_choices(datasets, tuple(DATASETS.keys()), "dataset")
    selected_methods = expand_choices(methods, METHODS, "method")
    selected_seeds = [int(s) for s in seeds]
    micro_bs, accum = resolve_batch_config(batch_size, grad_accum_steps)

    if dry_run:
        plan = [
            (m, ds, meth, s)
            for m in selected_models
            for ds in selected_datasets
            for meth in selected_methods
            for s in selected_seeds
        ]
        print(f"DRY RUN: {len(plan)} runs | micro_bs={micro_bs} | grad_accum={accum}")
        return plan

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    env = resolve_runtime_env(results_dir=results_dir, auto_mount_drive=auto_mount_drive)
    needs_auth = any(MODELS[m]["gated"] for m in selected_models)
    hf_user = ensure_hf_auth(needs_auth)
    done = load_completed_keys(env.save_dir)

    print(
        f"GPU: {env.gpu_name} ({env.vram_gb:.1f} GB, BF16={env.bf16_supported}, slug={env.gpu_slug})\n"
        f"Save dir: {env.save_dir} | HF user: {hf_user or 'public'} | Existing runs: {len(done)}"
    )

    for model_name in selected_models:
        spec = MODELS[model_name]
        pending_for_model = [
            (ds_name, method, seed)
            for ds_name in selected_datasets
            for method in selected_methods
            for seed in selected_seeds
            if (model_name, ds_name, method, seed) not in done
        ]
        if not pending_for_model:
            print(f"[SKIP MODEL] {model_name}: all selected runs already recorded.")
            continue

        local_model_dir = snapshot_download(
            repo_id=spec["hf_id"],
            ignore_patterns=IGNORE_MODEL_PATTERNS,
        )
        tokenizer = AutoTokenizer.from_pretrained(local_model_dir, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        for ds_name in selected_datasets:
            pending_for_ds = [
                (method, seed)
                for method in selected_methods
                for seed in selected_seeds
                if (model_name, ds_name, method, seed) not in done
            ]
            if not pending_for_ds:
                print(f"[SKIP DATASET] {model_name} | {ds_name}: all selected runs recorded.")
                continue

            train_ds, eval_ds = load_tokenized_dataset(ds_name, tokenizer)
            for method in selected_methods:
                results_file = env.save_dir / f"{spec['slug']}_{ds_name}_{method}_runs.jsonl"
                for idx, seed in enumerate(selected_seeds, 1):
                    key = (model_name, ds_name, method, seed)
                    if key in done:
                        print(f"[SKIP] {model_name} | {ds_name} | {method} | seed={seed}")
                        continue
                    print(f"[RUN {idx}/{len(selected_seeds)}] {model_name} | {ds_name} | {method} | seed={seed}")
                    rec = run_single_seed(
                        env=env,
                        model_name=model_name,
                        ds_name=ds_name,
                        method=method,
                        seed=seed,
                        local_model_dir=local_model_dir,
                        tokenizer=tokenizer,
                        base_train_ds=train_ds,
                        base_eval_ds=eval_ds,
                        batch_size=micro_bs,
                        grad_accum_steps=accum,
                        grad_ckpt=grad_ckpt,
                        max_train_samples=max_train_samples,
                        max_eval_samples=max_eval_samples,
                    )
                    append_jsonl_sync(results_file, rec)
                    done.add(key)
                    print(
                        f"  -> F1={rec['macro_f1']:.4f} | Acc={rec['accuracy']:.4f} "
                        f"| VRAM={rec['peak_gpu_memory_mb']:.1f} MB | Time={rec['training_time_sec']:.1f}s"
                    )

    return summarize_results(env.save_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LoRA vs QLoRA benchmark experiments.")
    parser.add_argument("--models", nargs="+", default=["all"], help="all, encoder, decoder, or model names.")
    parser.add_argument("--datasets", nargs="+", default=["all"], help="all, sst2, or imdb.")
    parser.add_argument("--methods", nargs="+", default=["all"], help="all, lora, or qlora.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--no-drive", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    summary = run_suite(
        models=args.models,
        datasets=args.datasets,
        methods=args.methods,
        seeds=args.seeds,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        results_dir=args.results_dir,
        auto_mount_drive=not args.no_drive,
        grad_ckpt=args.grad_ckpt,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        dry_run=args.dry_run,
    )
    if not args.dry_run and not summary.empty:
        print("\n=== Summary ===")
        print(summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
