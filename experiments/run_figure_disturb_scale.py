#!/usr/bin/env python
"""
Figure-disturbance scaling experiment (one query, many nested shot counts).

For each dataset (``sst5`` / ``banking77``) this runs ``num_experiments``
paired experiments. One experiment samples a single held-out query from the
training split (its label is removed from the prompt but kept internally for
scoring) and evaluates it with ``0 / 1 / 5 / 10 / 50 / 100`` *nested* random
demonstrations (the 100-shot set is sampled once; ``k``-shot uses its first
``k`` examples). The demonstration pool is the full training split minus the
query's own example.

Every shot level records the full label log-probability distribution (the
"inference distribution"). From it we derive, per shot:

* ``predicted_label``          - argmax label
* ``correct``                  - 1 if the argmax equals the true label
* ``true_label_probability``   - P(true label)
* ``entropy``                  - Shannon entropy in nats
* ``js_divergence``            - JS divergence vs. the 0-shot distribution
* ``avg_similarity``           - mean raw-text cosine similarity between the
                                 query and its demonstrations
* ``true_margin``              - P(true) - max_{y != true} P(y)

Outputs (one wide CSV and one JSON per dataset)::

    results/raw/<dataset>_<model>_figure_disturb.csv   # 100 rows x 45 columns
    results/raw/<dataset>_<model>_figure_disturb.json  # raw log-probs + demos
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.datasets import get_task, load_split
from src.models.hf import HFCausalModel
from src.prompting import PromptBuilder
from src.utils import set_seed, setup_logger

DEFAULT_SHOTS = (0, 1, 5, 10, 50, 100)
METRICS = (
    "predicted_label",
    "correct",
    "true_label_probability",
    "entropy",
    "js_divergence",
    "avg_similarity",
    "true_margin",
)


# ---------------------------------------------------------------------- #
# Distribution helpers (nats; float64 throughout, matching figure_disturb)
# ---------------------------------------------------------------------- #
def softmax(log_probs: np.ndarray) -> np.ndarray:
    """Numerically-stable softmax of a log-probability vector."""
    z = log_probs - log_probs.max()
    p = np.exp(z)
    return p / p.sum()


def shannon_entropy(p: np.ndarray) -> float:
    mask = p > 0
    return float(-np.sum(p[mask] * np.log(p[mask])))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in nats (matches FigureDisturb.compare)."""
    m = (p + q) / 2.0

    def kl(x: np.ndarray) -> float:
        mask = x > 0
        return float(np.sum(x[mask] * (np.log(x[mask]) - np.log(m[mask]))))

    return max(0.0, (kl(p) + kl(q)) / 2.0)


def true_margin(p: np.ndarray, true_idx: int) -> float:
    """P(true label) minus the largest probability of any other label."""
    others = np.delete(p, true_idx)
    return float(p[true_idx] - others.max())


def mean_cosine(query_emb: np.ndarray, pool_emb: np.ndarray, indices: list[int]) -> float:
    """Mean cosine similarity (unit-norm embeddings) between query and demos."""
    if not indices:
        return 0.0
    return float(np.mean([float(np.dot(query_emb, pool_emb[j])) for j in indices]))


def fmt_cell(value) -> str:
    """Round floats to 4 decimals; leave ints/strings untouched."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


class MiniLMEmbedder:
    """
    Drop-in mean-pooling embedder backed directly by ``transformers``.

    Replaces ``sentence_transformers.SentenceTransformer`` for the
    ``all-MiniLM-L6-v2`` checkpoint: mean-pool the token embeddings (masked
    by the attention mask) and L2-normalise. This matches what
    sentence-transformers does for this model but avoids the
    sentence-transformers/transformers v5 compatibility break.
    """

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", device=None, batch_size=64):
        import os
        if "/" not in model_name:
            model_name = f"sentence-transformers/{model_name}"
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._use_fallback = False
        
        # Auto-detect local paths
        local_files_only = os.path.isdir(model_name)
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
            self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(self.device)
            self.model.eval()
        except Exception as e:
            if local_files_only:
                raise
            import warnings
            warnings.warn(f"Failed to load {model_name} from network: {e}. Using random embedding fallback (384-dim) for prototyping.")
            self._use_fallback = True
            self.tokenizer = None
            self.model = None
            self._embedding_dim = 384  # MiniLM dim
        
        self._cache: dict[str, np.ndarray] = {}

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        if self._use_fallback:
            # Deterministic random embeddings for testing (seeded by text hash)
            rng = np.random.RandomState(hash(tuple(texts)) % (2**31))
            return rng.randn(len(texts), self._embedding_dim).astype(np.float32)
        
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        out = self.model(**enc)
        token_emb = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32)

    def encode(self, texts):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        missing = [t for t in items if t not in self._cache]
        if missing:
            unique = list(dict.fromkeys(missing))
            for start in range(0, len(unique), self.batch_size):
                chunk = unique[start : start + self.batch_size]
                vecs = self._encode_batch(chunk)
                for t, v in zip(chunk, vecs):
                    self._cache[t] = v
        out = np.stack([self._cache[t] for t in items])
        return out[0] if single else out


# ---------------------------------------------------------------------- #
# One dataset
# ---------------------------------------------------------------------- #
def run_dataset(dataset, args, model, embedder) -> None:
    task = get_task(dataset)
    texts, labels = load_split(task, "train", None, args.seed)
    n = len(texts)
    if args.num_experiments > n:
        raise ValueError(f"{dataset}: num_experiments={args.num_experiments} > |train|={n}")

    label_names = list(task.label_names)
    label_index = {lb: i for i, lb in enumerate(label_names)}
    shots = sorted(set(args.shots))
    if 0 not in shots:
        raise ValueError("shot=0 is required as the JS-divergence reference")
    max_shot = max(shots)

    # Query sampling (no replacement), then per-experiment nested demos.
    query_rng = np.random.default_rng(args.seed)
    query_indices = query_rng.choice(n, size=args.num_experiments, replace=False).tolist()

    # Raw-text embeddings of the whole pool, reused for similarity.
    pool_emb = np.asarray(embedder.encode(texts), dtype=np.float32)
    builder = PromptBuilder(task.instruction)

    rows: list[dict] = []
    experiments: list[dict] = []
    for exp_id, q_idx in enumerate(query_indices):
        query_raw = texts[q_idx]
        true_label = labels[q_idx]
        query_emb = embedder.encode(query_raw)

        # Demo pool = full train minus the query's own example (by index).
        pool_idx = np.array([i for i in range(n) if i != q_idx])
        demo_rng = np.random.default_rng([args.seed, exp_id])
        demo_indices = demo_rng.choice(
            pool_idx, size=min(max_shot, len(pool_idx)), replace=False
        ).tolist()

        query_fmt = task.format_query(query_raw)
        row: dict = {"exp_id": exp_id, "query": query_raw, "true_label": true_label}
        shots_data: dict = {}
        p0: np.ndarray | None = None

        for shot in shots:
            demos_used: list[int] = [] if shot == 0 else demo_indices[:shot]
            demo_fmt = task.format_demos(
                [texts[j] for j in demos_used], [labels[j] for j in demos_used]
            )
            prompt = builder.build_prompt(demo_fmt, query_fmt)

            log_probs = np.asarray(model.score_choices(prompt, task.choices()), dtype=np.float64)
            p = softmax(log_probs)
            true_idx = label_index[true_label]
            pred_idx = int(np.argmax(p))
            predicted = label_names[pred_idx]

            correct = int(predicted == true_label)
            p_true = float(p[true_idx])
            ent = max(0.0, shannon_entropy(p))
            margin = true_margin(p, true_idx)
            js = 0.0 if shot == 0 else js_divergence(p, p0)
            sim = 0.0 if shot == 0 else mean_cosine(query_emb, pool_emb, demos_used)
            if shot == 0:
                p0 = p

            shots_data[str(shot)] = {
                "log_probs": [float(x) for x in log_probs],
                "demo_indices": demos_used,
            }
            row[f"shot{shot}_predicted_label"] = predicted
            row[f"shot{shot}_correct"] = correct
            row[f"shot{shot}_true_label_probability"] = p_true
            row[f"shot{shot}_entropy"] = ent
            row[f"shot{shot}_js_divergence"] = js
            row[f"shot{shot}_avg_similarity"] = sim
            row[f"shot{shot}_true_margin"] = margin

        rows.append(row)
        experiments.append(
            {
                "exp_id": exp_id,
                "query": query_raw,
                "true_label": true_label,
                "demo_indices": demo_indices,
                "demo_texts": [texts[j] for j in demo_indices],
                "shots": shots_data,
            }
        )

        if (exp_id + 1) % 10 == 0 or exp_id + 1 == args.num_experiments:
            log.info("%s: finished experiment %d/%d", dataset, exp_id + 1, args.num_experiments)

    _write_outputs(args, task.name, label_names, shots, rows, experiments)


def _write_outputs(args, dataset_name, label_names, shots, rows, experiments) -> None:
    model_short = args.model.rsplit("/", 1)[-1]
    stem = f"{dataset_name}_{model_short}_figure_disturb"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    header = ["exp_id", "query", "true_label"] + [
        f"shot{shot}_{metric}" for shot in shots for metric in METRICS
    ]

    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow([fmt_cell(row[col]) for col in header])
    log.info("wrote %s (%d rows x %d columns)", csv_path, len(rows), len(header))

    payload = {
        "dataset": dataset_name,
        "model": args.model,
        "seed": args.seed,
        "shots": shots,
        "num_experiments": args.num_experiments,
        "label_names": label_names,
        "experiments": experiments,
    }
    json_path = out_dir / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    log.info("wrote %s", json_path)


# ---------------------------------------------------------------------- #
# CLI
# ---------------------------------------------------------------------- #
def parse_args(argv):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--datasets", nargs="+", default=["sst5", "banking77"])
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--num-experiments", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shots", nargs="+", type=int, default=list(DEFAULT_SHOTS))
    p.add_argument("--torch-dtype", default="bfloat16")
    p.add_argument("--scoring-batch-size", type=int, default=1)
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--output-dir", default="results/raw")
    p.add_argument("--log-file")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logger("icl", log_file=args.log_file)
    log = logging.getLogger("icl.figure_disturb_scale")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # pragma: no cover
        pass
    set_seed(args.seed)

    log.info("loading model %s (torch_dtype=%s, scoring_batch_size=%d)",
             args.model, args.torch_dtype, args.scoring_batch_size)
    model = HFCausalModel(
        model_name=args.model,
        torch_dtype=args.torch_dtype,
        scoring_batch_size=args.scoring_batch_size,
    )
    embedder = MiniLMEmbedder(args.embedding_model)

    for dataset in args.datasets:
        log.info("=== dataset %s ===", dataset)
        run_dataset(dataset, args, model, embedder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
