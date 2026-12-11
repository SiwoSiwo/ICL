#!/usr/bin/env python
"""Score the construction query with 0-shot, selected seeds, and paired augmented pools.

This is a ONE-query descriptive pilot, not dataset accuracy. Means/sample SDs
are over construction seeds (or generation-only seeds for older frozen-pool
studies), not stochastic classification predictions. 0-shot is recorded once;
each demo condition is recorded once per seed. Missing gold labels stay missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.run_figure_disturb_scale import (
    js_divergence,
    shannon_entropy,
    softmax,
    true_margin,
)
from experiments.run_icv_augmentation import write_json
from experiments.run_icv_paired_generation import write_csv
from src.augmentation.icv import load_examples, text_key
from src.datasets import get_task
from src.models.hf import HFCausalModel
from src.prompting import PromptBuilder
from src.utils import set_seed, setup_logger
from src.utils.minilm import MiniLMEmbedder

log = logging.getLogger("icl.evaluate_icv_pools")
CONDITIONS = ("zero_shot", "topk_cone", "alpha0", "alpha001")
NUMERIC_METRICS = (
    "shots",
    "prompt_tokens",
    "correct",
    "true_label_probability",
    "true_margin",
    "entropy",
    "js_divergence",
    "avg_similarity",
    "max_label_probability",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--paired-dir",
        required=True,
        help="Completed multiseed pilot root or older fixed-pool paired study",
    )
    p.add_argument("--output-dir", required=True, help="New/empty directory")
    gold = p.add_mutually_exclusive_group()
    gold.add_argument(
        "--query-label", help="Optional independently supplied gold label; never inferred"
    )
    gold.add_argument(
        "--query-example",
        help="JSON with dataset/text/label and provenance; must match saved query",
    )
    p.add_argument("--model", help="Default: causal model in the generation manifest")
    p.add_argument("--device", default=None)
    p.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--scoring-batch-size", type=int, default=1)
    p.add_argument(
        "--max-length", type=int, default=2048, help="Fail rather than truncate any prompt"
    )
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--embedding-device", default="cpu")
    p.add_argument(
        "--skip-similarity",
        action="store_true",
        help="Leave avg_similarity missing; do not load MiniLM",
    )
    p.add_argument(
        "--use-chat-template",
        action="store_true",
        help="Default plain classification matches scaling script",
    )
    args = p.parse_args(argv)
    if args.scoring_batch_size < 1 or args.max_length < 2:
        p.error("scoring-batch-size must be positive and max-length at least two")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_study(directory, query_label=None, *, _allow_single_seed=False):
    """Validate saved inputs BEFORE loading any model; never reselect/relabel them."""
    manifest = read_json(directory / "manifest.json")
    if manifest.get("method") != "icv_paired_fixed_trials_v1":
        raise ValueError("Expected an icv_paired_fixed_trials_v1 study")
    if (
        not manifest.get("execution_complete")
        or not manifest.get("all_pools_complete")
        or manifest.get("error")
    ):
        raise ValueError("Paired study must finish with all pools complete and no error")
    config = manifest["config"]
    task = get_task(config["dataset"])
    if query_label is not None and query_label not in task.label_names:
        raise ValueError(f"Unknown query-label {query_label!r}; choices: {task.label_names}")
    snapshot_path = directory / "selected_seeds.json"
    snapshot = read_json(snapshot_path)
    query = snapshot.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "selected_seeds.json must contain the original nonempty query; do not invent a replacement"
        )
    query = query.strip()
    originals = load_examples(snapshot_path, task.label_names)
    if len(originals) != 5 or any(text_key(ex["text"]) == text_key(query) for ex in originals):
        raise ValueError("Require five original seeds disjoint from the query")
    seeds = config["generation_seeds"]
    alphas = config["alphas"]
    if len(seeds) < (1 if _allow_single_seed else 2) or len(set(seeds)) != len(seeds):
        raise ValueError(
            "Require distinct generation seeds (at least two for standalone sample SD)"
        )
    if len(set(alphas)) != len(alphas) or 0.0 not in alphas or 0.01 not in alphas:
        raise ValueError("Study must include distinct alpha=0 and alpha=0.01 conditions")
    if config["target_shots"] <= 5:
        raise ValueError("Augmented pools must have more than five examples")
    pools, hashes = {}, {
        "manifest.json": file_hash(directory / "manifest.json"),
        "selected_seeds.json": file_hash(snapshot_path),
    }
    expected_originals = [
        {**ex, "origin": "selected_seed", "label_status": "provided"} for ex in originals
    ]
    shared_config = None
    for seed in seeds:
        traces = []
        for alpha, condition in ((0.0, "alpha0"), (0.01, "alpha001")):
            run_dir = directory / f"seed_{seed}_condition_{alphas.index(alpha)}"
            path = run_dir / "combined.json"
            payload = read_json(path)
            rows = load_examples(path, task.label_names)
            rc = payload["config"]
            if (
                not payload.get("complete")
                or not payload.get("budget_complete")
                or payload.get("error")
            ):
                raise ValueError(f"Incomplete generation pool: {path}")
            if payload.get("generation_protocol") != "fixed_paired_trials":
                raise ValueError(f"Unexpected generation protocol: {path}")
            if payload["dataset"] != task.name or rc["seed"] != seed or rc["alpha"] != alpha:
                raise ValueError(f"Dataset/seed/alpha mismatch: {path}")
            if len(rows) != config["target_shots"] or rows[:5] != expected_originals:
                raise ValueError(f"Changed original seeds, order, or pool size: {path}")
            if any(text_key(ex["text"]) == text_key(query) for ex in rows):
                raise ValueError(f"Query leaked into demonstration pool: {path}")
            current_config = {
                key: value
                for key, value in rc.items()
                if key not in {"seed", "alpha", "output_dir"}
            }
            if shared_config is None:
                shared_config = current_config
            elif current_config != shared_config:
                raise ValueError(f"Generation configurations are not paired: {path}")
            for name in (
                "dataset",
                "model",
                "target_shots",
                "layers",
                "vector_scope",
                "aggregation",
                "context_per_label",
                "max_new_tokens",
                "temperature",
                "top_p",
            ):
                if rc[name] != config[name]:
                    raise ValueError(f"Manifest/run configuration mismatch ({name}): {path}")
            trace_path = run_dir / "attempts.jsonl"
            trace = [
                json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            plan = manifest["trial_plans"][str(seed)]
            if len(trace) != len(rows) - 5 or len(trace) != len(plan):
                raise ValueError(f"Trace length mismatch: {trace_path}")
            for record, example, trial in zip(trace, rows[5:], plan):
                if (
                    not record["accepted"]
                    or record["raw_text"] != example["text"]
                    or record["requested_label"] != example["label"]
                ):
                    raise ValueError(f"Trace/example mismatch: {trace_path}")
                if any(record[key] != value for key, value in trial.items()):
                    raise ValueError(f"Trace/plan mismatch: {trace_path}")
            traces.append(trace)
            pools[(seed, condition)] = rows
            for artifact in (path, trace_path):
                hashes[str(artifact.relative_to(directory))] = file_hash(artifact)
        for a, b in zip(*traces):
            if any(
                a[key] != b[key]
                for key in (
                    "prompt",
                    "requested_label",
                    "sampling_seed",
                    "trial_slot",
                    "reference_attempt",
                )
            ):
                raise ValueError(f"Generation prompt/RNG pairing mismatch for seed {seed}")
    return task, query, originals, pools, manifest, hashes


def load_evaluation_study(directory, query_label=None):
    """Normalize old frozen-pool and new seed-specific studies, validating provenance."""
    path = directory / "study_manifest.json"
    if not path.exists():
        task, query, originals, pools, manifest, hashes = load_study(directory, query_label)
        return (
            task,
            query,
            {seed: originals for seed in manifest["config"]["generation_seeds"]},
            pools,
            manifest,
            hashes,
        )
    manifest = read_json(path)
    if (
        manifest.get("method") != "icv_labeled_train_query_multiseed_v2"
        or not manifest.get("construction_complete")
        or manifest.get("error")
    ):
        raise ValueError("Multiseed construction must finish without errors before evaluation")
    config = manifest["config"]
    seeds = config["seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or seeds != config["generation_seeds"]:
        raise ValueError("Require at least two distinct, aligned construction seeds")
    if manifest.get("expected_evaluation_rows") != 1 + 3 * len(seeds):
        raise ValueError("Incorrect planned evaluation count")
    task = get_task(config["dataset"])
    query_path = directory / "query.txt"
    query = query_path.read_text(encoding="utf-8").strip()
    hashes = {"study_manifest.json": file_hash(path), "query.txt": file_hash(query_path)}
    originals, pools = {}, {}
    shared_config = None
    for seed in seeds:
        seed_root = directory / f"seed_{seed}"
        child = seed_root / "paired"
        child_task, child_query, selected, child_pools, child_manifest, child_hashes = load_study(
            child, query_label, _allow_single_seed=True
        )
        cc = child_manifest["config"]
        if (
            child_task.name != task.name
            or child_query != query
            or cc["generation_seeds"] != [seed]
            or cc["alphas"] != [0.0, 0.01]
        ):
            raise ValueError(f"Query/dataset/seed/alpha alignment mismatch: {child}")
        current = {
            key: value
            for key, value in cc.items()
            if key not in {"output_dir", "seed_examples", "generation_seeds"}
        }
        if shared_config is None:
            shared_config = current
        elif shared_config != current:
            raise ValueError("Generation settings differ across construction seeds")
        if any(value != config[key] for key, value in current.items() if key in config):
            raise ValueError(f"Construction/generation configuration mismatch: {child}")
        selection_path = seed_root / "selection" / "selected_seeds.json"
        selection = read_json(selection_path)
        if (
            selection.get("query") != query
            or load_examples(selection_path, task.label_names) != selected
        ):
            raise ValueError(f"Selection changed before paired generation: {selection_path}")
        snapshot = read_json(child / "selected_seeds.json")
        if snapshot.get("source_file_sha256") != file_hash(selection_path):
            raise ValueError(f"Selection source hash mismatch: {child}")
        candidate_path = seed_root / "candidates.json"
        candidates = load_examples(candidate_path, task.label_names)
        if (
            read_json(candidate_path).get("sampling_seed") != seed
            or len(candidates) != manifest["candidate_counts"][str(seed)]
        ):
            raise ValueError(f"Candidate provenance mismatch: {candidate_path}")
        if any(text_key(row["text"]) == text_key(query) for row in candidates):
            raise ValueError(f"Query leaked into candidate pool: {candidate_path}")
        signatures = {
            (row["text"], row["label"], row.get("train_pool_index")) for row in candidates
        }
        if any(
            (row["text"], row["label"], row.get("train_pool_index")) not in signatures
            for row in selected
        ):
            raise ValueError(
                f"Selected demos are not from the saved candidate pool: {selection_path}"
            )
        originals[seed] = selected
        pools.update(child_pools)
        hashes.update({f"seed_{seed}/paired/{key}": value for key, value in child_hashes.items()})
        for artifact in (selection_path, candidate_path):
            hashes[str(artifact.relative_to(directory))] = file_hash(artifact)
    return task, query, originals, pools, manifest, hashes


def distribution_metrics(log_probs, labels, baseline, query_label):
    scores = np.asarray(log_probs, dtype=np.float64)
    if scores.shape != (len(labels),) or not np.isfinite(scores).all():
        raise ValueError("Model returned invalid label log probabilities")
    probs = softmax(scores)
    predicted = labels[int(probs.argmax())]
    values = {
        "predicted_label": predicted,
        "max_label_probability": float(probs.max()),
        "entropy": shannon_entropy(probs),
        "js_divergence": 0.0 if baseline is None else js_divergence(probs, baseline),
        "correct": None,
        "true_label_probability": None,
        "true_margin": None,
    }
    if query_label is not None:
        index = labels.index(query_label)
        values.update(
            correct=int(predicted == query_label),
            true_label_probability=float(probs[index]),
            true_margin=true_margin(probs, index),
        )
    values.update({f"p_{label}": float(prob) for label, prob in zip(labels, probs)})
    return values, probs


def score_prompt(model, prompt, choices):
    """Use the SAME encoding as LMScorer, but explicitly reject left truncation."""
    rendered = model._render(prompt)
    scorer = model.scorer
    prompt_tokens = len(scorer._encode(rendered, add_special_tokens=True))
    continuation_tokens = [
        len(scorer._encode(choice, add_special_tokens=False)) for choice in choices
    ]
    if not prompt_tokens or min(continuation_tokens) < 1:
        raise ValueError("Empty prompt or continuation encoding")
    total = prompt_tokens + max(continuation_tokens)
    if total > model.max_length:
        raise ValueError(
            f"Prompt plus label needs {total} tokens, exceeds max-length={model.max_length}; refusing truncation"
        )
    scores = model.score_choices(prompt, choices)
    return {
        "log_probs": list(map(float, scores)),
        "prompt_tokens": prompt_tokens,
        "max_sequence_tokens": total,
        "rendered_prompt": rendered,
    }


def summarize(rows, labels):
    metrics = [*NUMERIC_METRICS, *[f"p_{label}" for label in labels]]
    summary = []
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        values = {
            "condition": condition,
            "n_evaluations": len(group),
            "n_unique_prompts": len({row["prompt_sha256"] for row in group}),
            "n_correct": (
                sum(row["correct"] for row in group)
                if all(row["correct"] is not None for row in group)
                else None
            ),
            "accuracy": (
                statistics.mean(row["correct"] for row in group)
                if all(row["correct"] is not None for row in group)
                else None
            ),
            "predicted_label_counts": json.dumps(
                dict(Counter(row["predicted_label"] for row in group))
            ),
        }
        for metric in metrics:
            numeric = [row[metric] for row in group if row[metric] is not None]
            values[f"{metric}_mean"] = statistics.mean(numeric) if numeric else None
            values[f"{metric}_std"] = statistics.stdev(numeric) if len(numeric) > 1 else None
        summary.append(values)
    return summary


def paired_deltas(rows, labels, *, comparisons=None):
    metrics = [*NUMERIC_METRICS, *[f"p_{label}" for label in labels]]
    pairs = []
    baseline = next(row for row in rows if row["condition"] == "zero_shot")
    for seed in dict.fromkeys(
        row["generation_seed"] for row in rows if row["generation_seed"] is not None
    ):
        group = {row["condition"]: row for row in rows if row["generation_seed"] == seed}
        group["zero_shot"] = baseline
        for treatment, reference in (
            comparisons
            if comparisons is not None
            else (
                ("topk_cone", "zero_shot"),
                ("alpha0", "topk_cone"),
                ("alpha001", "topk_cone"),
                ("alpha001", "alpha0"),
            )
        ):
            pairs.append(
                {
                    "generation_seed": seed,
                    "treatment": treatment,
                    "reference": reference,
                    **{
                        f"delta_{metric}": (
                            group[treatment][metric] - group[reference][metric]
                            if group[treatment][metric] is not None
                            and group[reference][metric] is not None
                            else None
                        )
                        for metric in metrics
                    },
                }
            )
    return pairs


def summarize_deltas(differences):
    summary = []
    for treatment, reference in dict.fromkeys(
        (row["treatment"], row["reference"]) for row in differences
    ):
        group = [
            row
            for row in differences
            if row["treatment"] == treatment and row["reference"] == reference
        ]
        values = {
            "treatment": treatment,
            "reference": reference,
            "n_seed_pairs": len(group),
        }
        for name in (key for key in group[0] if key.startswith("delta_")):
            numeric = [row[name] for row in group if row[name] is not None]
            values[f"{name}_mean"] = statistics.mean(numeric) if numeric else None
            values[f"{name}_std"] = statistics.stdev(numeric) if len(numeric) > 1 else None
        summary.append(values)
    return summary


def report_text(summary, labels, query, query_label):
    def cell(row, metric):
        mean, std = row[f"{metric}_mean"], row[f"{metric}_std"]
        if mean is None:
            return "N/A"
        return f"{mean:.6f} (single; SD N/A)" if std is None else f"{mean:.6f} ± {std:.6f}"

    lines = [
        "# Single construction-query evaluation",
        "",
        f"Query: {query}",
        f"Gold label: {query_label if query_label is not None else 'NOT PROVIDED (not inferred)'}",
        "",
        "All classification scores are computed WITHOUT activation intervention.",
        "The alpha names describe how the saved demonstrations were generated.",
        "Default plain classification prompting matches run_figure_disturb_scale.py; see evaluation.json for actual settings.",
        "",
        "Mean ± sample SD (ddof=1) over seeds, not queries or stochastic classification predictions.",
        "0-shot is recorded once with no seed and SD=N/A. Each demo method has one row per seed: 1 + 3N evaluations (16 for five seeds).",
        "New multiseed studies reselect five TopK+CoNE demos per seed; both alphas within that seed share these originals. Older frozen-pool studies keep TopK+CoNE fixed.",
        "Identical prompts may share one cached score; repeated demo conditions still retain their seed-specific evaluation records.",
        "Probabilities are softmax-normalized over candidate label string log-likelihoods (sum over label tokens), not calibrated class probabilities.",
        "No label-length normalization, sampling, generation, or demo shuffling is performed during evaluation.",
        "This is a descriptive ONE-query pilot; accuracy/correct mean is this query's hit rate across seed-specific demo pools, NOT dataset accuracy.",
        "Missing gold-dependent metrics remain N/A. Labels on synthetic demos are requested, not independently verified.",
        "Five vs ten demos also changes length and label counts; only alpha001 vs alpha0 matches the nominal demo/label budgets.",
        "",
        "| Condition | Runs | Correct/total | Accuracy | Shots | Unique prompts | Correct (Mean ± SD) | P(gold) | True margin | Entropy (nats) | JS vs 0-shot (nats) | Avg similarity |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["condition"],
                    str(row["n_evaluations"]),
                    (
                        f"{row['n_correct']}/{row['n_evaluations']}"
                        if row["n_correct"] is not None
                        else "N/A"
                    ),
                    f"{row['accuracy']:.1%}" if row["accuracy"] is not None else "N/A",
                    cell(row, "shots"),
                    str(row["n_unique_prompts"]),
                    *[
                        cell(row, name)
                        for name in (
                            "correct",
                            "true_label_probability",
                            "true_margin",
                            "entropy",
                            "js_divergence",
                            "avg_similarity",
                        )
                    ],
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## Candidate-label distribution (Mean ± SD)",
        "",
        "| Condition | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(labels),
    ]
    for row in summary:
        lines.append(
            "| "
            + row["condition"]
            + " | "
            + " | ".join(cell(row, f"p_{label}") for label in labels)
            + " |"
        )
    lines += ["", "## Predicted label counts", ""]
    for row in summary:
        lines.append(f"- {row['condition']}: {row['predicted_label_counts']}")
    lines += [
        "",
        "paired_deltas.csv contains per-seed treatment-minus-reference differences; paired_summary.csv gives their means and sample SDs.",
        "No significance claim is justified from this single query. Do not tune on it and then call it a held-out confirmation.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None, *, model=None, embedder=None):
    args = parse_args(argv)
    setup_logger("icl")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    source = Path(args.paired_dir)
    annotation = read_json(Path(args.query_example)) if args.query_example else None
    query_label = args.query_label
    if annotation is not None:
        if not isinstance(annotation, dict) or not isinstance(annotation.get("label"), str):
            raise ValueError("query-example must be an object with a string label")
        query_label = annotation["label"]
    task, query, originals, pools, manifest, hashes = load_evaluation_study(source, query_label)
    if annotation is not None:
        if annotation.get("dataset") != task.name or annotation.get("text") != query:
            raise ValueError("query-example dataset/text does not match the construction query")
        hashes["query_annotation"] = file_hash(Path(args.query_example))
    out_dir = Path(args.output_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"Output directory must be new/empty: {out_dir}")
    if args.model is None:
        args.model = manifest["config"]["model"]
    model_path = Path(args.model).expanduser()
    local = model_path.is_dir()
    if not local and (
        model_path.is_absolute() or args.model.startswith(("./", "../", "~", ".\\", "..\\"))
    ):
        raise FileNotFoundError(f"Causal model directory does not exist: {args.model}")
    model_name = str(model_path.resolve()) if local else args.model
    set_seed(42)
    # Validate local embeddings first; keep MiniLM on CPU by default.
    if args.skip_similarity:
        embedder = None
    elif embedder is None:
        embedder = MiniLMEmbedder(args.embedding_model, device=args.embedding_device)
    model = model or HFCausalModel(
        model_name=model_name,
        device=args.device,
        torch_dtype=args.torch_dtype,
        max_length=args.max_length,
        scoring_batch_size=args.scoring_batch_size,
        use_chat_template=args.use_chat_template,
        local_files_only=local,
    )
    if args.use_chat_template and not getattr(model.tokenizer, "chat_template", None):
        raise ValueError("Requested chat classification but tokenizer has no chat template")
    limit = getattr(model.model.config, "max_position_embeddings", None) or getattr(
        model.model.config, "n_positions", None
    )
    if limit and args.max_length > limit:
        raise ValueError(f"max-length={args.max_length} exceeds model context limit={limit}")
    builder = PromptBuilder(task.instruction)
    labels = list(task.label_names)
    cache, rows, baseline = {}, [], None
    query_emb = embedder.encode(query) if embedder is not None else None
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "icv_single_query_pool_evaluation_v1",
        "config": vars(args),
        "dataset": task.name,
        "query": query,
        "query_label": query_label,
        "query_label_source": (
            "query_example_file"
            if annotation is not None
            else "explicit_user_argument" if query_label is not None else None
        ),
        "query_annotation": annotation,
        "label_names": labels,
        "classification_intervention": False,
        "classification_prompt_mode": "chat" if args.use_chat_template else "plain",
        "aggregation_unit": manifest.get("aggregation_unit", "generation_seed_for_one_fixed_query"),
        "construction_method": manifest["method"],
        "expected_evaluation_rows": 1 + 3 * len(manifest["config"]["generation_seeds"]),
        "std_ddof": 1,
        "source_file_sha256": hashes,
        "model_info": model.info(),
        "generation_seeds": manifest["config"]["generation_seeds"],
        "complete": False,
        "error": None,
        "rows": rows,
        "scored_prompts": cache,
    }
    try:
        for seed in manifest["config"]["generation_seeds"]:
            for condition in CONDITIONS:
                if condition == "zero_shot" and rows:
                    continue
                examples = (
                    []
                    if condition == "zero_shot"
                    else originals[seed] if condition == "topk_cone" else pools[(seed, condition)]
                )
                prompt = builder.build_prompt(
                    task.format_demos(
                        [ex["text"] for ex in examples], [ex["label"] for ex in examples]
                    ),
                    task.format_query(query),
                )
                key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                if key not in cache:
                    cache[key] = {
                        **score_prompt(model, prompt, task.choices()),
                        "prompt": prompt,
                        "examples": examples,
                    }
                scored = cache[key]
                metrics, probs = distribution_metrics(
                    scored["log_probs"], labels, baseline, query_label
                )
                if baseline is None:
                    baseline = probs
                similarity = None
                if embedder is not None:
                    similarity = (
                        float(
                            np.mean(
                                np.asarray(embedder.encode([ex["text"] for ex in examples]))
                                @ query_emb
                            )
                        )
                        if examples
                        else 0.0
                    )
                    if not math.isfinite(similarity):
                        raise ValueError("Nonfinite embedding similarity")
                rows.append(
                    {
                        "generation_seed": None if condition == "zero_shot" else seed,
                        "construction_seed": (
                            seed
                            if condition != "zero_shot"
                            and manifest.get("aggregation_unit")
                            == "construction_seed_for_one_fixed_query"
                            else None
                        ),
                        "condition": condition,
                        "query_label": query_label,
                        "shots": len(examples),
                        "prompt_sha256": key,
                        "prompt_tokens": scored["prompt_tokens"],
                        "max_sequence_tokens": scored["max_sequence_tokens"],
                        "avg_similarity": similarity,
                        **metrics,
                    }
                )
                log.info(
                    "seed=%s condition=%s prediction=%s",
                    seed,
                    condition,
                    metrics["predicted_label"],
                )
        if len(rows) != payload["expected_evaluation_rows"]:
            raise ValueError(
                "Unexpected evaluation count; require exactly one 0-shot plus three rows per seed"
            )
        summary = summarize(rows, labels)
        differences = paired_deltas(rows, labels)
        write_csv(out_dir / "per_seed.csv", rows, list(rows[0]))
        write_csv(out_dir / "summary.csv", summary, list(summary[0]))
        write_csv(out_dir / "paired_deltas.csv", differences, list(differences[0]))
        delta_summary = summarize_deltas(differences)
        write_csv(out_dir / "paired_summary.csv", delta_summary, list(delta_summary[0]))
        payload["paired_summary"] = delta_summary
        (out_dir / "report.md").write_text(
            report_text(summary, labels, query, query_label), encoding="utf-8"
        )
        payload["summary"] = summary
        payload["complete"] = True
    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(out_dir / "evaluation.json", payload)
    log.info(
        "Saved %d rows from %d unique classification prompts: %s", len(rows), len(cache), out_dir
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
