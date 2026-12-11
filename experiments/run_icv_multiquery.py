#!/usr/bin/env python
"""Frozen train-query batch: paired 5-seed ICV pilot, shared models, resumable stages.

Default: 100 distinct queries, 100 zero-shot + 3 x 500 demo evaluations.
All batch queries are excluded from ALL candidate and generated pools. This is
train-pool evaluation, not held-out test accuracy. No query replacement on failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import evaluate_icv_paired_pools as evaluation
from experiments import run_icv_augmentation as augmentation
from experiments import run_icv_labeled_query_pilot as pilot
from experiments import run_icv_paired_generation as paired
from src.augmentation.icv import decoder_parts, layer_indices, text_key
from src.augmentation.seed_selection import prepare_candidates
from src.datasets import get_task, load_split
from src.models.hf import HFCausalModel
from src.utils import setup_logger
from src.utils.minilm import MiniLMEmbedder

log = logging.getLogger("icl.icv_multiquery")
METHOD = "icv_train_multiquery_v1"


def parse_args(argv=None):
    parser = pilot.argument_parser()
    parser.description = __doc__
    parser.add_argument("--num-queries", type=int, default=100)
    parser.add_argument(
        "--resume", action="store_true", help="Verify and reuse completed stage checkpoints"
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry failed stages with unchanged protocol; requires --resume",
    )
    for action in parser._actions:
        if action.dest == "output_dir":
            action.help = "New/empty directory, or frozen existing batch with --resume"
        elif action.dest == "query_seed":
            action.help = (
                "Select the frozen batch of unique queries; separate from construction seeds"
            )
        elif action.dest == "query_index":
            action.help = argparse.SUPPRESS
        elif action.dest == "prepare_only":
            action.help = "Freeze queries/candidates/exclusions without loading models"
    args = pilot.validate_args(parser.parse_args(argv), parser)
    if args.num_queries < 1:
        parser.error("num-queries must be positive")
    if args.query_index is not None:
        parser.error("Batch queries are sampled together; --query-index is not supported")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    args.output_dir = str(Path(args.output_dir).resolve())
    return args


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def tree_hashes(path):
    return {
        item.relative_to(path).as_posix(): digest(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def frozen_config(args):
    return {
        key: value
        for key, value in vars(args).items()
        if key not in {"resume", "retry_failed", "prepare_only"}
    }


def prepare_batch(task, texts, labels, args):
    """Freeze unique queries before any model call, never consulting predictions."""
    if len(texts) != len(labels) or any(
        not isinstance(text, str) or not text.strip() or label not in task.label_names
        for text, label in zip(texts, labels)
    ):
        raise ValueError("Invalid training pool texts/labels")
    rows = [
        {"text": text.strip(), "label": label, "train_pool_index": i}
        for i, (text, label) in enumerate(zip(texts, labels))
    ]
    # Validate conflicting duplicate labels even for subsequently excluded rows.
    unique = {}
    matches = {}
    for row in rows:
        key = text_key(row["text"])
        if key in unique and unique[key]["label"] != row["label"]:
            raise ValueError("Conflicting labels for normalized training text")
        unique.setdefault(key, row)
        matches.setdefault(key, []).append(row["train_pool_index"])
    if not 0 < args.num_queries < len(unique):
        raise ValueError("Need more unique training texts than num-queries")
    unique_rows = list(unique.values())
    selected = np.random.default_rng([args.query_seed, 0]).choice(
        len(unique_rows), args.num_queries, replace=False
    )
    chosen = [unique_rows[int(i)] for i in selected]
    excluded = {text_key(row["text"]) for row in chosen}
    eligible, filters = prepare_candidates(rows, chosen[0]["text"], excluded, k=args.retrieve_k)
    pool_hash = hashlib.sha256(
        json.dumps(list(zip(texts, labels)), ensure_ascii=False).encode()
    ).hexdigest()
    annotations = [
        {
            **row,
            "dataset": task.name,
            "split": "train",
            "label_source": "dataset_train_label",
            "query_id": f"query_{i:04d}",
            "index_semantics": "index into load_split(task, train, num_samples=None) output, not guaranteed raw Hub row ID",
            "sampling_seed": args.query_seed,
            "query_selection": "uniform_unique_normalized_text_without_replacement",
            "num_train_rows": len(texts),
            "excluded_matching_train_indices": matches[text_key(row["text"])],
            "training_pool_sha256": pool_hash,
        }
        for i, row in enumerate(chosen)
    ]
    return annotations, eligible, filters


def query_candidates(eligible, seed, query_index, limit):
    """Independent deterministic candidate stream per train query index and seed."""
    if limit and len(eligible) > limit:
        indices = np.random.default_rng([seed, 1, query_index]).choice(
            len(eligible), limit, replace=False
        )
        return [eligible[int(i)] for i in indices]
    return list(eligible)


def stage_commands(args, query_root, exclusions):
    # Reuse exactly the single-query protocol and artifact validators.
    commands = []
    for name, command in pilot.stage_commands(args, query_root):
        module, argv = command[2], command[3:]
        if name != "evaluation":
            argv += ["--exclude-texts", str(exclusions)]
        commands.append((name, module, argv))
    return commands


def initialize(args):
    root = Path(args.output_dir)
    plan_path = root / "batch_manifest.json"
    if args.resume:
        plan = read_json(plan_path)
        if plan.get("method") != METHOD or plan["config"] != frozen_config(args):
            raise ValueError(
                "Resume configuration differs from frozen batch; use original arguments"
            )
        if tree_hashes(root / "inputs") != plan["input_sha256"]:
            raise ValueError("Frozen query/candidate/exclusion inputs changed")
        state = read_json(root / "checkpoints.json")
        if state.get("plan_sha256") != digest(plan_path):
            raise ValueError("Batch manifest changed since checkpoint creation")
        # Verify ALL completed stages before loading the model or doing more work.
        for record in state["stages"].values():
            if record["status"] == "complete":
                if tree_hashes(root / record["output"]) != record["sha256"]:
                    raise ValueError(f"Completed stage artifacts changed: {record['output']}")
        return plan, state
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Use a new/empty output directory, or --resume with original arguments")
    task = get_task(args.dataset)
    texts, labels = load_split(task, "train", None, args.query_seed)
    annotations, eligible, filters = prepare_batch(task, texts, labels, args)
    root.mkdir(parents=True, exist_ok=True)
    inputs = root / "inputs"
    inputs.mkdir()
    augmentation.write_json(inputs / "queries.json", {"examples": annotations})
    # Text only: no query gold label is passed to selection or generation.
    augmentation.write_json(inputs / "excluded_texts.json", [row["text"] for row in annotations])
    for annotation in annotations:
        query_id = annotation["query_id"]
        query_inputs = inputs / query_id
        query_root = root / query_id
        query_inputs.mkdir()
        query_root.mkdir()
        augmentation.write_json(query_inputs / "query.json", annotation)
        (query_inputs / "query.txt").write_text(annotation["text"], encoding="utf-8")
        # Existing evaluator uses these conventional paths, validated against frozen inputs below.
        augmentation.write_json(query_root / "query.json", annotation)
        (query_root / "query.txt").write_text(annotation["text"], encoding="utf-8")
        counts = {}
        for seed in args.seeds:
            candidates = query_candidates(
                eligible, seed, annotation["train_pool_index"], args.candidate_limit
            )
            payload = {"sampling_seed": seed, "examples": candidates}
            augmentation.write_json(query_inputs / f"candidates_{seed}.json", payload)
            seed_root = query_root / f"seed_{seed}"
            seed_root.mkdir()
            augmentation.write_json(seed_root / "candidates.json", payload)
            counts[str(seed)] = len(candidates)
        study = {
            "method": pilot.STUDY_METHOD,
            "config": {**vars(args), "generation_seeds": args.seeds, "alphas": [0.0, 0.01]},
            "construction_complete": False,
            "expected_evaluation_rows": 1 + 3 * len(args.seeds),
            "aggregation_unit": "construction_seed_for_one_fixed_query",
            "candidate_counts": counts,
            "candidate_filters": filters,
            "batch_query_exclusion": "all batch queries excluded from every candidate/generated pool",
            "error": None,
        }
        augmentation.write_json(query_root / "study_manifest.json", study)
        augmentation.write_json(query_inputs / "study_template.json", study)
    plan = {
        "method": METHOD,
        "config": frozen_config(args),
        "queries": [row["query_id"] for row in annotations],
        "training_pool_sha256": annotations[0]["training_pool_sha256"],
        "query_label_counts": dict(Counter(row["label"] for row in annotations)),
        "expected_evaluation_rows": args.num_queries * (1 + 3 * len(args.seeds)),
        "candidate_rng": "numpy.default_rng([construction_seed, 1, query_train_pool_index])",
        "aggregation": "average queries within each seed, then mean and sample Std over seeds",
        "scope": "Training-pool queries excluded as a batch; NOT held-out dataset test accuracy",
        "input_sha256": tree_hashes(inputs),
    }
    augmentation.write_json(plan_path, plan)
    state = {"plan_sha256": digest(plan_path), "stages": {}, "complete": False, "error": None}
    augmentation.write_json(root / "checkpoints.json", state)
    if not args.candidate_limit or len(eligible) <= args.candidate_limit:
        log.warning("Using all eligible candidates: selections may be identical across seeds")
    return plan, state


def load_runtime(args):
    """One causal model and one CPU MiniLM, shared by all sequential stages."""
    embedder = MiniLMEmbedder(args.embedding_model, device="cpu")
    model = HFCausalModel(
        model_name=args.model,
        device=args.device,
        torch_dtype=args.torch_dtype,
        max_length=args.max_length,
        scoring_batch_size=1,
        use_chat_template=args.use_chat_template,
        local_files_only=Path(args.model).is_dir(),
    )
    _, layers = decoder_parts(model.model)
    indices = layer_indices(args.layers, len(layers))
    if (not args.plain_prompts or args.use_chat_template) and not getattr(
        model.tokenizer, "chat_template", None
    ):
        raise ValueError("Tokenizer needs a chat template, or use --plain-prompts")
    limit = getattr(model.model.config, "max_position_embeddings", None)
    if (
        limit
        and max(
            args.max_length,
            args.cone_max_length,
            args.max_extraction_tokens,
            args.max_input_tokens + args.max_new_tokens,
        )
        > limit
    ):
        raise ValueError("Configured token budgets exceed model context length")
    loaded = (model.model, model.tokenizer, indices, args.model)
    return model, embedder, loaded


def dispatch(module, argv, runtime):
    model, embedder, loaded = runtime
    if module == "experiments.run_icv_augmentation":
        return augmentation.main(argv, loaded=loaded, embedder=embedder)
    if module == "experiments.run_icv_paired_generation":
        return paired.main(argv, loaded=loaded)
    if module == "experiments.evaluate_icv_paired_pools":
        return evaluation.main(argv, model=model, embedder=embedder)
    raise ValueError(f"Unexpected stage module: {module}")


def mean_std(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def aggregate_rows(rows, seeds, *, conditions=evaluation.CONDITIONS):
    """Never treat 500 correlated predictions as 500 independent queries."""
    per_seed, summary = [], []
    for condition in conditions:
        groups = [None] if condition == "zero_shot" else seeds
        records = []
        for seed in groups:
            selected = [
                row
                for row in rows
                if row["condition"] == condition and row["construction_seed"] == seed
            ]
            if not selected:
                continue
            if len({row["query_id"] for row in selected}) != len(selected):
                raise ValueError("Duplicate query/condition/seed evaluation")
            record = {
                "condition": condition,
                "construction_seed": seed,
                "n_queries": len(selected),
                "n_correct": sum(row["correct"] for row in selected),
                "accuracy": statistics.mean(row["correct"] for row in selected),
            }
            for metric in evaluation.NUMERIC_METRICS:
                values = [row[metric] for row in selected if row.get(metric) is not None]
                record[f"{metric}_mean"] = statistics.mean(values) if values else None
            records.append(record)
            per_seed.append(record)
        if not records:
            continue
        result = {
            "condition": condition,
            "n_seeds": len(records),
            "n_queries": records[0]["n_queries"],
            "n_evaluations": sum(record["n_queries"] for record in records),
            "n_correct": sum(record["n_correct"] for record in records),
        }
        for metric in ["accuracy", *(f"{m}_mean" for m in evaluation.NUMERIC_METRICS)]:
            values = [record[metric] for record in records if record[metric] is not None]
            name = metric.removesuffix("_mean")
            result[f"{name}_mean"], result[f"{name}_std"] = (
                mean_std(values) if values else (None, None)
            )
        summary.append(result)
    return per_seed, summary


def aggregate_deltas(rows, seeds, labels, *, comparisons=None):
    differences = []
    for query_id in dict.fromkeys(row["query_id"] for row in rows):
        query_rows = [row for row in rows if row["query_id"] == query_id]
        differences += [
            {"query_id": query_id, **row}
            for row in evaluation.paired_deltas(query_rows, labels, comparisons=comparisons)
        ]
    per_seed = []
    for seed in seeds:
        # Each row is already an average over queries, not a pooled SD over predictions.
        selected = [row for row in differences if row["generation_seed"] == seed]
        for row in evaluation.summarize_deltas(selected):
            row["n_query_pairs"] = row.pop("n_seed_pairs")
            per_seed.append({"construction_seed": seed, **row})
    summary = []
    for treatment, reference in dict.fromkeys(
        (row["treatment"], row["reference"]) for row in per_seed
    ):
        selected = [
            row
            for row in per_seed
            if row["treatment"] == treatment and row["reference"] == reference
        ]
        result = {"treatment": treatment, "reference": reference, "n_seeds": len(selected)}
        for key in selected[0]:
            if key.endswith("_mean"):
                name = key.removesuffix("_mean")
                values = [row[key] for row in selected if row[key] is not None]
                result[f"{name}_mean"], result[f"{name}_std"] = (
                    mean_std(values) if values else (None, None)
                )
        summary.append(result)
    return differences, per_seed, summary


def export_batch(root, plan, state):
    rows, completed = [], []
    for query_id in plan["queries"]:
        if state["stages"].get(f"{query_id}/evaluation", {}).get("status") != "complete":
            continue
        annotation = read_json(root / "inputs" / query_id / "query.json")
        payload = read_json(root / query_id / "evaluation" / "evaluation.json")
        if not payload.get("complete") or payload.get("error"):
            raise ValueError(f"Invalid completed evaluation: {query_id}")
        if payload["query_annotation"] != annotation:
            raise ValueError(f"Evaluation annotation differs from frozen query: {query_id}")
        expected = 1 + 3 * len(plan["config"]["seeds"])
        if len(payload["rows"]) != expected:
            raise ValueError(f"Incomplete rows for {query_id}")
        completed.append(query_id)
        rows += [
            {"query_id": query_id, "train_pool_index": annotation["train_pool_index"], **row}
            for row in payload["rows"]
        ]
    seeds = plan["config"]["seeds"]
    seed_accuracy, summary = aggregate_rows(rows, seeds)
    differences, seed_deltas, delta_summary = aggregate_deltas(
        rows, seeds, get_task(plan["config"]["dataset"]).label_names
    )
    failed = sorted(
        {
            key.split("/")[0]
            for key, record in state["stages"].items()
            if record["status"] == "failed"
        }
    )
    complete = len(completed) == len(plan["queries"])
    payload = {
        "method": METHOD,
        "complete": complete,
        "n_planned_queries": len(plan["queries"]),
        "n_completed_queries": len(completed),
        "n_failed_queries": len(failed),
        "failed_queries": failed,
        "n_evaluations": len(rows),
        "expected_evaluation_rows": plan["expected_evaluation_rows"],
        "aggregation_unit": "query_mean_within_seed_then_sample_std_across_seeds",
        "warning": (
            None
            if complete
            else "INCOMPLETE: available-case summaries are provisional, NOT full-batch accuracy"
        ),
        "scope": plan["scope"],
        "summary": summary,
        "paired_summary": delta_summary,
    }
    out = root / "aggregate"
    out.mkdir(exist_ok=True)
    for name, values in [
        ("per_query.csv", rows),
        ("per_seed.csv", seed_accuracy),
        ("summary.csv", summary),
        ("paired_deltas.csv", differences),
        ("paired_per_seed.csv", seed_deltas),
        ("paired_summary.csv", delta_summary),
    ]:
        if values:
            paired.write_csv(out / name, values, list(values[0]))
    augmentation.write_json(out / "aggregate.json", payload)
    report = [
        "# Multi-query paired ICV evaluation",
        "",
        f"Status: {'COMPLETE' if complete else 'INCOMPLETE / PROVISIONAL'}",
        f"Completed queries: {len(completed)}/{len(plan['queries'])}; failed: {len(failed)}",
        f"Evaluation rows: {len(rows)}/{plan['expected_evaluation_rows']}",
        "",
        plan["scope"],
        "",
        "| Method | Queries | Evaluations | Correct | Accuracy Mean ± sample Std |",
        "|---|---:|---:|---:|---|",
    ]
    for row in summary:
        std = row["accuracy_std"]
        value = (
            f"{row['accuracy_mean']:.2%} ± {std:.2%}"
            if std is not None
            else f"{row['accuracy_mean']:.2%} (Std N/A)"
        )
        report.append(
            f"| {row['condition']} | {row['n_queries']} | {row['n_evaluations']} | {row['n_correct']} | {value} |"
        )
    report += [
        "",
        "For each demo method, average the queries within each construction seed first,",
        "then compute Mean/sample Std over seeds (ddof=1). Zero-shot is evaluated once per query.",
        "The 500 predictions are correlated through 100 queries, not 500 independent queries.",
        "Synthetic labels remain requested/unverified. No classification intervention.",
        "Failed/incomplete queries are NEVER replaced. Partial summaries use only complete",
        "matched queries and cannot be presented as the planned full-batch result.",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return payload


def verify_query_inputs(root, query_id, seeds):
    inputs = root / "inputs" / query_id
    query_root = root / query_id
    for src, dst in [
        (inputs / "query.json", query_root / "query.json"),
        (inputs / "query.txt", query_root / "query.txt"),
        *[
            (inputs / f"candidates_{seed}.json", query_root / f"seed_{seed}" / "candidates.json")
            for seed in seeds
        ],
    ]:
        if digest(src) != digest(dst):
            raise ValueError(f"Working query/candidate file differs from frozen input: {dst}")
    study = read_json(query_root / "study_manifest.json")
    template = read_json(inputs / "study_template.json")
    if {**study, "construction_complete": False, "error": None} != template:
        raise ValueError(f"Study configuration changed: {query_id}")


def main(argv=None):
    args = parse_args(argv)
    setup_logger("icl")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    plan, state = initialize(args)
    root = Path(args.output_dir)
    for query_id in plan["queries"]:
        verify_query_inputs(root, query_id, args.seeds)
    if args.prepare_only:
        log.info("Prepared %d fixed queries; no models loaded: %s", args.num_queries, root)
        return 0
    runtime = None
    state["error"] = None
    try:
        for query_id in plan["queries"]:
            query_root = root / query_id
            for name, module, command in stage_commands(
                args, query_root, root / "inputs" / "excluded_texts.json"
            ):
                key = f"{query_id}/{name}"
                previous = state["stages"].get(key)
                if previous and previous["status"] == "complete":
                    continue
                if previous and previous["status"] == "failed" and not args.retry_failed:
                    break
                output = Path(command[command.index("--output-dir") + 1])
                # A crashed/failed stage has no successful checkpoint. Preserve it
                # before retrying; never mix partial outputs into a new execution.
                if output.exists():
                    output.rename(
                        output.with_name(output.name + ".incomplete_" + uuid.uuid4().hex[:8])
                    )
                if name == "evaluation":
                    study = read_json(query_root / "study_manifest.json")
                    study.update(construction_complete=True, error=None)
                    augmentation.write_json(query_root / "study_manifest.json", study)
                record = {
                    "status": "running",
                    "output": output.relative_to(root).as_posix(),
                    "module": module,
                    "arguments": command,
                    "error": None,
                }
                state["stages"][key] = record
                augmentation.write_json(root / "checkpoints.json", state)
                log.info("Starting %s", key)
                if runtime is None:
                    runtime = load_runtime(args)
                try:
                    code = dispatch(module, command, runtime)
                except (RuntimeError, MemoryError):
                    # Device/OOM errors may poison shared CUDA state: abort; resume
                    # in a new process rather than silently continue on bad state.
                    raise
                except Exception as exc:
                    code = 1
                    record["error"] = f"{type(exc).__name__}: {exc}"
                record["returncode"] = code
                record["status"] = "complete" if code == 0 else "failed"
                if code == 0:
                    record["sha256"] = tree_hashes(output)
                else:
                    record["error"] = (
                        record["error"] or f"Stage returned {code}; inspect partial artifacts"
                    )
                    log.error("%s: %s", key, record["error"])
                augmentation.write_json(root / "checkpoints.json", state)
                if code:
                    break
            export_batch(root, plan, state)
        result = export_batch(root, plan, state)
        state["complete"] = result["complete"]
    except BaseException as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        augmentation.write_json(root / "checkpoints.json", state)
    log.info("Batch complete=%s; report: %s", state["complete"], root / "aggregate" / "report.md")
    return 0 if state["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
