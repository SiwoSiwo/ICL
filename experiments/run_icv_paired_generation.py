#!/usr/bin/env python
"""Paired generation stability study: one frozen seed pool, model, and vector.

Each generation seed defines a fixed label/reference/RNG plan shared by all
alphas. Failed slots are NOT retried, so rejection cannot change later prompts.
Fluency and semantic label correctness require the exported blind human review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import re
import statistics
from collections import Counter
from pathlib import Path

import torch

from experiments import run_icv_augmentation as base
from src.augmentation.icv import extract_vectors, load_examples, text_key
from src.datasets import get_task
from src.utils import set_seed, setup_logger

log = logging.getLogger("icl.icv_paired")
METRICS = [
    "acceptance_rate",
    "truncation_rate",
    "duplicate_or_excluded_rate",
    "empty_rate",
    "mean_repeated_trigram_fraction",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["sst5", "banking77", "agnews"])
    p.add_argument(
        "--seed-examples", required=True, help="Fixed selected seeds, not a candidate pool"
    )
    p.add_argument("--output-dir", required=True, help="New/empty directory")
    p.add_argument("--generation-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.01])
    p.add_argument(
        "--target-shots", type=int, default=10, help="Seeds plus proposed new slots; no retries"
    )
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--layers", default="all")
    p.add_argument("--vector-scope", choices=["global", "label"], default="global")
    p.add_argument("--aggregation", choices=["icv", "mean", "pca"], default="icv")
    p.add_argument("--context-per-label", type=int, default=2)
    p.add_argument("--max-extraction-tokens", type=int, default=1024)
    p.add_argument("--max-input-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--plain-prompts", action="store_true")
    p.add_argument("--exclude-texts", help="Same held-out text JSON for all conditions")
    args = p.parse_args(argv)
    if len(set(args.generation_seeds)) != len(args.generation_seeds) or any(
        not 0 <= seed < 2**32 for seed in args.generation_seeds
    ):
        p.error("generation-seeds must be unique integers in [0, 2**32)")
    if len(args.alphas) < 2 or 0.0 not in args.alphas or len(set(args.alphas)) != len(args.alphas):
        p.error("alphas must be distinct and include 0 plus at least one intervention")
    if any(not math.isfinite(alpha) for alpha in args.alphas):
        p.error("alphas must be finite")
    # Reuse the original runner's numeric validation and defaults.
    make_run_args(args, Path(args.output_dir) / "validation", args.generation_seeds[0], 0.0)
    return args


def make_run_args(args, directory, seed, alpha):
    flags = []
    shared = [
        "dataset",
        "seed_examples",
        "target_shots",
        "model",
        "device",
        "torch_dtype",
        "layers",
        "vector_scope",
        "aggregation",
        "context_per_label",
        "max_extraction_tokens",
        "max_input_tokens",
        "max_new_tokens",
        "temperature",
        "top_p",
        "exclude_texts",
    ]
    for name in shared:
        value = getattr(args, name)
        if value is not None:
            flags.extend(["--" + name.replace("_", "-"), str(value)])
    if args.plain_prompts:
        flags.append("--plain-prompts")
    flags.extend(["--output-dir", str(directory), "--seed", str(seed), "--alpha", str(alpha)])
    return base.parse_args(flags)


def trial_plan(task, examples, seed, count):
    labels = [label for label in task.label_names if any(ex["label"] == label for ex in examples)]
    counters = Counter()
    plan = []
    for slot in range(count):
        label = labels[slot % len(labels)]
        digest = hashlib.sha256(f"icv-paired-v1:{seed}:{slot}".encode()).digest()
        plan.append(
            {
                "label": label,
                "reference_attempt": counters[label],
                "sampling_seed": int.from_bytes(digest[:4], "big"),
                "trial_slot": slot + 1,
            }
        )
        counters[label] += 1
    return plan


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def repeated_trigram_fraction(text):
    """Descriptive repetition proxy, NOT an automatic fluency/quality score."""
    words = re.findall(r"\w+", text.casefold())
    grams = list(zip(words, words[1:], words[2:]))
    return (len(grams) - len(set(grams))) / len(grams) if grams else 0.0


def run_summary(metadata, trace, directory):
    n = len(trace)
    counts = Counter(record["rejection_reason"] for record in trace if not record["accepted"])
    return {
        "generation_seed": metadata["config"]["seed"],
        "alpha": metadata["config"]["alpha"],
        "run_dir": str(directory.name),
        "attempts": n,
        "accepted": metadata["num_generated"],
        "truncated": counts["max_tokens"],
        "duplicate_or_excluded": counts["duplicate_or_excluded"],
        "empty": counts["empty"],
        "acceptance_rate": metadata["num_generated"] / n if n else None,
        "truncation_rate": counts["max_tokens"] / n if n else None,
        "duplicate_or_excluded_rate": counts["duplicate_or_excluded"] / n if n else None,
        "empty_rate": counts["empty"] / n if n else None,
        "mean_repeated_trigram_fraction": (
            statistics.mean(repeated_trigram_fraction(row["raw_text"]) for row in trace)
            if n
            else None
        ),
        "budget_complete": metadata["budget_complete"],
        "pool_complete": metadata["complete"],
    }


def export_reports(out_dir, summaries):
    """Regenerate incrementally; blind review includes rejected slots, not only survivors."""
    if not summaries:
        return
    write_csv(out_dir / "summary.csv", summaries, list(summaries[0]))
    paired = []
    seeds = list(dict.fromkeys(row["generation_seed"] for row in summaries))
    for seed in seeds:
        rows = [row for row in summaries if row["generation_seed"] == seed]
        baseline = next((row for row in rows if row["alpha"] == 0), None)
        if baseline is None:
            continue
        for row in rows:
            if row["alpha"] != 0:
                paired.append(
                    {
                        "generation_seed": seed,
                        "alpha": row["alpha"],
                        **{f"delta_{key}": row[key] - baseline[key] for key in METRICS},
                    }
                )
    paired_fields = ["generation_seed", "alpha"] + [f"delta_{key}" for key in METRICS]
    write_csv(out_dir / "paired_deltas.csv", paired, paired_fields)
    aggregate = []
    for alpha in dict.fromkeys(row["alpha"] for row in summaries):
        group = [row for row in summaries if row["alpha"] == alpha]
        aggregate.append(
            {
                "alpha": alpha,
                "num_generation_seeds": len(group),
                "attempts": sum(row["attempts"] for row in group),
                "accepted": sum(row["accepted"] for row in group),
                **{
                    f"{metric}_mean": statistics.mean(row[metric] for row in group)
                    for metric in METRICS
                },
                **{
                    f"{metric}_std": (
                        statistics.stdev(row[metric] for row in group) if len(group) > 1 else 0.0
                    )
                    for metric in METRICS
                },
            }
        )
    write_csv(out_dir / "aggregate.csv", aggregate, list(aggregate[0]))
    review, key = [], []
    records = []
    for summary in summaries:
        directory = out_dir / summary["run_dir"]
        trace = [
            json.loads(line)
            for line in (directory / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        for record in trace:
            records.append((summary, record))
    by_condition = {}
    for summary, record in records:
        by_condition.setdefault((summary["generation_seed"], summary["alpha"]), []).append(record)
    for (seed, alpha), condition in by_condition.items():
        control = by_condition.get((seed, 0.0))
        if alpha == 0 or control is None:
            continue
        fields = ["prompt", "requested_label", "trial_slot", "sampling_seed", "reference_attempt"]
        if len(control) != len(condition) or any(
            any(a[field] != b[field] for field in fields) for a, b in zip(control, condition)
        ):
            raise ValueError(f"Pair alignment failed for generation seed {seed}, alpha {alpha}")
    # Stable opaque IDs prevent exposing alpha/seed via the ID. Identical texts
    # are still retained as separate trials (cross-run repetition is not rejection).
    random.Random(2026).shuffle(records)
    for i, (summary, record) in enumerate(records):
        review_id = f"R{i + 1:04d}"
        review.append(
            {
                "review_id": review_id,
                "requested_label": record["requested_label"],
                "text": record["raw_text"],
                "fluency_0_1_2": "",
                "on_task_0_1": "",
                "label_matches_0_1_u": "",
                "inferred_label": "",
                "notes": "",
            }
        )
        key.append(
            {
                "review_id": review_id,
                "generation_seed": summary["generation_seed"],
                "alpha": summary["alpha"],
                "trial_slot": record["trial_slot"],
                "sampling_seed": record["sampling_seed"],
                "accepted": record["accepted"],
                "rejection_reason": record["rejection_reason"],
                "run_dir": summary["run_dir"],
            }
        )
    review_fields = [
        "review_id",
        "requested_label",
        "text",
        "fluency_0_1_2",
        "on_task_0_1",
        "label_matches_0_1_u",
        "inferred_label",
        "notes",
    ]
    write_csv(out_dir / "review_blind.csv", review, review_fields)
    key_fields = [
        "review_id",
        "generation_seed",
        "alpha",
        "trial_slot",
        "sampling_seed",
        "accepted",
        "rejection_reason",
        "run_dir",
    ]
    write_csv(out_dir / "review_key.csv", key, key_fields)
    lines = [
        "# Paired generation stability (exploratory)",
        "",
        "Rates below are mechanical filters, NOT fluency or semantic label accuracy.",
        "Each alpha shares fixed prompts/references and per-slot sampling seeds; no retry filling.",
        "Sampling seed equality does not imply identical CUDA results across hardware or versions.",
        "",
        "| generation seed | alpha | accepted / attempts | truncated | duplicate/excluded | empty | repeated 3-gram fraction |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['generation_seed']} | {row['alpha']:g} | {row['accepted']}/{row['attempts']} | {row['truncated']} | {row['duplicate_or_excluded']} | {row['empty']} | {row['mean_repeated_trigram_fraction']:.4f} |"
        )
    lines += [
        "",
        "Repeated 3-gram fraction is a descriptive within-text repetition proxy, not a semantic quality metric.",
        "Exact duplicate/excluded rejection is a separate metric; cross-condition identical outputs are allowed.",
        "aggregate.csv reports means and sample standard deviations over generation seeds (not independent query pools).",
        "paired_deltas.csv is intervention minus alpha=0 for the same generation seed.",
        "Prompt, label, reference rotation, and sampling-seed alignment are checked for completed pairs.",
        "",
        "## Human review",
        "",
        "Wait until execution_complete=true before annotating: incremental exports can change review IDs.",
        "Give only review_blind.csv to reviewers; keep review_key.csv hidden until annotation is finished.",
        "Inspect selected_seeds.json separately for copying/near-duplication and record it in notes.",
        "Review every trial, including rejected ones. fluency: 0=broken/repetitive, 1=noticeably awkward, 2=fluent.",
        "on_task: 0=no, 1=yes. label_matches: 0=no, 1=yes, u=uncertain; enter inferred_label if possible.",
        "Fluency does not imply label correctness. Report uncertainty rather than treating it as correct.",
        "This fixes one selected seed pool: it measures generation randomness, not robustness across query/seed pools.",
        "There are few paired generation seeds; do not treat all trials as independent task-level replicates.",
        "Existing seed 42 was used during debugging; its inclusion is not new confirmation evidence.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None, *, loaded=None):
    args = parse_args(argv)
    setup_logger("icl")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    task = get_task(args.dataset)
    examples = load_examples(args.seed_examples, task.label_names)
    if len(examples) != 5:
        raise ValueError(f"This study requires exactly five fixed seeds, got {len(examples)}")
    if args.target_shots <= len(examples):
        raise ValueError("target-shots must exceed five to define generation trials")
    excluded = base.read_exclusions(args.exclude_texts)
    seed_payload = json.loads(Path(args.seed_examples).read_text(encoding="utf-8"))
    selection_query = seed_payload.get("query") if isinstance(seed_payload, dict) else None
    if isinstance(selection_query, str) and selection_query.strip():
        excluded.add(text_key(selection_query))
    if any(text_key(ex["text"]) in excluded for ex in examples):
        raise ValueError("Selected seeds overlap exclude-texts")
    out_dir = Path(args.output_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"Output directory must be new/empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Path(args.seed_examples).resolve()
    base.write_json(
        out_dir / "selected_seeds.json",
        {
            "method": "provided_fixed_pool",
            "source": str(source),
            "source_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "query": selection_query,
            "examples": examples,
        },
    )
    # Compute the vector once; generation seed never affects extraction or selection.
    initial = make_run_args(args, out_dir, 42, 0.0)
    set_seed(42)
    model, tokenizer, indices, model_name = loaded or base.load_causal_model(initial)
    vectors, pairs = extract_vectors(
        model,
        tokenizer,
        task,
        examples,
        indices,
        scope=args.vector_scope,
        aggregation=args.aggregation,
        max_tokens=args.max_extraction_tokens,
        chat=not args.plain_prompts,
    )
    torch.save(
        {"vectors": vectors, "layers": indices, "config": vars(args)}, out_dir / "vectors.pt"
    )
    base.write_json(out_dir / "extraction_pairs.json", pairs)
    plans = {
        str(seed): trial_plan(task, examples, seed, args.target_shots - 5)
        for seed in args.generation_seeds
    }
    manifest = {
        "method": "icv_paired_fixed_trials_v1",
        "config": vars(args),
        "model": model_name,
        "num_seed_examples": 5,
        "planned_runs": len(args.alphas) * len(args.generation_seeds),
        "completed_runs": 0,
        "execution_complete": False,
        "all_pools_complete": False,
        "trial_plans": plans,
        "protocol": "Fixed attempt budget, matched prompts and per-slot RNG; no adaptive retries",
        "human_quality_validation": "pending; fill review_blind.csv",
        "selection_query_excluded": bool(
            isinstance(selection_query, str) and selection_query.strip()
        ),
        "excluded_text_count": len(excluded),
        "error": None,
    }
    base.write_json(out_dir / "manifest.json", manifest)
    summaries = []
    try:
        for seed in args.generation_seeds:
            for index, alpha in enumerate(args.alphas):
                directory = out_dir / f"seed_{seed}_condition_{index}"
                directory.mkdir()
                run_args = make_run_args(args, directory, seed, alpha)
                base.write_json(directory / "selected_seeds.json", {"examples": examples})
                log.info(
                    "generation seed=%d alpha=%g (%d fixed trials)",
                    seed,
                    alpha,
                    len(plans[str(seed)]),
                )
                metadata = base.augment(
                    model,
                    tokenizer,
                    task,
                    examples,
                    vectors,
                    indices,
                    run_args,
                    directory,
                    excluded,
                    trial_plan=plans[str(seed)],
                )
                trace = [
                    json.loads(line)
                    for line in (directory / "attempts.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ]
                summaries.append(run_summary(metadata, trace, directory))
                manifest["completed_runs"] = len(summaries)
                export_reports(out_dir, summaries)
                base.write_json(out_dir / "manifest.json", manifest)
        manifest["execution_complete"] = True
        manifest["all_pools_complete"] = all(row["pool_complete"] for row in summaries)
    except Exception as exc:
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        base.write_json(out_dir / "manifest.json", manifest)
    log.info("Saved %d paired runs and blind review: %s", len(summaries), out_dir)
    # Execution can finish successfully while individual pools lack accepted demos.
    return 0 if manifest["all_pools_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
