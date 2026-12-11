#!/usr/bin/env python
"""Supplement a frozen ICV batch with real TopK+CoNE-10 and Random-10 demos.

Never regenerates synthetic examples or changes the source batch. Scores all
frozen queries; reports real-only results separately from matched six-method
results so generation failures cannot silently change comparison denominators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import uuid
from pathlib import Path

import numpy as np

from experiments import evaluate_icv_paired_pools as evaluation
from experiments import run_icv_multiquery as batch
from experiments.run_icv_augmentation import write_json
from experiments.run_icv_paired_generation import write_csv
from src.augmentation.icv import load_examples, text_key
from src.augmentation.seed_selection import prepare_candidates, select_topk_cone
from src.datasets import get_task
from src.models.hf import HFCausalModel
from src.models.scoring import LMScorer
from src.prompting import PromptBuilder
from src.utils import set_seed, setup_logger
from src.utils.minilm import MiniLMEmbedder

log = logging.getLogger("icl.real_baselines")
METHOD = "icv_real_10shot_supplement_v1"
REAL = ("zero_shot", "topk_cone10", "random10")
SIX = (*evaluation.CONDITIONS, *REAL[1:])
REAL_PAIRS = (("topk_cone10", "zero_shot"), ("random10", "zero_shot"), ("topk_cone10", "random10"))
SIX_PAIRS = (
    *REAL_PAIRS,
    ("topk_cone10", "topk_cone"),
    ("alpha0", "topk_cone10"),
    ("alpha001", "topk_cone10"),
    ("alpha0", "random10"),
    ("alpha001", "random10"),
    ("alpha0", "topk_cone"),
    ("alpha001", "topk_cone"),
    ("alpha001", "alpha0"),
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source-dir", required=True, help="Original batch root, not aggregate directory"
    )
    p.add_argument("--output-dir", required=True, help="New directory outside the source batch")
    p.add_argument("--device", help="Default: source device; scoring protocol remains frozen")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    args = p.parse_args(argv)
    args.source_dir = str(Path(args.source_dir).resolve())
    args.output_dir = str(Path(args.output_dir).resolve())
    source, out = Path(args.source_dir), Path(args.output_dir)
    if source == out or source in out.parents or out in source.parents:
        p.error("source and output must be separate, non-nested directories")
    if args.retry_failed and not args.resume:
        p.error("--retry-failed requires --resume")
    return args


def source_inputs(source):
    """Verify only artifacts used here, including original evaluation provenance."""
    plan = batch.read_json(source / "batch_manifest.json")
    state = batch.read_json(source / "checkpoints.json")
    if plan.get("method") != batch.METHOD or state["plan_sha256"] != batch.digest(
        source / "batch_manifest.json"
    ):
        raise ValueError("Invalid source batch manifest/checkpoint")
    config = plan["config"]
    if config["target_shots"] != 10 or config["retrieve_k"] < 10:
        raise ValueError("Need a source with target-shots=10 and retrieve-k>=10")
    if batch.tree_hashes(source / "inputs") != plan["input_sha256"]:
        raise ValueError("Frozen source inputs changed")
    annotations = batch.read_json(source / "inputs/queries.json")["examples"]
    if [a["query_id"] for a in annotations] != plan["queries"]:
        raise ValueError("Source query order/IDs changed")
    task = get_task(config["dataset"])
    excluded = {text_key(a["text"]) for a in annotations}
    if len(excluded) != len(annotations):
        raise ValueError("Source queries must have unique normalized texts")
    originals, signatures = {}, {
        "batch_manifest.json": batch.digest(source / "batch_manifest.json"),
        "checkpoints.json": batch.digest(source / "checkpoints.json"),
    }
    for a in annotations:
        qid = a["query_id"]
        if (
            a != batch.read_json(source / "inputs" / qid / "query.json")
            or a["label"] not in task.label_names
        ):
            raise ValueError(f"Source query annotation changed: {qid}")
        batch.verify_query_inputs(source, qid, config["seeds"])
        for seed in config["seeds"]:
            path = source / "inputs" / qid / f"candidates_{seed}.json"
            payload = batch.read_json(path)
            candidates = load_examples(path, task.label_names)
            eligible, counts = prepare_candidates(candidates, a["text"], excluded, k=10)
            if payload["sampling_seed"] != seed or counts or len(eligible) != len(candidates):
                raise ValueError(f"Invalid or contaminated frozen candidates: {path}")
            record = state["stages"].get(f"{qid}/selection_seed_{seed}", {})
            if record.get("status") == "complete":
                rel = f"{qid}/seed_{seed}/selection/selected_seeds.json"
                if batch.digest(source / rel) != record["sha256"]["selected_seeds.json"]:
                    raise ValueError(f"Source selection changed: {rel}")
                signatures[rel] = batch.digest(source / rel)
        record = state["stages"].get(f"{qid}/evaluation", {})
        if record.get("status") != "complete":
            continue
        path = source / qid / "evaluation/evaluation.json"
        if batch.digest(path) != record["sha256"]["evaluation.json"]:
            raise ValueError(f"Source evaluation changed: {qid}")
        payload = batch.read_json(path)
        expected = {
            (c, s)
            for c in evaluation.CONDITIONS
            for s in ([None] if c == "zero_shot" else config["seeds"])
        }
        keys = [(r["condition"], r["construction_seed"]) for r in payload["rows"]]
        if (
            not payload.get("complete")
            or payload.get("error")
            or payload["query_annotation"] != a
            or len(keys) != len(expected)
            or set(keys) != expected
            or payload.get("classification_intervention") is not False
            or payload["classification_prompt_mode"]
            != ("chat" if config["use_chat_template"] else "plain")
        ):
            raise ValueError(f"Incomplete/mismatched original evaluation: {qid}")
        for key in ("model", "torch_dtype", "max_length", "use_chat_template"):
            if payload["config"][key] != config[key]:
                raise ValueError(f"Source evaluation scoring configuration differs: {key}")
        # Validate original demo pools, pair traces, candidate membership and hashes.
        _, _, _, _, _, hashes = evaluation.load_evaluation_study(source / qid, a["label"])
        for key, value in hashes.items():
            old = {k.replace(chr(92), "/"): v for k, v in payload["source_file_sha256"].items()}
            if old.get(key.replace(chr(92), "/")) != value:
                raise ValueError(f"Original evaluation provenance changed: {qid}/{key}")
        signatures[f"{qid}/evaluation/evaluation.json"] = batch.digest(path)
        originals[qid] = payload
    return plan, state, annotations, originals, signatures


def select_pools(source, annotation, seed, config, state, runtime):
    task = get_task(config["dataset"])
    qid = annotation["query_id"]
    path = source / "inputs" / qid / f"candidates_{seed}.json"
    candidates = load_examples(path, task.label_names)
    eligible, _ = prepare_candidates(candidates, annotation["text"], set(), k=10)
    record = state["stages"].get(f"{qid}/selection_seed_{seed}", {})
    if record.get("status") == "complete":
        snapshot = batch.read_json(source / qid / f"seed_{seed}/selection/selected_seeds.json")
        if (
            snapshot["eligible_pool_sha256"]
            != hashlib.sha256(
                json.dumps(eligible, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            or snapshot["candidate_count"] != len(eligible)
            or snapshot["cone_model"] != config["model"]
            or snapshot["cone_max_length"] != config["cone_max_length"]
        ):
            raise ValueError("Saved CoNE ranking candidate/model provenance differs")
        retrieved = snapshot["retrieved_candidates"]
        positions = {ex["candidate_source_index"]: i for i, ex in enumerate(eligible)}
        ids = [r["candidate_source_index"] for r in retrieved]
        if (
            snapshot["query"] != annotation["text"]
            or snapshot["k"] != 5
            or snapshot["retrieve_k_requested"] != config["retrieve_k"]
            or len(ids) != min(config["retrieve_k"], len(eligible))
            or len(set(ids)) != len(ids)
            or any(i not in positions for i in ids)
            or not all(math.isfinite(r[k]) for r in retrieved for k in ("query_nll", "similarity"))
        ):
            raise ValueError("Invalid saved CoNE ranking")
        ranked = sorted(
            retrieved, key=lambda r: (r["query_nll"], positions[r["candidate_source_index"]])
        )
        chosen = [
            {
                **eligible[positions[r["candidate_source_index"]]],
                "selection_rank": i + 1,
                "selection_similarity": r["similarity"],
                "selection_query_nll": r["query_nll"],
            }
            for i, r in enumerate(ranked[:10])
        ]
        if chosen[:5] != snapshot["examples"]:
            raise ValueError("Recovered CoNE ranking does not reproduce original five demos")
        ranking_source = "saved_full_shortlist_NLL_ranking"
    else:
        model, embedder = runtime
        scorer = LMScorer(
            model=model.model,
            tokenizer=model.tokenizer,
            max_length=config["cone_max_length"],
            batch_size=1,
        )
        chosen, _ = select_topk_cone(
            task,
            eligible,
            annotation["text"],
            embedder,
            scorer,
            retrieve_k=config["retrieve_k"],
            k=10,
        )
        ranking_source = "recomputed_from_same_frozen_candidates"
    # Independent stream: never consumes or changes the candidate sampling stream.
    rng = np.random.default_rng([seed, 2, annotation["train_pool_index"]])
    random = [eligible[int(i)] for i in rng.choice(len(eligible), 10, replace=False)]
    return {"topk_cone10": chosen, "random10": random}, ranking_source


def load_runtime(config, device):
    embedder = MiniLMEmbedder(config["embedding_model"], device="cpu")
    model = HFCausalModel(
        model_name=config["model"],
        device=device or config["device"],
        torch_dtype=config["torch_dtype"],
        max_length=config["max_length"],
        scoring_batch_size=1,
        use_chat_template=config["use_chat_template"],
        local_files_only=Path(config["model"]).is_dir(),
    )
    return model, embedder


def score_query(source, annotation, config, state, original, runtime):
    model, embedder = runtime
    task = get_task(config["dataset"])
    builder = PromptBuilder(task.instruction)
    labels = list(task.label_names)
    cache = dict(original["scored_prompts"]) if original else {}
    rows, plans = [], {}
    query = annotation["text"]
    query_emb = embedder.encode(query)
    baseline = None
    for seed in config["seeds"]:
        pools, ranking_source = select_pools(source, annotation, seed, config, state, runtime)
        plans[str(seed)] = {"ranking_source": ranking_source, "pools": pools}
        for condition in REAL:
            if condition == "zero_shot" and rows:
                continue
            examples = [] if condition == "zero_shot" else pools[condition]
            prompt = builder.build_prompt(
                task.format_demos([e["text"] for e in examples], [e["label"] for e in examples]),
                task.format_query(query),
            )
            key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if key not in cache:
                cache[key] = {
                    **evaluation.score_prompt(model, prompt, task.choices()),
                    "prompt": prompt,
                    "examples": examples,
                }
            scored = cache[key]
            if scored["prompt"] != prompt:
                raise ValueError("Cached prompt differs from its hash")
            metrics, probs = evaluation.distribution_metrics(
                scored["log_probs"], labels, baseline, annotation["label"]
            )
            if baseline is None:
                baseline = probs
            similarity = (
                float(
                    np.mean(np.asarray(embedder.encode([e["text"] for e in examples])) @ query_emb)
                )
                if examples
                else 0.0
            )
            if not math.isfinite(similarity):
                raise ValueError("Nonfinite similarity")
            rows.append(
                {
                    "query_id": annotation["query_id"],
                    "train_pool_index": annotation["train_pool_index"],
                    "generation_seed": None if condition == "zero_shot" else seed,
                    "construction_seed": None if condition == "zero_shot" else seed,
                    "condition": condition,
                    "query_label": annotation["label"],
                    "shots": len(examples),
                    "prompt_sha256": key,
                    "prompt_tokens": scored["prompt_tokens"],
                    "max_sequence_tokens": scored["max_sequence_tokens"],
                    "avg_similarity": similarity,
                    **metrics,
                }
            )
    return {
        "query_annotation": annotation,
        "complete": True,
        "rows": rows,
        "demo_plans": plans,
        "scored_prompts": cache,
        "reused_zero_shot": original is not None,
        "classification_intervention": False,
    }


def export(root, plan, checkpoints, originals, annotations):
    config = plan["source_config"]
    seeds = config["seeds"]
    labels = get_task(config["dataset"]).label_names
    rows, matched, completed, matched_ids = [], [], [], []
    for annotation in annotations:
        qid = annotation["query_id"]
        record = checkpoints["queries"].get(qid, {})
        if record.get("status") != "complete":
            continue
        payload = batch.read_json(root / qid / "evaluation.json")
        if not payload["complete"] or payload["query_annotation"] != annotation:
            raise ValueError("Supplement query annotation/completion changed")
        expected = {(c, s) for c in REAL for s in ([None] if c == "zero_shot" else seeds)}
        keys = [(r["condition"], r["construction_seed"]) for r in payload["rows"]]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError("Supplement evaluation rows incomplete/duplicated")
        rows += payload["rows"]
        completed.append(qid)
        if qid in originals:
            matched_ids.append(qid)
            matched += [
                {"query_id": qid, "train_pool_index": annotation["train_pool_index"], **r}
                for r in originals[qid]["rows"]
            ]
            matched += [r for r in payload["rows"] if r["condition"] != "zero_shot"]
    result = {
        "method": METHOD,
        "baseline_complete": len(completed) == len(annotations),
        "six_method_complete": len(matched_ids) == len(annotations),
        "n_planned_queries": len(annotations),
        "n_baseline_queries": len(completed),
        "n_matched_queries": len(matched_ids),
        "matched_query_ids": matched_ids,
        "unmatched_query_ids": [
            a["query_id"] for a in annotations if a["query_id"] not in matched_ids
        ],
        "scope": "Training-pool queries; NOT held-out dataset test accuracy",
        "warning": (
            None
            if len(matched_ids) == len(annotations)
            else "Six-method results are PROVISIONAL matched available cases, not the planned full batch."
        ),
    }
    report = [
        "# Real 10-shot controls for the frozen ICV batch",
        "",
        f"Real-baseline queries: {len(completed)}/{len(annotations)}; matched six-method queries: {len(matched_ids)}/{len(annotations)}.",
        "",
        result["scope"],
        "",
        result["warning"] or "All frozen queries matched.",
    ]
    for name, values, conditions, comparisons in (
        ("real_only", rows, REAL, REAL_PAIRS),
        ("matched_six", matched, SIX, SIX_PAIRS),
    ):
        directory = root / name
        directory.mkdir(exist_ok=True)
        per_seed, summary = batch.aggregate_rows(values, seeds, conditions=conditions)
        deltas, delta_seed, delta_summary = batch.aggregate_deltas(
            values, seeds, labels, comparisons=comparisons
        )
        for filename, data in (
            ("per_query.csv", values),
            ("per_seed.csv", per_seed),
            ("summary.csv", summary),
            ("paired_deltas.csv", deltas),
            ("paired_per_seed.csv", delta_seed),
            ("paired_summary.csv", delta_summary),
        ):
            if data:
                write_csv(directory / filename, data, list(data[0]))
        result[name] = {
            "n_evaluations": len(values),
            "summary": summary,
            "paired_summary": delta_summary,
        }
        report += [
            "",
            f"## {name}",
            "",
            "| Method | Queries | Accuracy Mean ± sample Std |",
            "|---|---:|---:|",
        ]
        for row in summary:
            std = row["accuracy_std"]
            cell = f"{row['accuracy_mean']:.2%}" + (
                f" ± {std:.2%}" if std is not None else " (Std N/A)"
            )
            report.append(f"| {row['condition']} | {row['n_queries']} | {cell} |")
    report += [
        "",
        "Average queries within each seed, then sample Std across seeds (ddof=1).",
        "Equal 10-shot counts do not imply equal token counts or label distributions.",
        "Random uses the same frozen candidate pool, without replacement or label balancing.",
        "No synthetic regeneration, no query replacement, no classification intervention.",
    ]
    write_json(root / "aggregate.json", result)
    (root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    args = parse_args(argv)
    setup_logger("icl")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    source, root = Path(args.source_dir), Path(args.output_dir)
    source_plan, source_state, annotations, originals, signatures = source_inputs(source)
    config = {
        k: v for k, v in vars(args).items() if k not in {"resume", "retry_failed", "prepare_only"}
    }
    plan = {
        "method": METHOD,
        "config": config,
        "source_config": source_plan["config"],
        "source_sha256": signatures,
        "source_input_sha256": source_plan["input_sha256"],
        "queries": source_plan["queries"],
        "random_rng": "numpy.default_rng([construction_seed, 2, query_train_pool_index])",
    }
    if args.resume:
        if batch.read_json(root / "manifest.json") != plan:
            raise ValueError("Supplement source/config changed; keep original inputs and arguments")
        checkpoints = batch.read_json(root / "checkpoints.json")
        if checkpoints.get("plan_sha256") != batch.digest(root / "manifest.json"):
            raise ValueError("Supplement manifest changed since checkpoint creation")
        for qid, record in checkpoints["queries"].items():
            if record["status"] == "complete" and batch.tree_hashes(root / qid) != record["sha256"]:
                raise ValueError(f"Completed supplement artifacts changed: {qid}")
    else:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ValueError("Use a new/empty output directory or --resume")
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "manifest.json", plan)
        checkpoints = {
            "plan_sha256": batch.digest(root / "manifest.json"),
            "queries": {},
            "error": None,
        }
        write_json(root / "checkpoints.json", checkpoints)
    if args.prepare_only:
        log.info(
            "Validated %d frozen queries, %d completed originals; no models loaded",
            len(annotations),
            len(originals),
        )
        return 0
    set_seed(42)
    runtime = None
    checkpoints["error"] = None
    try:
        for annotation in annotations:
            qid = annotation["query_id"]
            previous = checkpoints["queries"].get(qid, {})
            if previous.get("status") == "complete" or (
                previous.get("status") == "failed" and not args.retry_failed
            ):
                continue
            out = root / qid
            if out.exists():
                out.rename(out.with_name(qid + ".incomplete_" + uuid.uuid4().hex[:8]))
            out.mkdir()
            record = {"status": "running", "error": None}
            checkpoints["queries"][qid] = record
            write_json(root / "checkpoints.json", checkpoints)
            log.info("Scoring real 10-shot controls: %s", qid)
            if runtime is None:
                runtime = load_runtime(source_plan["config"], args.device)
            try:
                payload = score_query(
                    source,
                    annotation,
                    source_plan["config"],
                    source_state,
                    originals.get(qid),
                    runtime,
                )
                write_json(out / "evaluation.json", payload)
                record.update(status="complete", sha256=batch.tree_hashes(out))
            except (RuntimeError, MemoryError):
                raise
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                log.error("%s: %s", qid, record["error"])
            write_json(root / "checkpoints.json", checkpoints)
            export(root, plan, checkpoints, originals, annotations)
        result = export(root, plan, checkpoints, originals, annotations)
    except BaseException as exc:
        checkpoints["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(root / "checkpoints.json", checkpoints)
    log.info(
        "Real baselines complete=%s; six methods complete=%s; report: %s",
        result["baseline_complete"],
        result["six_method_complete"],
        root / "report.md",
    )
    return 0 if result["baseline_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
