#!/usr/bin/env python
"""Fixed labeled TRAIN query, seed-specific TopK+CoNE and paired augmentation.

Default: one 0-shot evaluation + five seeds x three demo conditions = 16 rows.
Gold is saved separately for evaluation only. Sequential subprocesses release
GPU memory between model stages. This is NOT held-out dataset accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiments.run_icv_augmentation import write_json
from src.augmentation.icv import text_key
from src.augmentation.seed_selection import prepare_candidates
from src.datasets import get_task, load_split
from src.utils import setup_logger

log = logging.getLogger("icl.icv_labeled_pilot")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_METHOD = "icv_labeled_train_query_multiseed_v2"


def argument_parser():
    """Shared model/protocol options for single-query and batch entry points."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["sst5", "banking77", "agnews"], default="sst5")
    p.add_argument("--output-dir", required=True, help="New/empty root; never resume or overwrite")
    p.add_argument(
        "--query-seed",
        "--seed",
        dest="query_seed",
        type=int,
        default=42,
        help="Select the single fixed query; separate from construction seeds",
    )
    p.add_argument(
        "--query-index", type=int, help="Optional index into the full loader-returned train pool"
    )
    p.add_argument(
        "--candidate-limit", type=int, default=200, help="Candidates PER construction seed; 0=all"
    )
    p.add_argument("--retrieve-k", type=int, default=30)
    p.add_argument(
        "--seeds",
        "--generation-seeds",
        dest="seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456, 789, 2026],
        help="Each controls candidate sampling and paired generation",
    )
    p.add_argument("--target-shots", type=int, default=10)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--embedding-model", default="./minilm-local")
    p.add_argument("--device", default="cuda")
    p.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--layers", default="all")
    p.add_argument("--aggregation", choices=["icv", "mean", "pca"], default="icv")
    p.add_argument("--vector-scope", choices=["global", "label"], default="global")
    p.add_argument("--context-per-label", type=int, default=2)
    p.add_argument("--max-extraction-tokens", type=int, default=1024)
    p.add_argument("--max-input-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--cone-max-length", type=int, default=1024)
    p.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Classification token budget; fail on truncation",
    )
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument(
        "--plain-prompts",
        action="store_true",
        help="Plain generation/extraction for non-chat models",
    )
    p.add_argument(
        "--use-chat-template",
        action="store_true",
        help="Chat classification; default plain matches scaling",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Save fixed query, per-seed candidates and commands; no model loading",
    )
    return p


def parse_args(argv=None):
    p = argument_parser()
    return validate_args(p.parse_args(argv), p)


def validate_args(args, p):
    if not 0 <= args.query_seed < 2**32:
        p.error("query-seed must be in [0, 2**32)")
    if args.query_index is not None and args.query_index < 0:
        p.error("query-index must be nonnegative")
    if (
        args.retrieve_k < 5
        or args.candidate_limit < 0
        or 0 < args.candidate_limit < args.retrieve_k
    ):
        p.error("require retrieve-k>=5 and candidate-limit=0 or >=retrieve-k")
    if args.target_shots <= 5 or args.context_per_label < 0:
        p.error("target-shots must exceed five and context-per-label must be nonnegative")
    if (
        len(args.seeds) < 2
        or len(set(args.seeds)) != len(args.seeds)
        or any(not 0 <= seed < 2**32 for seed in args.seeds)
    ):
        p.error("need at least two distinct construction seeds in [0, 2**32)")
    if (
        min(
            args.max_extraction_tokens,
            args.max_input_tokens,
            args.max_new_tokens,
            args.cone_max_length,
        )
        < 1
        or args.max_length < 2
    ):
        p.error("token limits must be positive and classification max-length at least two")
    if not np.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        p.error("invalid temperature/top-p")
    for name in ("model", "embedding_model"):
        value = getattr(args, name)
        path = Path(value).expanduser()
        if path.is_dir():
            setattr(args, name, str(path.resolve()))
        elif path.is_absolute() or value.startswith(("./", "../", "~", ".\\", "..\\")):
            p.error(f"Local {name.replace('_', '-')} directory does not exist: {value}")
    return args


def prepare_inputs(task, texts, labels, args):
    """Choose ONE fixed query and filter the full pool; do not sample candidates yet."""
    if len(texts) != len(labels) or len(texts) < 6:
        raise ValueError("Need matching train texts/labels with at least six rows")
    if any(
        not isinstance(text, str) or not text.strip() or label not in task.label_names
        for text, label in zip(texts, labels)
    ):
        raise ValueError("Training pool contains empty text or invalid labels")
    index = args.query_index
    if index is None:
        index = int(np.random.default_rng([args.query_seed, 0]).integers(len(texts)))
    if index >= len(texts):
        raise ValueError(f"query-index={index} exceeds train pool size={len(texts)}")
    query_text = texts[index].strip()
    query_key = text_key(query_text)
    query_matches = [i for i, text in enumerate(texts) if text_key(text) == query_key]
    if len({labels[i] for i in query_matches}) != 1:
        raise ValueError("Conflicting training labels for the sampled query text")
    rows = [
        {"text": text.strip(), "label": label, "train_pool_index": i}
        for i, (text, label) in enumerate(zip(texts, labels))
    ]
    eligible, filters = prepare_candidates(rows, query_text, set(), k=args.retrieve_k)
    annotation = {
        "dataset": task.name,
        "split": "train",
        "text": query_text,
        "label": labels[index],
        "label_source": "dataset_train_label",
        "train_pool_index": index,
        "index_semantics": "index into load_split(task, train, num_samples=None) output, not guaranteed raw Hub row ID",
        "sampling_seed": args.query_seed,
        "query_selection": (
            "explicit_index" if args.query_index is not None else "uniform_index_rng"
        ),
        "num_train_rows": len(texts),
        "excluded_matching_train_indices": query_matches,
        "training_pool_sha256": hashlib.sha256(
            json.dumps(list(zip(texts, labels)), ensure_ascii=False).encode()
        ).hexdigest(),
    }
    return annotation, eligible, filters


def sample_candidates(eligible, seed, limit):
    """Separate RNG stream from query selection and per-slot generation sampling."""
    if limit and len(eligible) > limit:
        indices = np.random.default_rng([seed, 1]).choice(len(eligible), limit, replace=False)
        return [eligible[int(i)] for i in indices]
    return list(eligible)


def stage_commands(args, root):
    """Select/augment each seed separately, then evaluate the 1+3N saved pools."""
    common = [
        "--dataset",
        args.dataset,
        "--model",
        args.model,
        "--device",
        args.device,
        "--torch-dtype",
        args.torch_dtype,
        "--layers",
        args.layers,
        "--aggregation",
        args.aggregation,
        "--vector-scope",
        args.vector_scope,
        "--context-per-label",
        str(args.context_per_label),
        "--max-extraction-tokens",
        str(args.max_extraction_tokens),
        "--max-input-tokens",
        str(args.max_input_tokens),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
    ]
    if args.plain_prompts:
        common.append("--plain-prompts")
    stages = []
    for seed in args.seeds:
        seed_root = root / f"seed_{seed}"
        selection = [
            sys.executable,
            "-m",
            "experiments.run_icv_augmentation",
            *common,
            "--candidate-examples",
            str(seed_root / "candidates.json"),
            "--selection-query-file",
            str(root / "query.txt"),
            "--num-seed-examples",
            "5",
            "--retrieve-k",
            str(args.retrieve_k),
            "--embedding-model",
            args.embedding_model,
            "--embedding-device",
            "cpu",
            "--cone-batch-size",
            "1",
            "--cone-max-length",
            str(args.cone_max_length),
            "--target-shots",
            "5",
            "--alpha",
            "0",
            "--seed",
            str(seed),
            "--output-dir",
            str(seed_root / "selection"),
        ]
        generation = [
            sys.executable,
            "-m",
            "experiments.run_icv_paired_generation",
            *common,
            "--seed-examples",
            str(seed_root / "selection" / "selected_seeds.json"),
            "--generation-seeds",
            str(seed),
            "--alphas",
            "0",
            "0.01",
            "--target-shots",
            str(args.target_shots),
            "--output-dir",
            str(seed_root / "paired"),
        ]
        stages.extend(
            [(f"selection_seed_{seed}", selection), (f"paired_generation_seed_{seed}", generation)]
        )
    evaluation = [
        sys.executable,
        "-m",
        "experiments.evaluate_icv_paired_pools",
        "--paired-dir",
        str(root),
        "--query-example",
        str(root / "query.json"),
        "--model",
        args.model,
        "--device",
        args.device,
        "--torch-dtype",
        args.torch_dtype,
        "--scoring-batch-size",
        "1",
        "--max-length",
        str(args.max_length),
        "--embedding-model",
        args.embedding_model,
        "--embedding-device",
        "cpu",
        "--output-dir",
        str(root / "evaluation"),
    ]
    if args.use_chat_template:
        evaluation.append("--use-chat-template")
    return stages + [("evaluation", evaluation)]


def main(argv=None):
    args = parse_args(argv)
    setup_logger("icl")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    root = Path(args.output_dir).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f"Output directory must be new/empty: {root}")
    task = get_task(args.dataset)
    texts, labels = load_split(task, "train", None, args.query_seed)
    # Query is selected once, OUTSIDE the construction-seed loop.
    annotation, eligible, filters = prepare_inputs(task, texts, labels, args)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "query.json", annotation)
    (root / "query.txt").write_text(annotation["text"], encoding="utf-8")
    candidate_counts = {}
    for seed in args.seeds:
        candidates = sample_candidates(eligible, seed, args.candidate_limit)
        seed_root = root / f"seed_{seed}"
        seed_root.mkdir()
        write_json(seed_root / "candidates.json", {"sampling_seed": seed, "examples": candidates})
        candidate_counts[str(seed)] = len(candidates)
    if len(eligible) <= args.candidate_limit or args.candidate_limit == 0:
        log.warning(
            "All candidates used: TopK+CoNE may be identical across seeds; no artificial diversity is enforced"
        )
    study = {
        "method": STUDY_METHOD,
        "config": {**vars(args), "generation_seeds": args.seeds, "alphas": [0.0, 0.01]},
        "construction_complete": False,
        "expected_evaluation_rows": 1 + 3 * len(args.seeds),
        "aggregation_unit": "construction_seed_for_one_fixed_query",
        "query_text_only": "query.txt",
        "candidate_counts": candidate_counts,
        "candidate_filters": filters,
        "error": None,
    }
    write_json(root / "study_manifest.json", study)
    status = {
        "method": STUDY_METHOD,
        "config": vars(args),
        "query_annotation": "query.json",
        "complete": False,
        "prepared": True,
        "error": None,
        "scope": "One fixed training query excluded from every candidate pool; not held-out dataset accuracy",
        "stages": [
            {"name": name, "command": command, "returncode": None}
            for name, command in stage_commands(args, root)
        ],
    }
    write_json(root / "pipeline.json", status)
    log.info(
        "Prepared ONE fixed query, %d construction seeds, %d planned evaluation rows: %s",
        len(args.seeds),
        study["expected_evaluation_rows"],
        root,
    )
    if args.prepare_only:
        return 0
    try:
        for record in status["stages"]:
            if record["name"] == "evaluation":
                study["construction_complete"] = True
                write_json(root / "study_manifest.json", study)
            log.info("Starting %s (separate process, sequential GPU allocation)", record["name"])
            result = subprocess.run(record["command"], cwd=PROJECT_ROOT, check=False)
            record["returncode"] = result.returncode
            write_json(root / "pipeline.json", status)
            if result.returncode != 0:
                status["error"] = (
                    f"Stage {record['name']} exited with code {result.returncode}; inspect saved partial outputs"
                )
                return result.returncode
        status["complete"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # An evaluation failure does not invalidate previously completed generation.
        if not study["construction_complete"]:
            study["error"] = status["error"]
        write_json(root / "study_manifest.json", study)
        write_json(root / "pipeline.json", status)
    log.info(
        "Finished 1+3N evaluations; Mean ± Std / accuracy: %s", root / "evaluation" / "report.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
