#!/usr/bin/env python
"""Select five TopK+CoNE seeds, extract an ICV vector, and generate extra demos.

Example (query-conditioned selection from the task training pool):
    python -m experiments.run_icv_augmentation --dataset sst5
        --selection-query-file examples/icv/query_sst5.txt
        --embedding-model ./minilm-local --target-shots 100
        --output-dir results/icv/sst5_alpha01 --alpha 0.1

Alternatively, --seed-examples bypasses automatic selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.augmentation.icv import (
    build_generation_prompt,
    decoder_parts,
    extract_vectors,
    generate_text,
    layer_indices,
    load_examples,
    steering,
    text_key,
)
from src.augmentation.seed_selection import prepare_candidates, select_topk_cone
from src.datasets import get_task, load_train_without_holdout
from src.models.scoring import LMScorer
from src.utils import set_seed, setup_logger
from src.utils.minilm import MiniLMEmbedder

log = logging.getLogger("icl.icv_augmentation")
REFERENCE = "https://github.com/shengliu66/ICV"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset", required=True, choices=["sst5", "banking77", "agnews"])
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--seed-examples", help="Already selected seeds; bypass TopK+CoNE")
    inputs.add_argument(
        "--candidate-examples", help="Candidate JSON pool; default: task training pool"
    )
    query = p.add_mutually_exclusive_group()
    query.add_argument("--selection-query", help="Unlabeled query text for TopK+CoNE selection")
    query.add_argument(
        "--selection-query-file", help="UTF-8 plain text file containing ONE unlabeled query"
    )
    p.add_argument("--num-seed-examples", type=int, default=5)
    p.add_argument(
        "--retrieve-k", type=int, default=30, help="Similarity shortlist size before CoNE"
    )
    p.add_argument(
        "--candidate-limit", type=int, default=None, help="Optional training pool sample limit"
    )
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--embedding-device", default="cpu", help="Default cpu avoids extra GPU memory")
    p.add_argument("--cone-max-length", type=int, default=1024)
    p.add_argument("--cone-batch-size", type=int, default=1)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument(
        "--target-shots", type=int, default=100, help="Original plus accepted generated examples"
    )
    p.add_argument(
        "--output-dir", required=True, help="New/empty directory; never silently overwrite a run"
    )
    p.add_argument("--vector-scope", choices=["global", "label"], default="global")
    p.add_argument("--aggregation", choices=["icv", "mean", "pca"], default="icv")
    p.add_argument(
        "--layers", default="all", help="all or comma-separated zero-based layer indices"
    )
    p.add_argument(
        "--alpha", type=float, default=0.1, help="0 disables intervention for a baseline"
    )
    p.add_argument(
        "--context-per-label",
        type=int,
        default=2,
        help="Original same-label references in generation prompt; 0 allowed",
    )
    p.add_argument("--max-extraction-tokens", type=int, default=1024)
    p.add_argument("--max-input-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument(
        "--max-attempts",
        type=int,
        default=None,
        help="Default: 5 times the requested generated count",
    )
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None, help="Default cuda if available, else cpu")
    p.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument(
        "--plain-prompts",
        action="store_true",
        help="Explicit fallback for models with no chat template",
    )
    p.add_argument(
        "--exclude-texts", help="Optional JSON list of held-out texts or {examples: [{text: ...}]}"
    )
    args = p.parse_args(argv)
    has_query = args.selection_query is not None or args.selection_query_file is not None
    if args.seed_examples and has_query:
        p.error("--seed-examples bypasses selection; do not supply a selection query")
    if not args.seed_examples and not has_query:
        p.error("TopK+CoNE requires --selection-query or --selection-query-file")
    if not 1 <= args.num_seed_examples <= args.retrieve_k:
        p.error("require 1 <= num-seed-examples <= retrieve-k")
    if min(args.cone_batch_size, args.cone_max_length) < 1:
        p.error("CoNE batch size and max length must be positive")
    if args.candidate_limit is not None and args.candidate_limit < args.num_seed_examples:
        p.error("candidate-limit must be at least num-seed-examples")
    if not args.seed_examples and args.target_shots < args.num_seed_examples:
        p.error("target-shots must be at least num-seed-examples")
    if args.target_shots <= 0 or args.context_per_label < 0:
        p.error("target-shots must be positive and context-per-label nonnegative")
    if any(
        x <= 0 for x in (args.max_extraction_tokens, args.max_input_tokens, args.max_new_tokens)
    ):
        p.error("Token limits must be positive")
    if args.max_attempts is not None and args.max_attempts <= 0:
        p.error("max-attempts must be positive")
    if not math.isfinite(args.alpha) or not math.isfinite(args.temperature) or args.temperature < 0:
        p.error("alpha must be finite and temperature finite/nonnegative")
    if not 0 < args.top_p <= 1:
        p.error("top-p must be in (0, 1]")
    return args


def write_json(path, payload):
    """Atomic JSON replacement also preserves readable partial-run summaries."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_exclusions(path):
    if path is None:
        return set()
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("examples") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("exclude-texts must be a list or an object with an examples list")
    texts = [row.get("text") if isinstance(row, dict) else row for row in rows]
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("exclude-texts contains an empty/invalid text")
    return {text_key(text) for text in texts}


def augment(
    model, tokenizer, task, examples, vectors, indices, args, out_dir, excluded, *, trial_plan=None
):
    """Generate additions; optional fixed trials support prompt/RNG-matched alpha tests.

    Without a plan, retry adaptively to fill label quotas (the original CLI).
    With a plan, run every scheduled slot once, including failed slots; never
    change future labels, reference rotation, or RNG seeds based on acceptance.
    """
    labels = [label for label in task.label_names if any(ex["label"] == label for ex in examples)]
    requested = args.target_shots - len(examples)
    # Balance NEW examples over represented labels, not the combined pool.
    targets = Counter(labels[i % len(labels)] for i in range(requested))
    accepted_counts = Counter()
    attempts_per_label = Counter()
    generated = []
    rejected = Counter()
    seen = {text_key(ex["text"]) for ex in examples} | excluded
    max_attempts = args.max_attempts if args.max_attempts is not None else max(1, requested * 5)
    attempts = 0
    error = None
    try:
        with (out_dir / "attempts.jsonl").open("w", encoding="utf-8") as trace:
            while (
                attempts < len(trial_plan)
                if trial_plan is not None
                else len(generated) < requested and attempts < max_attempts
            ):
                trial = trial_plan[attempts] if trial_plan is not None else None
                if trial is not None:
                    label = trial["label"]
                    reference_attempt = trial["reference_attempt"]
                    set_seed(trial["sampling_seed"])
                else:
                    pending = [label for label in labels if accepted_counts[label] < targets[label]]
                    label = pending[attempts % len(pending)]
                    reference_attempt = attempts_per_label[label]
                prompt = build_generation_prompt(
                    task,
                    label,
                    examples,
                    tokenizer,
                    context_per_label=args.context_per_label,
                    attempt=reference_attempt,
                    chat=not args.plain_prompts,
                )
                vector = vectors["global" if args.vector_scope == "global" else label]
                with steering(model, vector, indices, args.alpha):
                    text, truncated = generate_text(
                        model,
                        tokenizer,
                        prompt,
                        max_input_tokens=args.max_input_tokens,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )
                attempts += 1
                attempts_per_label[label] += 1
                key = text_key(text)
                reason = (
                    "empty"
                    if not key
                    else (
                        "max_tokens"
                        if truncated
                        else "duplicate_or_excluded" if key in seen else None
                    )
                )
                record = {
                    "attempt": attempts,
                    "requested_label": label,
                    "prompt": prompt,
                    "raw_text": text,
                    "accepted": reason is None,
                    "rejection_reason": reason,
                }
                if trial is not None:
                    record.update(trial)
                trace.write(json.dumps(record, ensure_ascii=False) + "\n")
                trace.flush()
                if reason:
                    rejected[reason] += 1
                else:
                    seen.add(key)
                    accepted_counts[label] += 1
                    generated.append(
                        {
                            "text": text,
                            "label": label,
                            "origin": "icv_generated",
                            "label_status": "requested_unverified",
                            "attempt": attempts,
                        }
                    )
                    log.info(
                        "accepted generated demo %d/%d (label=%s)", len(generated), requested, label
                    )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        originals = [
            {**ex, "origin": "selected_seed", "label_status": "provided"} for ex in examples
        ]
        combined = originals + generated
        metadata = {
            "method": "icv_guided_demo_augmentation_v1",
            "reference": REFERENCE,
            "dataset": task.name,
            "config": vars(args),
            "selected_layers": indices,
            "seed_file_sha256": hashlib.sha256(
                (out_dir / "selected_seeds.json").read_bytes()
            ).hexdigest(),
            "num_seed_examples": len(originals),
            "num_generated": len(generated),
            "num_combined": len(combined),
            "target_shots": args.target_shots,
            "complete": len(combined) == args.target_shots and error is None,
            "error": error,
            "attempts": attempts,
            "generation_protocol": (
                "fixed_paired_trials" if trial_plan is not None else "adaptive_fill"
            ),
            "planned_attempts": len(trial_plan) if trial_plan is not None else None,
            "budget_complete": (
                attempts == len(trial_plan) and error is None if trial_plan is not None else None
            ),
            "rejections": dict(rejected),
            "generated_label_targets": dict(targets),
            "generated_label_counts": dict(accepted_counts),
            "label_validation": "none; generated labels are requested, not verified",
        }
        write_json(out_dir / "generated.json", {**metadata, "examples": generated})
        write_json(out_dir / "combined.json", {**metadata, "examples": combined})
        (out_dir / "combined_prompt.txt").write_text(
            task.instruction
            + "\n\n"
            + "\n\n".join(task.format_demo(ex["text"], ex["label"]) for ex in combined),
            encoding="utf-8",
        )
    return metadata


def load_causal_model(args):
    """Shared single-device loader for the original CLI and paired generation."""
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_name = (
        str(Path(args.model).expanduser().resolve())
        if Path(args.model).expanduser().is_dir()
        else args.model
    )
    local = Path(model_name).is_dir()
    if not local and (
        Path(model_name).is_absolute() or args.model.startswith(("./", "../", "~", ".\\", "..\\"))
    ):
        raise FileNotFoundError(f"Causal model directory does not exist: {model_name}")
    log.info("loading %s (dtype=%s, device=%s)", model_name, args.torch_dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local)
    if not args.plain_prompts and not getattr(tokenizer, "chat_template", None):
        raise ValueError("Tokenizer has no chat template; explicitly use --plain-prompts")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=getattr(torch, args.torch_dtype), local_files_only=local
    ).to(device)
    model.eval()
    _, layers = decoder_parts(model)
    indices = layer_indices(args.layers, len(layers))
    context_limit = getattr(model.config, "max_position_embeddings", None)
    if context_limit and (
        args.max_extraction_tokens > context_limit
        or args.max_input_tokens + args.max_new_tokens > context_limit
    ):
        raise ValueError(
            "Configured extraction/generation token budgets exceed model context length"
        )
    return model, tokenizer, indices, model_name


def main(argv=None, *, loaded=None, embedder=None):
    args = parse_args(argv)
    setup_logger("icl")
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    task = get_task(args.dataset)
    out_dir = Path(args.output_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(
            f"Output directory is nonempty or not a directory; choose a new run directory: {out_dir}"
        )
    excluded = read_exclusions(args.exclude_texts)
    query = None
    selection_info = {"method": "provided", "source": args.seed_examples}
    if args.seed_examples:
        examples = load_examples(args.seed_examples, task.label_names)
        if args.target_shots < len(examples):
            raise ValueError("target-shots cannot be smaller than the selected seed pool")
        if any(text_key(ex["text"]) in excluded for ex in examples):
            raise ValueError(
                "Selected seeds overlap exclude-texts; remove held-out queries from the seed pool"
            )
    else:
        query = (
            Path(args.selection_query_file).read_text(encoding="utf-8").strip()
            if args.selection_query_file
            else args.selection_query.strip()
        )
        if not query:
            raise ValueError("TopK+CoNE requires a nonempty selection query")
        if args.candidate_examples:
            candidates = load_examples(args.candidate_examples, task.label_names)
        else:
            texts, labels = load_train_without_holdout(task, args.candidate_limit, args.seed)
            candidates = [{"text": text, "label": label} for text, label in zip(texts, labels)]
        examples, filter_counts = prepare_candidates(
            candidates, query, excluded, k=args.num_seed_examples
        )
        # Also exclude the selection query from synthetic outputs.
        excluded.add(text_key(query))
        selection_info = {
            "source": args.candidate_examples or "training_pool_without_holdout",
            "candidate_filter_counts": filter_counts,
            "candidate_input_count": len(candidates),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # Catch the previously problematic embedding load before allocating 8B weights.
    if query is not None and embedder is None:
        embedder = MiniLMEmbedder(args.embedding_model, device=args.embedding_device)
    model, tokenizer, indices, model_name = loaded or load_causal_model(args)
    context_limit = getattr(model.config, "max_position_embeddings", None)
    if context_limit and not args.seed_examples and args.cone_max_length > context_limit:
        raise ValueError("cone-max-length exceeds model context length")
    if query is not None:
        log.info(
            "TopK+CoNE selecting %d seeds from %d candidates (retrieve_k=%d)",
            args.num_seed_examples,
            len(examples),
            args.retrieve_k,
        )
        scorer = LMScorer(
            model,
            tokenizer,
            device=device,
            max_length=args.cone_max_length,
            batch_size=args.cone_batch_size,
        )
        examples, scores = select_topk_cone(
            task,
            examples,
            query,
            embedder,
            scorer,
            retrieve_k=args.retrieve_k,
            k=args.num_seed_examples,
        )
        selection_info.update(scores)
        selection_info["cone_model"] = model_name
        del embedder, scorer
    write_json(out_dir / "selected_seeds.json", {**selection_info, "examples": examples})
    log.info("extracting %s vectors from %d selected examples", args.vector_scope, len(examples))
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
        {"vectors": vectors, "layers": indices, "config": vars(args), "reference": REFERENCE},
        out_dir / "vectors.pt",
    )
    write_json(out_dir / "extraction_pairs.json", pairs)
    # Extraction/PCA must not change the generation RNG for the alpha=0 control.
    set_seed(args.seed)
    result = augment(model, tokenizer, task, examples, vectors, indices, args, out_dir, excluded)
    if not result["complete"]:
        log.error(
            "Only %d/%d demos obtained; partial outputs saved, not a complete run",
            result["num_combined"],
            args.target_shots,
        )
        return 2
    log.info(
        "wrote %s (%d original + %d synthetic demos)",
        out_dir / "combined.json",
        len(examples),
        result["num_generated"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
