"""Batch protocol, seed-level aggregation, provenance, shared models and resume."""

from collections import Counter

import numpy as np
import pytest
from transformers import BertConfig, BertModel

from experiments import run_icv_multiquery as batch
from src.augmentation.icv import text_key
from src.datasets import get_task
from tests.test_icv_augmentation import tiny_llama  # noqa: F401


def data():
    labels = get_task("sst5").label_names
    return [f"train film {i}" for i in range(80)], [labels[i % 5] for i in range(80)]


def arguments(tmp_path, *extra):
    return [
        "--output-dir",
        str(tmp_path / "batch"),
        "--embedding-model",
        "test/encoder",
        "--num-queries",
        "3",
        "--candidate-limit",
        "12",
        "--retrieve-k",
        "6",
        *extra,
    ]


def test_unique_fixed_queries_batch_exclusion_and_candidates(tmp_path):
    args = batch.parse_args(arguments(tmp_path))
    texts, labels = data()
    texts += [texts[0].upper()]
    labels += [labels[0]]
    annotations, eligible, _ = batch.prepare_batch(get_task("sst5"), texts, labels, args)
    assert batch.prepare_batch(get_task("sst5"), texts, labels, args)[0] == annotations
    excluded = {text_key(row["text"]) for row in annotations}
    assert len(excluded) == 3
    assert not any(text_key(row["text"]) in excluded for row in eligible)
    candidates = batch.query_candidates(eligible, 42, 7, 12)
    assert candidates == batch.query_candidates(eligible, 42, 7, 12)
    assert candidates != batch.query_candidates(eligible, 123, 7, 12)
    assert candidates != batch.query_candidates(eligible, 42, 8, 12)
    assert len({row["text"] for row in candidates}) == 12
    labels[-1] = "negative" if labels[0] != "negative" else "positive"
    with pytest.raises(ValueError, match="Conflicting labels"):
        batch.prepare_batch(get_task("sst5"), texts, labels, args)


@pytest.mark.parametrize(
    "option", [["--num-queries", "0"], ["--retry-failed"], ["--query-index", "1"]]
)
def test_invalid_batch_args(tmp_path, option):
    with pytest.raises(SystemExit):
        batch.parse_args(arguments(tmp_path, *option))


def test_prepare_resume_integrity_and_no_model_load(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "load_split", lambda *a: data())
    monkeypatch.setattr(batch, "load_runtime", lambda *a: pytest.fail("No models in prepare-only"))
    argv = arguments(tmp_path, "--prepare-only")
    assert batch.main(argv) == 0
    args = batch.parse_args(argv)
    root = batch.Path(args.output_dir)
    plan = batch.read_json(root / "batch_manifest.json")
    assert plan["expected_evaluation_rows"] == 48
    assert len(plan["queries"]) == 3
    assert batch.main([*argv, "--resume"]) == 0
    with pytest.raises(ValueError, match="new/empty"):
        batch.main(argv)
    with pytest.raises(ValueError, match="configuration differs"):
        batch.main([*argv, "--resume", "--query-seed", "9"])
    # Working copy tampering fails even though the frozen input tree is unchanged.
    (root / "query_0000" / "query.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from frozen"):
        batch.main([*argv, "--resume"])


def synthetic_rows(n=100, seeds=(42, 123, 456, 789, 2026)):
    rows = []
    for q in range(n):
        for condition in batch.evaluation.CONDITIONS:
            for s, seed in enumerate([None] if condition == "zero_shot" else seeds):
                correct = int(q < (50 if seed is None else 20 * s))
                row = {
                    "query_id": f"query_{q:04d}",
                    "condition": condition,
                    "construction_seed": seed,
                    "generation_seed": seed,
                    **{metric: 0.0 for metric in batch.evaluation.NUMERIC_METRICS},
                    "p_positive": 0.2,
                    "correct": correct,
                    "true_label_probability": 0.2,
                }
                rows.append(row)
    return rows


def test_100_query_1600_row_aggregation_is_over_seed_accuracies():
    rows = synthetic_rows()
    assert len(rows) == 1600
    seeds = [42, 123, 456, 789, 2026]
    per_seed, summary = batch.aggregate_rows(rows, seeds)
    assert len(per_seed) == 16 and len(summary) == 4
    assert summary[0]["n_evaluations"] == 100
    assert summary[0]["accuracy_mean"] == 0.5 and summary[0]["accuracy_std"] is None
    for item in summary[1:]:
        assert item["n_queries"] == 100 and item["n_evaluations"] == 500
        assert item["n_correct"] == 200
        assert item["accuracy_mean"] == 0.4
        assert np.isclose(item["accuracy_std"], np.std([0, 0.2, 0.4, 0.6, 0.8], ddof=1))
    diffs, seed_diffs, summary_diffs = batch.aggregate_deltas(rows, seeds, ["positive"])
    assert len(diffs) == 2000 and len(seed_diffs) == 20 and len(summary_diffs) == 4
    assert np.isclose(summary_diffs[0]["delta_correct_mean"], -0.1)
    assert np.isclose(
        summary_diffs[0]["delta_correct_std"], np.std([0, 0.2, 0.4, 0.6, 0.8], ddof=1)
    )
    with pytest.raises(ValueError, match="Duplicate"):
        batch.aggregate_rows([*rows, rows[0]], seeds)


def test_failed_queries_not_replaced_and_explicit_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "load_split", lambda *a: data())
    monkeypatch.setattr(batch, "load_runtime", lambda *a: object())
    calls = []

    def fail(module, argv, runtime):
        output = batch.Path(argv[argv.index("--output-dir") + 1])
        output.mkdir()
        (output / "partial.txt").write_text("partial", encoding="utf-8")
        calls.append(output)
        return 2

    monkeypatch.setattr(batch, "dispatch", fail)
    argv = arguments(tmp_path)
    assert batch.main(argv) == 2
    assert len(calls) == 3  # continues with other frozen queries
    root = tmp_path / "batch"
    result = batch.read_json(root / "aggregate" / "aggregate.json")
    assert not result["complete"] and result["n_failed_queries"] == 3
    assert result["n_completed_queries"] == 0 and result["warning"]
    assert batch.main([*argv, "--resume"]) == 2
    assert len(calls) == 3  # deterministic failures are not retried silently
    assert batch.main([*argv, "--resume", "--retry-failed"]) == 2
    assert len(calls) == 6
    assert len(list(root.glob("query_*/seed_42/selection.incomplete_*/partial.txt"))) == 3
    assert len(batch.read_json(root / "inputs" / "queries.json")["examples"]) == 3


def test_frozen_inputs_and_manifest_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "load_split", lambda *a: data())
    argv = arguments(tmp_path, "--prepare-only")
    batch.main(argv)
    root = tmp_path / "batch"
    path = root / "inputs" / "excluded_texts.json"
    original = path.read_bytes()
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs changed"):
        batch.main([*argv, "--resume"])
    path.write_bytes(original)
    path = root / "batch_manifest.json"
    plan = batch.read_json(path)
    plan["queries"] = []
    batch.augmentation.write_json(path, plan)
    with pytest.raises(ValueError, match="manifest changed"):
        batch.main([*argv, "--resume"])


@pytest.mark.parametrize("interrupt", [False, True])
def test_real_shared_model_pipeline_and_checkpoint_resume(
    tmp_path, monkeypatch, request, interrupt
):
    model, tokenizer = request.getfixturevalue("tiny_llama")
    model.generation_config.begin_suppress_tokens = [
        tokenizer.pad_token_id,
        tokenizer.unk_token_id,
        tokenizer.eos_token_id,
    ]
    model.generation_config.forced_eos_token_id = tokenizer.eos_token_id
    checkpoint, encoder = tmp_path / "lm", tmp_path / "encoder"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    tokenizer.save_pretrained(encoder)
    BertModel(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    ).save_pretrained(encoder)
    monkeypatch.setattr(batch, "load_split", lambda *a: data())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    loads = []
    real_loader = batch.load_runtime

    def load(args):
        runtime = real_loader(args)
        loads.append(runtime)
        return runtime

    monkeypatch.setattr(batch, "load_runtime", load)
    argv = arguments(
        tmp_path,
        "--num-queries",
        "2",
        "--model",
        str(checkpoint),
        "--embedding-model",
        str(encoder),
        "--device",
        "cpu",
        "--torch-dtype",
        "bfloat16",
        "--plain-prompts",
        "--seeds",
        "42",
        "123",
        "--target-shots",
        "6",
        "--max-extraction-tokens",
        "256",
        "--max-input-tokens",
        "256",
        "--max-new-tokens",
        "2",
        "--cone-max-length",
        "256",
        "--max-length",
        "512",
    )
    root = tmp_path / "batch"
    dispatch = batch.dispatch
    interrupted = []

    def execute(module, command, runtime):
        if interrupt and not interrupted and module == "experiments.run_icv_paired_generation":
            interrupted.append(True)
            output = batch.Path(command[command.index("--output-dir") + 1])
            output.mkdir()
            (output / "partial.txt").write_text("interrupted", encoding="utf-8")
            raise RuntimeError("simulated device interruption")
        return dispatch(module, command, runtime)

    monkeypatch.setattr(batch, "dispatch", execute)
    if interrupt:
        with pytest.raises(RuntimeError, match="simulated device"):
            batch.main(argv)
        selection = root / "query_0000" / "seed_42" / "selection"
        original_hashes = batch.tree_hashes(selection)
        assert batch.main([*argv, "--resume"]) == 0
        assert original_hashes == batch.tree_hashes(selection)
        assert (
            len(list((root / "query_0000" / "seed_42").glob("paired.incomplete_*/partial.txt")))
            == 1
        )
    else:
        assert batch.main(argv) == 0
    n_loads = 2 if interrupt else 1
    assert len(loads) == n_loads
    result = batch.read_json(root / "aggregate" / "aggregate.json")
    assert result["complete"] and result["n_evaluations"] == 14
    assert result["n_completed_queries"] == 2
    frozen = batch.read_json(root / "inputs" / "queries.json")["examples"]
    forbidden = {text_key(row["text"]) for row in frozen}
    for annotation in frozen:
        qr = root / annotation["query_id"]
        evaluated = batch.read_json(qr / "evaluation" / "evaluation.json")
        assert Counter(row["condition"] for row in evaluated["rows"]) == {
            "zero_shot": 1,
            "topk_cone": 2,
            "alpha0": 2,
            "alpha001": 2,
        }
        assert evaluated["query_annotation"] == annotation
        for prompt in evaluated["scored_prompts"].values():
            assert not any(text_key(row["text"]) in forbidden for row in prompt["examples"])
    # Hooks are removed across every extraction/generation and before classification.
    assert all(not layer.mlp._forward_hooks for layer in loads[0][0].model.model.layers)
    assert batch.main([*argv, "--resume"]) == 0
    assert len(loads) == n_loads  # completed resume loads no models
    # Corrupted completed artifacts are rejected before any model load/work.
    path = root / "query_0000" / "evaluation" / "report.md"
    path.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Completed stage artifacts changed"):
        batch.main([*argv, "--resume"])
