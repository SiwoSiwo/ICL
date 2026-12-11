"""Real 10-shot controls: paired pools, real tiny-model scores and recovery."""

import numpy as np
import pytest
from transformers import BertConfig, BertModel

from experiments import evaluate_icv_real_baselines as controls
from experiments import run_icv_multiquery as batch
from src.augmentation.icv import text_key
from src.datasets import get_task
from tests.test_icv_augmentation import tiny_llama  # noqa: F401
from tests.test_icv_multiquery import data, synthetic_rows


@pytest.fixture
def source_batch(tmp_path, monkeypatch, request):
    model, tokenizer = request.getfixturevalue("tiny_llama")
    lm, encoder = tmp_path / "lm", tmp_path / "encoder"
    model.save_pretrained(lm)
    tokenizer.save_pretrained(lm)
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
    # Controlled text completions only build the old study artifacts. Selection,
    # extraction, source validation and ALL supplementary scores use real models.
    completions = iter(range(100))
    monkeypatch.setattr(
        batch.augmentation,
        "generate_text",
        lambda *a, **kw: (f"unique generated film {next(completions)}", False),
    )
    root = tmp_path / "source"
    argv = [
        "--output-dir",
        str(root),
        "--num-queries",
        "2",
        "--seeds",
        "42",
        "123",
        "--candidate-limit",
        "20",
        "--retrieve-k",
        "12",
        "--target-shots",
        "10",
        "--model",
        str(lm),
        "--embedding-model",
        str(encoder),
        "--device",
        "cpu",
        "--torch-dtype",
        "bfloat16",
        "--plain-prompts",
        "--max-length",
        "512",
        "--cone-max-length",
        "256",
        "--max-input-tokens",
        "256",
        "--max-extraction-tokens",
        "256",
        "--max-new-tokens",
        "2",
    ]
    assert batch.main(argv) == 0
    # Simulate a source with one incomplete query and one missing selection.
    state = batch.read_json(root / "checkpoints.json")
    state["complete"] = False
    state["stages"]["query_0001/evaluation"]["status"] = "failed"
    state["stages"]["query_0001/selection_seed_123"]["status"] = "failed"
    batch.augmentation.write_json(root / "checkpoints.json", state)
    return root


@pytest.mark.parametrize("interrupt", [False, True])
def test_real_controls_reuse_frozen_pools_partial_source_and_resume(
    tmp_path, monkeypatch, source_batch, interrupt
):
    source = source_batch
    before = batch.tree_hashes(source)
    out = tmp_path / "controls"
    argv = ["--source-dir", str(source), "--output-dir", str(out)]
    loader = controls.load_runtime
    loads = []

    def load(*a):
        runtime = loader(*a)
        loads.append(runtime)
        return runtime

    monkeypatch.setattr(controls, "load_runtime", load)
    assert controls.main([*argv, "--prepare-only"]) == 0
    assert not loads
    execute = controls.score_query
    interrupted = []

    def score(src, annotation, *a):
        if interrupt and annotation["query_id"] == "query_0001" and not interrupted:
            interrupted.append(True)
            raise RuntimeError("simulated interruption")
        return execute(src, annotation, *a)

    monkeypatch.setattr(controls, "score_query", score)
    if interrupt:
        with pytest.raises(RuntimeError, match="simulated"):
            controls.main([*argv, "--resume"])
        hashes = batch.tree_hashes(out / "query_0000")
        assert controls.main([*argv, "--resume"]) == 0
        assert batch.tree_hashes(out / "query_0000") == hashes
        assert list(out.glob("query_0001.incomplete_*"))
    else:
        assert controls.main([*argv, "--resume"]) == 0
    assert len(loads) == (2 if interrupt else 1)
    result = batch.read_json(out / "aggregate.json")
    assert result["baseline_complete"] and not result["six_method_complete"]
    assert result["n_baseline_queries"] == 2 and result["n_matched_queries"] == 1
    assert result["unmatched_query_ids"] == ["query_0001"]
    assert result["real_only"]["n_evaluations"] == 10
    assert result["matched_six"]["n_evaluations"] == 11
    assert len(result["matched_six"]["summary"]) == 6
    assert len(result["matched_six"]["paired_summary"]) == len(controls.SIX_PAIRS)
    assert "PROVISIONAL" in result["warning"]
    excluded = {
        text_key(a["text"]) for a in batch.read_json(source / "inputs/queries.json")["examples"]
    }
    for qid in ("query_0000", "query_0001"):
        payload = batch.read_json(out / qid / "evaluation.json")
        assert payload["reused_zero_shot"] == (qid == "query_0000")
        assert len(payload["rows"]) == 5
        assert not payload["classification_intervention"]
        for seed in (42, 123):
            plan = payload["demo_plans"][str(seed)]
            assert (plan["ranking_source"] == "recomputed_from_same_frozen_candidates") == (
                qid == "query_0001" and seed == 123
            )
            candidates = batch.read_json(source / "inputs" / qid / f"candidates_{seed}.json")[
                "examples"
            ]
            signatures = {(c["text"], c["label"], c["train_pool_index"]) for c in candidates}
            for pool in plan["pools"].values():
                assert len(pool) == len({text_key(e["text"]) for e in pool}) == 10
                assert not any(text_key(e["text"]) in excluded for e in pool)
                assert all(
                    (e["text"], e["label"], e["train_pool_index"]) in signatures for e in pool
                )
            index = payload["query_annotation"]["train_pool_index"]
            expected = np.random.default_rng([seed, 2, index]).choice(20, 10, replace=False)
            assert [e["text"] for e in plan["pools"]["random10"]] == [
                candidates[int(i)]["text"] for i in expected
            ]
            if not (qid == "query_0001" and seed == 123):
                selected = batch.read_json(
                    source / qid / f"seed_{seed}/selection/selected_seeds.json"
                )["examples"]
                assert plan["pools"]["topk_cone10"][:5] == selected
        for row in payload["rows"]:
            if row["condition"] != "zero_shot":
                assert row["shots"] == 10
            scores = payload["scored_prompts"][row["prompt_sha256"]]
            recomputed, _ = controls.evaluation.distribution_metrics(
                scores["log_probs"],
                get_task("sst5").label_names,
                None,
                payload["query_annotation"]["label"],
            )
            assert recomputed["correct"] == row["correct"]
            assert recomputed["true_label_probability"] == row["true_label_probability"]
    assert batch.tree_hashes(source) == before
    assert controls.main([*argv, "--resume"]) == 0
    assert len(loads) == (2 if interrupt else 1)  # complete resume loads no models
    with pytest.raises(ValueError, match="source/config changed"):
        controls.main([*argv, "--resume", "--device", "cpu"])
    path = out / "query_0000/evaluation.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="artifacts changed"):
        controls.main([*argv, "--resume"])
    # Source validation happens before loading models or mutating the supplement.
    selection = source / "query_0000/seed_42/selection/selected_seeds.json"
    selection.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Source selection changed"):
        controls.main([*argv, "--resume"])


def test_six_method_100_query_statistics_keep_query_and_seed_pairing():
    seeds = [42, 123, 456, 789, 2026]
    rows = synthetic_rows()
    for row in list(rows):
        if row["condition"] == "topk_cone":
            rows += [{**row, "condition": condition} for condition in controls.REAL[1:]]
    assert len(rows) == 2600
    _, summary = batch.aggregate_rows(rows, seeds, conditions=controls.SIX)
    assert len(summary) == 6
    for row in summary[1:]:
        assert row["n_queries"] == 100 and row["n_evaluations"] == 500
        assert row["accuracy_mean"] == 0.4
        assert row["accuracy_std"] == pytest.approx(np.std([0, 0.2, 0.4, 0.6, 0.8], ddof=1))
    _, per_seed, summary = batch.aggregate_deltas(
        rows, seeds, ["positive"], comparisons=controls.SIX_PAIRS
    )
    assert len(per_seed) == 5 * len(controls.SIX_PAIRS)
    assert len(summary) == len(controls.SIX_PAIRS)
    assert all(r["delta_correct_mean"] == 0 for r in summary if r["reference"] != "zero_shot")


@pytest.mark.parametrize("extra", [["--retry-failed"], ["--output-dir", "inside"]])
def test_argument_errors(tmp_path, extra):
    if extra[-1] == "inside":
        extra[-1] = str(tmp_path / "source/inside")
    with pytest.raises(SystemExit):
        controls.parse_args(
            [
                "--source-dir",
                str(tmp_path / "source"),
                "--output-dir",
                str(tmp_path / "out"),
                *extra,
            ]
        )
