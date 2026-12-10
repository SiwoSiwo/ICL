"""Offline validation for single-query evaluation of frozen paired demo pools."""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from transformers import BertConfig, BertModel

from experiments import evaluate_icv_paired_pools as evaluation
from experiments import run_icv_paired_generation as paired
from src.datasets import get_task
from tests.test_icv_augmentation import tiny_llama  # noqa: F401


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def study(tmp_path):
    directory = tmp_path / "paired"
    originals = [
        {"text": "good film one", "label": "positive", "selection_rank": 1},
        {"text": "good film two", "label": "positive", "selection_rank": 2},
        {"text": "film three", "label": "neutral", "selection_rank": 3},
        {"text": "good film four", "label": "positive", "selection_rank": 4},
        {"text": "good film five", "label": "very positive", "selection_rank": 5},
    ]
    save(directory / "selected_seeds.json", {"query": "hello film", "examples": originals})
    args = paired.parse_args(
        [
            "--dataset",
            "sst5",
            "--seed-examples",
            str(directory / "selected_seeds.json"),
            "--output-dir",
            str(directory),
        ]
    )
    plans = {
        str(seed): paired.trial_plan(get_task("sst5"), originals, seed, 5)
        for seed in args.generation_seeds
    }
    save(
        directory / "manifest.json",
        {
            "method": "icv_paired_fixed_trials_v1",
            "config": vars(args),
            "execution_complete": True,
            "all_pools_complete": True,
            "error": None,
            "trial_plans": plans,
        },
    )
    for seed in args.generation_seeds:
        for condition, alpha in enumerate(args.alphas):
            run = directory / f"seed_{seed}_condition_{condition}"
            run_args = paired.make_run_args(args, run, seed, alpha)
            examples = [
                {**ex, "origin": "selected_seed", "label_status": "provided"} for ex in originals
            ]
            trace = []
            for trial in plans[str(seed)]:
                text = (
                    f"generated film seed {seed} condition {condition} slot {trial['trial_slot']}"
                )
                examples.append(
                    {
                        "text": text,
                        "label": trial["label"],
                        "origin": "icv_generated",
                        "label_status": "requested_unverified",
                    }
                )
                trace.append(
                    {
                        **trial,
                        "prompt": f"request {trial['label']} {trial['reference_attempt']}",
                        "requested_label": trial["label"],
                        "raw_text": text,
                        "accepted": True,
                        "rejection_reason": None,
                    }
                )
            save(
                run / "combined.json",
                {
                    "config": vars(run_args),
                    "complete": True,
                    "budget_complete": True,
                    "generation_protocol": "fixed_paired_trials",
                    "error": None,
                    "dataset": "sst5",
                    "examples": examples,
                },
            )
            (run / "attempts.jsonl").write_text(
                "\n".join(json.dumps(row) for row in trace) + "\n", encoding="utf-8"
            )
    return directory


@pytest.fixture
def multiseed_study(study, tmp_path):
    """Five separately selected demo pools, each with one paired generation seed."""
    root = tmp_path / "multiseed"
    root.mkdir()
    (root / "query.txt").write_text("hello film", encoding="utf-8")
    old_manifest = load_json(study / "manifest.json")
    seeds = old_manifest["config"]["generation_seeds"]
    for seed in seeds:
        seed_root = root / f"seed_{seed}"
        child = seed_root / "paired"
        child.mkdir(parents=True)
        originals = [
            {**row, "text": row["text"] + f" selection seed {seed}", "train_pool_index": i}
            for i, row in enumerate(load_json(study / "selected_seeds.json")["examples"])
        ]
        selection = seed_root / "selection" / "selected_seeds.json"
        save(selection, {"query": "hello film", "examples": originals})
        save(seed_root / "candidates.json", {"sampling_seed": seed, "examples": originals})
        save(
            child / "selected_seeds.json",
            {
                "query": "hello film",
                "examples": originals,
                "source_file_sha256": evaluation.file_hash(selection),
            },
        )
        manifest = load_json(study / "manifest.json")
        manifest["config"]["generation_seeds"] = [seed]
        save(child / "manifest.json", manifest)
        for condition in (0, 1):
            source = study / f"seed_{seed}_condition_{condition}"
            destination = child / source.name
            shutil.copytree(source, destination)
            payload = load_json(destination / "combined.json")
            payload["examples"][:5] = [
                {**row, "origin": "selected_seed", "label_status": "provided"} for row in originals
            ]
            save(destination / "combined.json", payload)
    save(
        root / "study_manifest.json",
        {
            "method": "icv_labeled_train_query_multiseed_v2",
            "construction_complete": True,
            "config": {**old_manifest["config"], "seeds": seeds},
            "error": None,
            "expected_evaluation_rows": 16,
            "candidate_counts": {str(seed): 5 for seed in seeds},
            "aggregation_unit": "construction_seed_for_one_fixed_query",
        },
    )
    return root


class FakeModel:
    calls = []

    def __init__(self, **kwargs):
        self.max_length = kwargs["max_length"]
        self.chat = kwargs["use_chat_template"]
        assert kwargs["scoring_batch_size"] == 1
        self.tokenizer = SimpleNamespace(chat_template="template")
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048))
        self.scorer = SimpleNamespace(_encode=lambda text, add_special_tokens: text.split())

    def _render(self, prompt):
        return f"user: {prompt}\nassistant:" if self.chat else prompt

    def score_choices(self, prompt, choices):
        self.calls.append(prompt)
        assert choices == get_task("sst5").choices()
        # Vary results by pool text while retaining deterministic scoring.
        shift = (sum(prompt.encode()) % 11) / 10
        return [-3.0, -2.0, -1.0, -0.5 - shift, -2.2]

    def info(self):
        return {"backend": "fake_for_output_tests"}


def args_for(study, output):
    return ["--paired-dir", str(study), "--output-dir", str(output), "--skip-similarity"]


@pytest.mark.parametrize("gold", [None, "positive"])
def test_evaluation_means_sd_baselines_and_gold(study, tmp_path, monkeypatch, gold):
    FakeModel.calls = []
    monkeypatch.setattr(evaluation, "HFCausalModel", FakeModel)
    output = tmp_path / "evaluation"
    args = args_for(study, output) + (["--query-label", gold] if gold else [])
    assert evaluation.main(args) == 0
    payload = load_json(output / "evaluation.json")
    assert payload["complete"] and payload["error"] is None
    assert payload["classification_intervention"] is False
    assert len(payload["rows"]) == 16
    assert payload["expected_evaluation_rows"] == 16
    assert payload["rows"][0]["generation_seed"] is None
    assert len(payload["scored_prompts"]) == len(FakeModel.calls) == 12
    assert len(payload["source_file_sha256"]) == 22
    summaries = csv_rows(output / "summary.csv")
    assert [row["n_unique_prompts"] for row in summaries] == ["1", "1", "5", "5"]
    assert len(csv_rows(output / "per_seed.csv")) == 16
    assert [row["n_evaluations"] for row in summaries] == ["1", "5", "5", "5"]
    assert len(csv_rows(output / "paired_deltas.csv")) == 20
    paired_summary = csv_rows(output / "paired_summary.csv")
    assert len(paired_summary) == 4
    for comparison in paired_summary:
        raw = [
            row
            for row in csv_rows(output / "paired_deltas.csv")
            if row["treatment"] == comparison["treatment"]
            and row["reference"] == comparison["reference"]
        ]
        values = [float(row["delta_entropy"]) for row in raw]
        assert float(comparison["delta_entropy_mean"]) == pytest.approx(np.mean(values))
        assert float(comparison["delta_entropy_std"]) == pytest.approx(np.std(values, ddof=1))
    for summary in summaries:
        group = [row for row in payload["rows"] if row["condition"] == summary["condition"]]
        assert float(summary["entropy_mean"]) == pytest.approx(
            np.mean([row["entropy"] for row in group])
        )
        if summary["condition"] == "zero_shot":
            assert summary["entropy_std"] == ""
        else:
            assert float(summary["entropy_std"]) == pytest.approx(
                np.std([row["entropy"] for row in group], ddof=1)
            )
        for label in payload["label_names"]:
            assert float(summary[f"p_{label}_mean"]) == pytest.approx(
                np.mean([row[f"p_{label}"] for row in group])
            )
        if gold is None:
            assert (
                summary["correct_mean"]
                == summary["true_margin_mean"]
                == summary["accuracy"]
                == summary["n_correct"]
                == ""
            )
        else:
            assert summary["correct_mean"] != "" and summary["true_label_probability_mean"] != ""
            assert int(summary["n_correct"]) == sum(row["correct"] for row in group)
            assert float(summary["accuracy"]) == pytest.approx(
                sum(row["correct"] for row in group) / len(group)
            )
    assert all(row["avg_similarity"] is None for row in payload["rows"])
    for row in payload["rows"]:
        assert sum(row[f"p_{label}"] for label in payload["label_names"]) == pytest.approx(1)
        assert row["js_divergence"] >= 0
        if row["condition"] == "zero_shot":
            assert row["js_divergence"] == 0
    before = len(FakeModel.calls)
    with pytest.raises(ValueError, match="new/empty"):
        evaluation.main(args)
    assert len(FakeModel.calls) == before


def test_multiseed_has_sixteen_rows_and_seed_specific_originals(
    multiseed_study, tmp_path, monkeypatch
):
    FakeModel.calls = []
    monkeypatch.setattr(evaluation, "HFCausalModel", FakeModel)
    output = tmp_path / "new_evaluation"
    assert evaluation.main(args_for(multiseed_study, output) + ["--query-label", "neutral"]) == 0
    payload = load_json(output / "evaluation.json")
    assert payload["complete"] and len(payload["rows"]) == 16
    assert len(FakeModel.calls) == 16
    assert [row["n_evaluations"] for row in payload["summary"]] == [1, 5, 5, 5]
    assert [row["n_unique_prompts"] for row in payload["summary"]] == [1, 5, 5, 5]
    assert payload["summary"][0]["correct_std"] is None
    for summary in payload["summary"]:
        group = [row for row in payload["rows"] if row["condition"] == summary["condition"]]
        assert summary["accuracy"] == pytest.approx(np.mean([row["correct"] for row in group]))
        assert summary["n_correct"] == sum(row["correct"] for row in group)
        if len(group) > 1:
            for metric in ["correct", "true_label_probability", "true_margin", "entropy"]:
                assert summary[f"{metric}_std"] == pytest.approx(
                    np.std([row[metric] for row in group], ddof=1)
                )
    for seed in payload["generation_seeds"]:
        group = [row for row in payload["rows"] if row["construction_seed"] == seed]
        assert len(group) == 3
        demos = [payload["scored_prompts"][row["prompt_sha256"]]["examples"] for row in group]
        assert [len(pool) for pool in demos] == [5, 10, 10]
        signatures = [[(row["text"], row["label"]) for row in pool[:5]] for pool in demos]
        assert signatures[0] == signatures[1] == signatures[2]
    assert (
        len(csv_rows(output / "paired_deltas.csv")) == 20
    )  # derived differences, not extra evaluations


@pytest.mark.parametrize(
    "fault",
    [
        "incomplete",
        "query",
        "selection",
        "source_hash",
        "candidate_seed",
        "candidate_leak",
        "candidate_membership",
        "cross_seed_config",
    ],
)
def test_bad_multiseed_provenance_fails_before_loading(
    multiseed_study, tmp_path, monkeypatch, fault
):
    monkeypatch.setattr(
        evaluation, "HFCausalModel", lambda **kw: pytest.fail("must validate before loading model")
    )
    child = multiseed_study / "seed_42"
    if fault == "incomplete":
        path = multiseed_study / "study_manifest.json"
        payload = load_json(path)
        payload["construction_complete"] = False
    elif fault == "query":
        (multiseed_study / "query.txt").write_text("changed query", encoding="utf-8")
        path = None
    elif fault == "selection":
        path = child / "selection" / "selected_seeds.json"
        payload = load_json(path)
        payload["examples"][0]["text"] = "changed selected film"
    elif fault == "source_hash":
        path = child / "paired" / "selected_seeds.json"
        payload = load_json(path)
        payload["source_file_sha256"] = "not_the_source_hash"
    elif fault.startswith("candidate"):
        path = child / "candidates.json"
        payload = load_json(path)
        if fault == "candidate_seed":
            payload["sampling_seed"] = 123
        else:
            payload["examples"][0]["text"] = (
                "hello film" if fault == "candidate_leak" else "unselected training text"
            )
    else:
        path = child / "paired" / "manifest.json"
        payload = load_json(path)
        payload["config"]["plain_prompts"] = not payload["config"]["plain_prompts"]
    if path is not None:
        save(path, payload)
    with pytest.raises(ValueError):
        evaluation.main(args_for(multiseed_study, tmp_path / "invalid"))
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    "fault", ["gold", "query", "incomplete", "changed_seed", "leak", "prompt", "sampling", "config"]
)
def test_invalid_study_fails_before_model_load(study, tmp_path, monkeypatch, fault):
    def unexpected_load(**kwargs):
        pytest.fail("Invalid input must fail before model loading")

    monkeypatch.setattr(evaluation, "HFCausalModel", unexpected_load)
    args = args_for(study, tmp_path / "bad_output")
    run = study / "seed_42_condition_1"
    if fault == "gold":
        args += ["--query-label", "not_a_label"]
    elif fault == "query":
        path = study / "selected_seeds.json"
        data = load_json(path)
        del data["query"]
        save(path, data)
    elif fault == "incomplete":
        path = study / "manifest.json"
        data = load_json(path)
        data["all_pools_complete"] = False
        save(path, data)
    elif fault in {"changed_seed", "leak", "config"}:
        path = run / "combined.json"
        data = load_json(path)
        if fault == "changed_seed":
            data["examples"][0]["text"] = "different original film"
        elif fault == "leak":
            data["examples"][5]["text"] = "hello film"
        else:
            data["config"]["temperature"] = 0.3
        save(path, data)
    else:
        path = run / "attempts.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["prompt" if fault == "prompt" else "sampling_seed"] = "changed"
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluation.main(args)
    assert not (tmp_path / "bad_output").exists()


@pytest.mark.parametrize("fault", [None, "text", "dataset", "label"])
def test_query_annotation_file_matches_construction_query(study, tmp_path, monkeypatch, fault):
    FakeModel.calls = []
    monkeypatch.setattr(evaluation, "HFCausalModel", FakeModel)
    annotation = {
        "dataset": "sst5",
        "text": "hello film",
        "label": "neutral",
        "split": "train",
        "label_source": "dataset_train_label",
    }
    if fault is not None:
        annotation[fault] = "mismatched"
    path = tmp_path / "query.json"
    save(path, annotation)
    output = tmp_path / "annotated"
    args = args_for(study, output) + ["--query-example", str(path)]
    if fault is not None:
        with pytest.raises(ValueError):
            evaluation.main(args)
        assert not FakeModel.calls
    else:
        assert evaluation.main(args) == 0
        payload = load_json(output / "evaluation.json")
        assert payload["query_label"] == "neutral"
        assert payload["query_label_source"] == "query_example_file"
        assert payload["query_annotation"] == annotation
        assert "query_annotation" in payload["source_file_sha256"]
        assert all(prompt.endswith("Review: hello film\nSentiment:") for prompt in FakeModel.calls)


def test_no_silent_truncation(study, tmp_path, monkeypatch):
    FakeModel.calls = []
    monkeypatch.setattr(evaluation, "HFCausalModel", FakeModel)
    output = tmp_path / "too_long"
    with pytest.raises(ValueError, match="refusing truncation"):
        evaluation.main(args_for(study, output) + ["--max-length", "5"])
    assert not FakeModel.calls
    partial = load_json(output / "evaluation.json")
    assert not partial["complete"] and "refusing truncation" in partial["error"]


def test_distribution_metrics_and_nonfinite():
    labels = ["a", "b", "c"]
    metrics, p = evaluation.distribution_metrics([-3, -1, -2], labels, None, "b")
    assert metrics["correct"] == 1
    assert metrics["true_label_probability"] == pytest.approx(p[1])
    assert metrics["true_margin"] == pytest.approx(p[1] - p[2])
    assert metrics["js_divergence"] == 0
    for invalid in ([0, 1], [0, float("nan"), 1], [0, float("inf"), 1]):
        with pytest.raises(ValueError):
            evaluation.distribution_metrics(invalid, labels, None, None)


@pytest.mark.parametrize("chat", [False, True])
def test_real_local_cli_scoring_and_embeddings(study, tmp_path, chat, request):
    model, tokenizer = request.getfixturevalue("tiny_llama")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant: {% endif %}"
    )
    checkpoint, encoder = tmp_path / "llama", tmp_path / "encoder"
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
    output = tmp_path / "real_evaluation"
    command = [
        sys.executable,
        "-m",
        "experiments.evaluate_icv_paired_pools",
        "--paired-dir",
        str(study),
        "--output-dir",
        str(output),
        "--model",
        str(checkpoint),
        "--embedding-model",
        str(encoder),
        "--device",
        "cpu",
        "--torch-dtype",
        "bfloat16",
        "--max-length",
        "512",
        "--query-label",
        "neutral",
    ]
    if chat:
        command.append("--use-chat-template")
    process = subprocess.run(
        command,
        cwd=Path(evaluation.__file__).resolve().parents[1],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    payload = load_json(output / "evaluation.json")
    assert payload["complete"] and len(payload["rows"]) == 16
    assert len(payload["scored_prompts"]) == 12
    assert payload["classification_prompt_mode"] == ("chat" if chat else "plain")
    for row in payload["rows"]:
        assert row["avg_similarity"] is not None
        assert -1.00001 <= row["avg_similarity"] <= 1.00001
        assert row["max_sequence_tokens"] <= 512
        assert 0 <= row["true_label_probability"] <= 1
        assert -1 <= row["true_margin"] <= 1
    for scored in payload["scored_prompts"].values():
        assert (scored["rendered_prompt"].startswith("user:")) == chat
        # There is no gold appended to the query: only the demo labels are in the prompt.
        assert scored["prompt"].endswith("Review: hello film\nSentiment:")
