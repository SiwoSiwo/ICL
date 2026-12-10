"""Training-query provenance, label isolation, orchestration, and real offline stages."""

import json
import sys
from types import SimpleNamespace

import pytest
from transformers import BertConfig, BertModel

from experiments import run_icv_labeled_query_pilot as pilot
from src.augmentation.icv import text_key
from src.datasets import get_task
from tests.test_icv_augmentation import tiny_llama  # noqa: F401


def parse(tmp_path, extra=()):
    return pilot.parse_args(
        [
            "--output-dir",
            str(tmp_path / "run"),
            "--embedding-model",
            "test/encoder",
            "--retrieve-k",
            "6",
            "--candidate-limit",
            "12",
            *extra,
        ]
    )


def data():
    return [f"train sample {i} good film" for i in range(40)], [
        get_task("sst5").label_names[i % 5] for i in range(40)
    ]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_query_sampling_and_deduplication_are_label_independent(tmp_path):
    args = parse(tmp_path, ["--query-index", "3"])
    texts, labels = data()
    texts += ["  TRAIN SAMPLE 3 GOOD FILM  ", texts[6]]
    labels += [labels[3], labels[6]]
    annotation, candidates, filters = pilot.prepare_inputs(get_task("sst5"), texts, labels, args)
    assert annotation["train_pool_index"] == 3 and annotation["label"] == labels[3]
    assert annotation["label_source"] == "dataset_train_label" and annotation["split"] == "train"
    assert annotation["excluded_matching_train_indices"] == [3, 40]
    assert filters == {"query_or_excluded": 2, "duplicate": 1}
    assert len(candidates) == len({text_key(row["text"]) for row in candidates}) == 39
    assert all(text_key(row["text"]) != text_key(annotation["text"]) for row in candidates)
    assert pilot.prepare_inputs(get_task("sst5"), texts, labels, args) == (
        annotation,
        candidates,
        filters,
    )
    changed = list(labels)
    changed[3] = changed[40] = "very negative"
    changed_annotation, changed_candidates, _ = pilot.prepare_inputs(
        get_task("sst5"), texts, changed, args
    )
    assert changed_annotation["text"] == annotation["text"]
    assert changed_candidates == candidates
    assert changed_annotation["label"] != annotation["label"]


def test_random_query_is_not_selected_by_label(tmp_path):
    args = parse(tmp_path)
    texts, labels = data()
    a, candidates_a, _ = pilot.prepare_inputs(get_task("sst5"), texts, labels, args)
    b, candidates_b, _ = pilot.prepare_inputs(
        get_task("sst5"), texts, ["neutral"] * len(texts), args
    )
    assert a["train_pool_index"] == b["train_pool_index"]
    assert [row["train_pool_index"] for row in candidates_a] == [
        row["train_pool_index"] for row in candidates_b
    ]


@pytest.mark.parametrize("fault", ["query_conflict", "candidate_conflict", "index", "too_small"])
def test_bad_training_inputs_fail_closed(tmp_path, fault):
    args = parse(tmp_path, ["--query-index", "3"])
    texts, labels = data()
    if fault == "query_conflict":
        texts.append(texts[3])
        labels.append("very negative")
    elif fault == "candidate_conflict":
        texts.append(texts[2])
        labels.append("positive")
    elif fault == "index":
        args.query_index = len(texts)
    else:
        texts, labels = texts[:5], labels[:5]
    with pytest.raises(ValueError):
        pilot.prepare_inputs(get_task("sst5"), texts, labels, args)


def test_candidate_sampling_varies_by_seed_without_changing_query(tmp_path):
    args = parse(tmp_path)
    texts, labels = data()
    annotation, eligible, _ = pilot.prepare_inputs(get_task("sst5"), texts, labels, args)
    pools = [pilot.sample_candidates(eligible, seed, args.candidate_limit) for seed in args.seeds]
    assert len({tuple(row["train_pool_index"] for row in pool) for pool in pools}) == 5
    assert all(len(pool) == 12 for pool in pools)
    assert pools[0] == pilot.sample_candidates(eligible, 42, 12)
    assert pilot.sample_candidates(eligible, 42, 0) == eligible
    args.seeds = [3, 19]
    assert pilot.prepare_inputs(get_task("sst5"), texts, labels, args)[0] == annotation


def test_commands_keep_gold_out_of_selection_and_generation(tmp_path):
    args = parse(tmp_path)
    stages = pilot.stage_commands(args, tmp_path / "run")
    assert len(stages) == 11
    assert args.seeds == [42, 123, 456, 789, 2026]
    for index, seed in enumerate(args.seeds):
        selection, generation = stages[2 * index][1], stages[2 * index + 1][1]
        assert selection[selection.index("--seed") + 1] == str(seed)
        assert selection[selection.index("--selection-query-file") + 1] == str(
            tmp_path / "run" / "query.txt"
        )
        assert generation[
            generation.index("--generation-seeds") + 1 : generation.index("--alphas")
        ] == [str(seed)]
        assert (
            str(tmp_path / "run" / f"seed_{seed}" / "selection" / "selected_seeds.json")
            in generation
        )
    for name, command in stages:
        assert command[:2] == [sys.executable, "-m"]
        assert "--query-label" not in command
        if name != "evaluation":
            assert str(tmp_path / "run" / "query.json") not in command
            assert "--query-example" not in command
        else:
            assert command[command.index("--query-example") + 1] == str(
                tmp_path / "run" / "query.json"
            )
    assert "--selection-query-file" in stages[0][1]
    assert "--alphas" in stages[1][1]


def test_prepare_only_and_nonempty_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "load_split", lambda *a: data())
    monkeypatch.setattr(
        pilot.subprocess, "run", lambda *a, **kw: pytest.fail("prepare-only must not start models")
    )
    args = [
        "--output-dir",
        str(tmp_path / "prepared"),
        "--embedding-model",
        "test/encoder",
        "--prepare-only",
    ]
    assert pilot.main(args) == 0
    root = tmp_path / "prepared"
    assert read(root / "pipeline.json")["prepared"]
    assert not read(root / "pipeline.json")["complete"]
    annotation = read(root / "query.json")
    assert (root / "query.txt").read_text(encoding="utf-8") == annotation["text"]
    for seed in [42, 123, 456, 789, 2026]:
        candidates = read(root / f"seed_{seed}" / "candidates.json")
        assert candidates["sampling_seed"] == seed
        assert all(row["text"] != annotation["text"] for row in candidates["examples"])
    study = read(root / "study_manifest.json")
    assert not study["construction_complete"]
    assert study["expected_evaluation_rows"] == 16
    with pytest.raises(ValueError, match="new/empty"):
        pilot.main(args)


@pytest.mark.parametrize("failure_stage", [None, 0, 1, 2, 9, 10])
def test_stage_status_and_stop_on_failure(tmp_path, monkeypatch, failure_stage):
    monkeypatch.setattr(pilot, "load_split", lambda *a: data())
    calls = []

    def execute(command, **kwargs):
        assert kwargs["cwd"] == pilot.PROJECT_ROOT
        index = len(calls)
        calls.append(command)
        return SimpleNamespace(returncode=2 if index == failure_stage else 0)

    monkeypatch.setattr(pilot.subprocess, "run", execute)
    root = tmp_path / "stages"
    assert pilot.main(["--output-dir", str(root), "--embedding-model", "test/encoder"]) == (
        0 if failure_stage is None else 2
    )
    status = read(root / "pipeline.json")
    assert status["complete"] == (failure_stage is None)
    assert len(calls) == (11 if failure_stage is None else failure_stage + 1)
    assert read(root / "study_manifest.json")["construction_complete"] == (
        failure_stage in (None, 10)
    )
    if failure_stage is not None:
        assert "exited with code 2" in status["error"]


def test_real_offline_pipeline_reaches_labeled_evaluation(tmp_path, monkeypatch, request):
    model, tokenizer = request.getfixturevalue("tiny_llama")
    # Ensure one non-special output token and EOS: sufficient to exercise the
    # pipeline, not to make any claim about random tiny-model text quality.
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
    monkeypatch.setattr(pilot, "load_split", lambda *a: data())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    root = tmp_path / "actual_pipeline"
    assert (
        pilot.main(
            [
                "--output-dir",
                str(root),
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
                "--candidate-limit",
                "12",
                "--retrieve-k",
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
            ]
        )
        == 0
    )
    status = read(root / "pipeline.json")
    assert status["complete"] and all(stage["returncode"] == 0 for stage in status["stages"])
    result = read(root / "evaluation" / "evaluation.json")
    annotation = read(root / "query.json")
    assert result["complete"] and result["query_label"] == annotation["label"]
    assert result["query_label_source"] == "query_example_file"
    assert result["query_annotation"]["split"] == "train"
    assert len(result["rows"]) == 7
    assert result["aggregation_unit"] == "construction_seed_for_one_fixed_query"
    assert [row["n_evaluations"] for row in result["summary"]] == [1, 2, 2, 2]
    assert result["summary"][0]["correct_std"] is None
    assert result["rows"][0]["generation_seed"] is None
    assert sum(row["condition"] == "zero_shot" for row in result["rows"]) == 1
    assert all(
        row["correct"] is not None and row["true_margin"] is not None for row in result["rows"]
    )
    for seed in [42, 123]:
        snapshot = read(root / f"seed_{seed}" / "paired" / "selected_seeds.json")
        assert snapshot["query"] == annotation["text"]
        assert all(
            text_key(row["text"]) != text_key(annotation["text"]) for row in snapshot["examples"]
        )
        selected = read(root / f"seed_{seed}" / "selection" / "selected_seeds.json")["examples"]
        assert snapshot["examples"] == selected
        scored = result["scored_prompts"]
        for row in result["rows"]:
            if row["construction_seed"] != seed:
                continue
            demos = scored[row["prompt_sha256"]]["examples"]
            assert [(ex["text"], ex["label"]) for ex in demos[:5]] == [
                (ex["text"], ex["label"]) for ex in selected
            ]
    for summary in result["summary"]:
        group = [row for row in result["rows"] if row["condition"] == summary["condition"]]
        assert summary["n_correct"] == sum(row["correct"] for row in group)
        assert summary["accuracy"] == sum(row["correct"] for row in group) / len(group)
