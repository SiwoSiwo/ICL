"""Offline tests: real tiny Llama forwards, hooks, extraction, and run artifacts."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    BertConfig,
    BertModel,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from experiments import run_icv_augmentation as runner
from experiments import run_icv_paired_generation as paired
from src.augmentation import icv
from src.augmentation.seed_selection import prepare_candidates, select_topk_cone
from src.datasets import get_task


@pytest.fixture
def tiny_llama():
    torch.manual_seed(7)
    vocab = {
        word: i
        for i, word in enumerate(
            [
                "[PAD]",
                "[UNK]",
                "[EOS]",
                "Text",
                ":",
                "hello",
                "good",
                "bad",
                "film",
                "Task",
                "Write",
                "one",
                "input",
                "text",
            ]
        )
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=512,
            pad_token_id=0,
            eos_token_id=2,
            bos_token_id=None,
        )
    ).eval()
    return model, tokenizer


@pytest.fixture
def seed_file(tmp_path):
    path = tmp_path / "seeds.json"
    path.write_text(
        json.dumps(
            {
                "examples": [
                    {"text": "good film", "label": "positive", "selection_score": 0.8},
                    {"text": "bad film", "label": "negative"},
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_seed_schema_metadata_and_invalid_pairs(seed_file, tmp_path):
    examples = icv.load_examples(seed_file, get_task("sst5").label_names)
    assert examples[0]["selection_score"] == 0.8
    invalid = tmp_path / "bad.json"
    for rows in (
        [],
        [{"text": "hello", "label": "invalid"}],
        [{"text": "hello", "label": "positive", "source": "x"}],
        [{"text": "hello", "label": "positive"}, {"text": " HELLO ", "label": "negative"}],
    ):
        invalid.write_text(json.dumps(rows), encoding="utf-8")
        with pytest.raises(ValueError):
            icv.load_examples(invalid, get_task("sst5").label_names)


def test_default_and_custom_pairs(tiny_llama):
    _, tok = tiny_llama
    ex = {"text": "good film", "label": "positive"}
    source, target = icv.make_pair(get_task("sst5"), ex, tok, chat=False)
    assert source.endswith(ex["text"]) and target.endswith(ex["text"])
    assert '"positive"' in target and '"positive"' not in source
    assert icv.make_pair(get_task("sst5"), {**ex, "source": "a", "target": "b"}, tok) == ("a", "b")
    with pytest.raises(ValueError, match="chat template"):
        icv.make_pair(get_task("sst5"), ex, tok)


def test_aggregation_and_degenerate_pca():
    deltas = torch.tensor([[[1.0, 0.0]], [[2.0, 0.0]], [[3.0, 0.0]]])
    torch.testing.assert_close(icv.aggregate_deltas(deltas, "mean"), torch.tensor([[2.0, 0.0]]))
    torch.testing.assert_close(icv.aggregate_deltas(deltas, "icv"), torch.tensor([[3.0, 0.0]]))
    torch.testing.assert_close(icv.aggregate_deltas(deltas, "pca"), torch.tensor([[1.0, 0.0]]))
    for method in ("icv", "mean", "pca"):
        torch.testing.assert_close(icv.aggregate_deltas(deltas[:1], method), deltas[0])
        torch.testing.assert_close(
            icv.aggregate_deltas(deltas[:1].repeat(3, 1, 1), method), deltas[0]
        )
    with pytest.raises(ValueError, match="zero/nonfinite"):
        icv.aggregate_deltas(torch.zeros(2, 2, 3))


def test_steering_preserves_norm_dtype_and_exact_zero():
    x = torch.randn(2, 4, 16).bfloat16()
    v = torch.randn(16)
    assert icv.steer_activation(x, v, 0) is x
    changed = icv.steer_activation(x, v, 0.2)
    assert changed.dtype == x.dtype
    assert not torch.equal(changed, x)
    torch.testing.assert_close(
        changed.float().norm(dim=-1), x.float().norm(dim=-1), rtol=0.005, atol=0.005
    )


def test_real_extraction_no_lm_head_and_hook_cleanup(tiny_llama, monkeypatch):
    model, tok = tiny_llama

    def forbidden_head(*args, **kwargs):
        pytest.fail("Extraction must use the backbone, not allocate full-vocabulary logits")

    monkeypatch.setattr(model.lm_head, "forward", forbidden_head)
    states = icv.last_layer_states(model, tok, "hello good film", [0, 1], 64)
    assert states.shape == (2, 16)
    assert states.device.type == "cpu"
    assert torch.isfinite(states).all()
    with pytest.raises(ValueError, match="Extraction text"):
        icv.last_layer_states(model, tok, "hello good film", [0, 1], 1)
    assert all(not layer._forward_hooks for layer in model.model.layers)


def test_steering_changes_real_forward_and_restores_after_exception(tiny_llama):
    model, tok = tiny_llama
    enc = tok("hello good film", return_tensors="pt")
    # The generic fast tokenizer returns token_type_ids, not consumed by Llama.
    enc.pop("token_type_ids", None)
    baseline = model(**enc).logits.detach()
    vector = torch.randn(2, 16)
    with icv.steering(model, vector, [0, 1], 0):
        torch.testing.assert_close(model(**enc).logits, baseline, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="test failure"):
        with icv.steering(model, vector, [0, 1], 0.2):
            assert not torch.allclose(model(**enc).logits, baseline)
            raise RuntimeError("test failure")
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)
    torch.testing.assert_close(model(**enc).logits, baseline, rtol=0, atol=0)


def test_extract_global_and_per_label(tiny_llama, seed_file):
    model, tok = tiny_llama
    task = get_task("sst5")
    examples = icv.load_examples(seed_file, task.label_names)
    for scope, keys in (("global", {"global"}), ("label", {"positive", "negative"})):
        vectors, pairs = icv.extract_vectors(
            model, tok, task, examples, [0, 1], scope=scope, chat=False
        )
        assert set(vectors) == keys
        assert len(pairs) == 2
        assert all(v.shape == (2, 16) and torch.isfinite(v).all() for v in vectors.values())


def setup_main(monkeypatch, tiny_llama):
    model, tok = tiny_llama
    monkeypatch.setattr(runner.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: model)
    monkeypatch.setattr(runner.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    return model


def run_args(seed_file, output):
    return [
        "--dataset",
        "sst5",
        "--seed-examples",
        str(seed_file),
        "--target-shots",
        "4",
        "--output-dir",
        str(output),
        "--device",
        "cpu",
        "--torch-dtype",
        "float32",
        "--plain-prompts",
        "--max-extraction-tokens",
        "256",
        "--max-input-tokens",
        "256",
        "--max-new-tokens",
        "32",
    ]


def test_main_outputs_dedup_and_requested_not_gold_labels(
    tiny_llama, seed_file, tmp_path, monkeypatch
):
    model = setup_main(monkeypatch, tiny_llama)
    answers = iter(
        [
            ("good film", False),
            ("unfinished", True),
            ("new generated input one", False),
            ("new generated input two", False),
        ]
    )
    monkeypatch.setattr(runner, "generate_text", lambda *a, **kw: next(answers))
    output = tmp_path / "run"
    assert runner.main(run_args(seed_file, output)) == 0
    payload = json.loads((output / "combined.json").read_text(encoding="utf-8"))
    assert payload["complete"] and payload["num_combined"] == 4
    assert payload["rejections"] == {"duplicate_or_excluded": 1, "max_tokens": 1}
    assert len(payload["seed_file_sha256"]) == 64
    assert all(ex["label_status"] == "requested_unverified" for ex in payload["examples"][2:])
    assert payload["examples"][0]["selection_score"] == 0.8
    assert len((output / "attempts.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    artifact = torch.load(output / "vectors.pt", weights_only=True)
    assert artifact["vectors"]["global"].shape == (2, 16)
    assert (output / "combined_prompt.txt").is_file()
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)
    with pytest.raises(ValueError, match="nonempty"):
        runner.main(run_args(seed_file, output))


def test_partial_run_is_marked_incomplete(tiny_llama, seed_file, tmp_path, monkeypatch):
    setup_main(monkeypatch, tiny_llama)
    monkeypatch.setattr(runner, "generate_text", lambda *a, **kw: ("good film", False))
    output = tmp_path / "partial"
    assert runner.main(run_args(seed_file, output) + ["--max-attempts", "2"]) == 2
    payload = json.loads((output / "combined.json").read_text(encoding="utf-8"))
    assert not payload["complete"] and payload["num_combined"] == 2


def test_generation_exception_removes_hooks_and_records_partial_run(
    tiny_llama, seed_file, tmp_path, monkeypatch
):
    model = setup_main(monkeypatch, tiny_llama)

    def fail(*a, **kw):
        raise RuntimeError("generation failure")

    monkeypatch.setattr(runner, "generate_text", fail)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="generation failure"):
        runner.main(run_args(seed_file, output))
    payload = json.loads((output / "combined.json").read_text(encoding="utf-8"))
    assert not payload["complete"] and "generation failure" in payload["error"]
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)


def test_query_exclusion_before_model_loading(seed_file, tmp_path):
    exclusion = tmp_path / "queries.json"
    exclusion.write_text(json.dumps(["good film"]), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        runner.main(
            run_args(seed_file, tmp_path / "excluded") + ["--exclude-texts", str(exclusion)]
        )


def test_real_cached_decoding_with_steering(tiny_llama):
    model, tok = tiny_llama
    with icv.steering(model, torch.randn(2, 16), [0, 1], 0.1):
        text, truncated = icv.generate_text(
            model,
            tok,
            "hello good film",
            max_input_tokens=64,
            max_new_tokens=3,
            temperature=0,
            top_p=1,
        )
    assert isinstance(text, str) and isinstance(truncated, bool)
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)


def test_banking_generation_requests_text_not_classification_answer():
    task = get_task("banking77")
    instruction = icv.generation_instruction(task, "0")
    assert "activate my card" in instruction
    assert "Return only the numeric label" not in instruction
    assert "Output only the input text" in instruction


def test_topk_cone_filtering_and_conflicting_labels():
    rows = [{"text": f"candidate {i}", "label": "positive"} for i in range(8)]
    rows += [{"text": " CANDIDATE 0 ", "label": "positive"}]
    kept, counts = prepare_candidates(rows, "candidate 1", {icv.text_key("candidate 2")})
    assert len(kept) == 6
    assert counts == {"query_or_excluded": 2, "duplicate": 1}
    assert [ex["candidate_source_index"] for ex in kept] == [0, 3, 4, 5, 6, 7]
    with pytest.raises(ValueError, match="Need 5"):
        prepare_candidates(rows[:5], "candidate 1", set())
    with pytest.raises(ValueError, match="Conflicting"):
        prepare_candidates(rows + [{"text": "candidate 0", "label": "negative"}], "query", set())


class SelectionEmbedder:
    model_name = "offline-embedding"

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts):
        if isinstance(texts, str):
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array(
            [[np.cos(i * 0.1), np.sin(i * 0.1)] for i in range(len(texts))], dtype=np.float32
        )


def test_topk_cone_exact_reranking_and_query_without_gold(tiny_llama):
    _, tok = tiny_llama
    rows = [
        {"text": f"candidate {i}", "label": "positive", "candidate_source_index": i}
        for i in range(8)
    ]

    class Scorer:
        tokenizer = tok
        max_length = 256
        batch_size = 1

        def conditional_nll(self, contexts, targets):
            assert len(contexts) == 6  # Retrieve six, not the full pool.
            assert all(target == "Review: hello\nSentiment:" for target in targets)
            assert all("Sentiment: positive" in context for context in contexts)
            return np.array([9.0, 8.0, 1.0, 2.0, 3.0, 4.0])

    selected, metadata = select_topk_cone(
        get_task("sst5"), rows, "hello", SelectionEmbedder(), Scorer(), retrieve_k=6
    )
    assert [ex["candidate_source_index"] for ex in selected] == [2, 3, 4, 5, 1]
    assert [ex["selection_query_nll"] for ex in selected] == [1.0, 2.0, 3.0, 4.0, 8.0]
    assert metadata["k"] == 5 and len(metadata["retrieved_candidates"]) == 6
    assert sum(ex["selected"] for ex in metadata["retrieved_candidates"]) == 5
    with pytest.raises(ValueError, match="exceeds"):
        scorer = Scorer()
        scorer.max_length = 1
        select_topk_cone(get_task("sst5"), rows, "hello", SelectionEmbedder(), scorer, retrieve_k=6)


@pytest.mark.parametrize("candidate_source", ["file", "training"])
def test_topk_cone_pipeline_selects_five_using_real_tiny_lm(
    tiny_llama, tmp_path, monkeypatch, candidate_source
):
    model = setup_main(monkeypatch, tiny_llama)
    candidates = tmp_path / "candidates.json"
    rows = [
        {"text": f"candidate {i}", "label": "positive" if i % 2 else "negative"} for i in range(8)
    ]
    candidates.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(runner, "MiniLMEmbedder", SelectionEmbedder)
    generated_count = iter(range(10))
    monkeypatch.setattr(
        runner, "generate_text", lambda *a, **kw: (f"new text {next(generated_count)}", False)
    )
    output = tmp_path / "topk_run"
    args = [
        "--dataset",
        "sst5",
        "--candidate-examples",
        str(candidates),
        "--selection-query",
        "candidate 0",
        "--retrieve-k",
        "6",
        "--target-shots",
        "7",
        "--output-dir",
        str(output),
        "--device",
        "cpu",
        "--torch-dtype",
        "float32",
        "--plain-prompts",
        "--max-extraction-tokens",
        "256",
        "--max-input-tokens",
        "256",
        "--max-new-tokens",
        "32",
        "--cone-max-length",
        "256",
    ]
    if candidate_source == "training":
        monkeypatch.setattr(
            runner,
            "load_train_without_holdout",
            lambda *a, **kw: ([row["text"] for row in rows], [row["label"] for row in rows]),
        )
        position = args.index("--candidate-examples")
        del args[position : position + 2]
    assert runner.main(args) == 0
    selected = json.loads((output / "selected_seeds.json").read_text(encoding="utf-8"))
    assert selected["method"] == "topk_cone" and selected["k"] == 5
    assert len(selected["examples"]) == 5
    assert all(ex["text"] != "candidate 0" for ex in selected["examples"])
    assert all(np.isfinite(ex["selection_query_nll"]) for ex in selected["examples"])
    combined = json.loads((output / "combined.json").read_text(encoding="utf-8"))
    assert combined["num_seed_examples"] == 5 and combined["num_generated"] == 2
    assert combined["complete"]
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)


@pytest.mark.parametrize("dataset", ["sst5", "banking77"])
def test_clean_process_local_checkpoints_chat_bfloat16(tiny_llama, tmp_path, dataset):
    """Load actual checkpoints and run the CLI without model/embedding mocks."""
    model, tokenizer = tiny_llama
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] + ': ' + message['content'] + '\\n' }}"
        "{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    )
    # Force a final EOS so the tiny random LM can exercise real cached decoding
    # and acceptance within two output tokens, without assuming semantic quality.
    model.generation_config.forced_eos_token_id = tokenizer.eos_token_id
    lm_path, encoder_path = tmp_path / "local-llama", tmp_path / "minilm-local"
    model.save_pretrained(lm_path)
    tokenizer.save_pretrained(lm_path)
    tokenizer.save_pretrained(encoder_path)
    BertModel(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    ).save_pretrained(encoder_path)
    task = get_task(dataset)
    pool = tmp_path / "candidates.json"
    pool.write_text(
        json.dumps(
            [
                {
                    "text": f"candidate {i} good film",
                    "label": task.label_names[i % task.num_classes],
                }
                for i in range(8)
            ]
        ),
        encoding="utf-8",
    )
    query_file = tmp_path / "query.txt"
    query_file.write_text("bad film", encoding="utf-8")
    output = tmp_path / "output"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.run_icv_augmentation",
            "--dataset",
            dataset,
            "--model",
            str(lm_path),
            "--embedding-model",
            str(encoder_path),
            "--candidate-examples",
            str(pool),
            "--selection-query-file",
            str(query_file),
            "--retrieve-k",
            "6",
            "--target-shots",
            "6",
            "--max-new-tokens",
            "2",
            "--max-input-tokens",
            "256",
            "--max-extraction-tokens",
            "256",
            "--cone-max-length",
            "256",
            "--device",
            "cpu",
            "--torch-dtype",
            "bfloat16",
            "--output-dir",
            str(output),
        ],
        cwd=Path(runner.__file__).resolve().parents[1],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    combined = json.loads((output / "combined.json").read_text(encoding="utf-8"))
    assert combined["complete"] and combined["num_seed_examples"] == 5
    assert combined["num_generated"] == 1 and combined["examples"][-1]["text"].strip()
    assert combined["config"]["torch_dtype"] == "bfloat16"
    assert (output / "vectors.pt").is_file()
    assert (output / "extraction_pairs.json").is_file()


@pytest.fixture
def five_seed_file(tmp_path):
    path = tmp_path / "five_seeds.json"
    path.write_text(
        json.dumps(
            {
                "examples": [
                    {"text": "good film one", "label": "positive"},
                    {"text": "good film two", "label": "positive"},
                    {"text": "bad film three", "label": "neutral"},
                    {"text": "good film four", "label": "positive"},
                    {"text": "good film five", "label": "very positive"},
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("reject_intervention", [False, True])
def test_paired_fixed_budget_rng_and_reports(
    tiny_llama, five_seed_file, tmp_path, monkeypatch, reject_intervention
):
    model = setup_main(monkeypatch, tiny_llama)
    output = tmp_path / "paired"
    loads, extractions, samples = [], [], []
    original_load, original_extract = runner.load_causal_model, paired.extract_vectors

    def track_load(args):
        loads.append(1)
        return original_load(args)

    def track_extract(*a, **kw):
        extractions.append(1)
        return original_extract(*a, **kw)

    def generate(*a, **kw):
        draw = torch.rand(1).item()
        active = bool(model.model.layers[0].mlp._forward_hooks)
        samples.append((a[2], draw, active))
        # One rejection in each intervention, deliberately not in the control.
        if reject_intervention and active and len(samples) % 5 == 1:
            return "unfinished repetitive text", True
        return f"new input {draw}", False

    monkeypatch.setattr(runner, "load_causal_model", track_load)
    monkeypatch.setattr(paired, "extract_vectors", track_extract)
    monkeypatch.setattr(runner, "generate_text", generate)
    args = run_args(five_seed_file, output) + [
        "--target-shots",
        "10",
        "--generation-seeds",
        "42",
        "43",
        "--alphas",
        "0",
        "0.01",
    ]
    assert paired.main(args) == (2 if reject_intervention else 0)
    assert len(loads) == len(extractions) == 1
    assert len(samples) == 20
    for offset in (0, 10):
        assert [x[:2] for x in samples[offset : offset + 5]] == [
            x[:2] for x in samples[offset + 5 : offset + 10]
        ]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["execution_complete"] and manifest["completed_runs"] == 4
    assert manifest["all_pools_complete"] == (not reject_intervention)
    assert manifest["error"] is None
    summaries = read_csv(output / "summary.csv")
    assert [row["accepted"] for row in summaries] == (
        ["5", "4", "5", "4"] if reject_intervention else ["5"] * 4
    )
    assert all(row["attempts"] == "5" and row["budget_complete"] == "True" for row in summaries)
    assert all(
        float(row["delta_truncation_rate"]) == (0.2 if reject_intervention else 0)
        for row in read_csv(output / "paired_deltas.csv")
    )
    assert all(
        float(row["delta_acceptance_rate"]) == pytest.approx(-0.2 if reject_intervention else 0)
        for row in read_csv(output / "paired_deltas.csv")
    )
    assert len(read_csv(output / "aggregate.csv")) == 2
    blind, key = read_csv(output / "review_blind.csv"), read_csv(output / "review_key.csv")
    assert len(blind) == len(key) == 20  # Includes rejected trials.
    assert all("alpha" not in row and not row["label_matches_0_1_u"] for row in blind)
    assert {row["review_id"] for row in blind} == {row["review_id"] for row in key}
    assert len({row["review_id"] for row in blind}) == 20
    for seed in (42, 43):
        traces = []
        for condition in (0, 1):
            path = output / f"seed_{seed}_condition_{condition}" / "attempts.jsonl"
            traces.append(
                [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            )
        for a, b in zip(*traces):
            assert a["prompt"] == b["prompt"]
            assert a["sampling_seed"] == b["sampling_seed"]
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)
    with pytest.raises(ValueError, match="new/empty"):
        paired.main(args)
    assert len(loads) == 1


def test_paired_query_exclusion_from_snapshot(tiny_llama, five_seed_file, tmp_path, monkeypatch):
    setup_main(monkeypatch, tiny_llama)
    payload = json.loads(five_seed_file.read_text(encoding="utf-8"))
    payload["query"] = "held out input"
    five_seed_file.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(runner, "generate_text", lambda *a, **kw: ("held out input", False))
    output = tmp_path / "paired_exclusions"
    assert (
        paired.main(
            run_args(five_seed_file, output) + ["--target-shots", "6", "--generation-seeds", "42"]
        )
        == 2
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection_query_excluded"] and manifest["excluded_text_count"] == 1
    assert all(row["duplicate_or_excluded"] == "1" for row in read_csv(output / "summary.csv"))


def test_paired_exception_preserves_manifest(tiny_llama, five_seed_file, tmp_path, monkeypatch):
    model = setup_main(monkeypatch, tiny_llama)
    output = tmp_path / "failed_paired"

    def fail(*a, **kw):
        raise RuntimeError("paired generation failure")

    monkeypatch.setattr(runner, "generate_text", fail)
    with pytest.raises(RuntimeError, match="paired generation failure"):
        paired.main(
            run_args(five_seed_file, output) + ["--target-shots", "6", "--generation-seeds", "42"]
        )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert not manifest["execution_complete"] and "paired generation failure" in manifest["error"]
    partial = json.loads(
        (output / "seed_42_condition_0" / "combined.json").read_text(encoding="utf-8")
    )
    assert not partial["budget_complete"] and not partial["complete"]
    assert all(not layer.mlp._forward_hooks for layer in model.model.layers)


def test_paired_cli_real_local_checkpoint(tiny_llama, five_seed_file, tmp_path):
    model, tokenizer = tiny_llama
    model.generation_config.forced_eos_token_id = tokenizer.eos_token_id
    checkpoint = tmp_path / "paired_local_llama"
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    output = tmp_path / "paired_real"
    process = subprocess.run(
        [sys.executable, "-m", "experiments.run_icv_paired_generation"]
        + run_args(five_seed_file, output)
        + [
            "--model",
            str(checkpoint),
            "--target-shots",
            "6",
            "--generation-seeds",
            "42",
            "43",
            "--max-new-tokens",
            "2",
        ],
        cwd=Path(runner.__file__).resolve().parents[1],
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert process.returncode in (0, 2), process.stdout + process.stderr
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["execution_complete"] and manifest["completed_runs"] == 4
    assert len(read_csv(output / "review_blind.csv")) == 4
    assert (output / "vectors.pt").is_file()
    assert all(row["attempts"] == "1" for row in read_csv(output / "summary.csv"))


@pytest.mark.parametrize(
    "flags",
    [
        ["--generation-seeds", "42", "42"],
        ["--generation-seeds", "-1"],
        ["--alphas", "0.01", "0.1"],
        ["--alphas", "0", "nan"],
        ["--alphas", "0", "0"],
        ["--max-new-tokens", "0"],
    ],
)
def test_paired_invalid_args(flags):
    with pytest.raises(SystemExit):
        paired.parse_args(
            ["--dataset", "sst5", "--seed-examples", "x", "--output-dir", "y"] + flags
        )


def test_fixed_plan_and_repetition_proxy(five_seed_file):
    task = get_task("sst5")
    examples = icv.load_examples(five_seed_file, task.label_names)
    plan = paired.trial_plan(task, examples, 42, 5)
    assert plan == paired.trial_plan(task, examples, 42, 5)
    assert plan != paired.trial_plan(task, examples, 43, 5)
    assert [row["label"] for row in plan] == [
        "neutral",
        "positive",
        "very positive",
        "neutral",
        "positive",
    ]
    assert [row["reference_attempt"] for row in plan] == [0, 0, 0, 1, 1]
    assert paired.repeated_trigram_fraction("a b c a b c a b c") == pytest.approx(4 / 7)
    assert paired.repeated_trigram_fraction("a b") == 0


def test_invalid_layers_and_arguments():
    assert icv.layer_indices("all", 3) == [0, 1, 2]
    assert icv.layer_indices("0,2", 3) == [0, 2]
    for spec in ("0,0", "3", "-1"):
        with pytest.raises(ValueError):
            icv.layer_indices(spec, 3)
    with pytest.raises(SystemExit):
        runner.parse_args(
            ["--dataset", "sst5", "--seed-examples", "x", "--output-dir", "y", "--alpha", "nan"]
        )
