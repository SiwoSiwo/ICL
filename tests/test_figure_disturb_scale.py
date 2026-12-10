"""Offline regression checks for local embeddings and scaling experiment outputs."""

import csv
import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from experiments import run_figure_disturb_scale as scale
from src.utils import minilm


@pytest.fixture
def local_encoder(tmp_path):
    """Save a tiny real BERT checkpoint and tokenizer; no Hub downloads."""
    path = tmp_path / "minilm-local"
    vocab = {word: i for i, word in enumerate(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "sample"]
        + [str(i) for i in range(120)]
    )}
    backend = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
    )
    tokenizer.save_pretrained(path)
    BertModel(BertConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=512,
    )).save_pretrained(path)
    return path


@pytest.mark.parametrize("path_form", ["absolute", "bare", "relative"])
def test_local_encoder_paths_and_real_embeddings(local_encoder, monkeypatch, path_form):
    monkeypatch.chdir(local_encoder.parent)
    model_name = {
        "absolute": str(local_encoder), "bare": local_encoder.name,
        "relative": "./" + local_encoder.name,
    }[path_form]
    embedder = scale.MiniLMEmbedder(model_name, device="cpu", batch_size=2)
    assert embedder.model_name == str(local_encoder.resolve())
    vectors = embedder.encode(["hello", "hello world", "hello"])
    assert vectors.shape == (3, 16)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(vectors[0], vectors[2])
    # Padding in a batch must not change the embedding of a sentence.
    alone = embedder._encode_batch(["hello"])[0]
    np.testing.assert_allclose(vectors[0], alone, atol=1e-6)


@pytest.mark.parametrize("model_name", ["all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"])
def test_download_failure_is_not_replaced_by_random_vectors(monkeypatch, model_name):
    def fail_load(name, **kwargs):
        assert name == "sentence-transformers/all-MiniLM-L6-v2"
        assert kwargs["local_files_only"] is False
        raise OSError("download failed")

    monkeypatch.setattr(minilm.AutoTokenizer, "from_pretrained", fail_load)
    with pytest.raises(OSError, match="download failed"):
        scale.MiniLMEmbedder(model_name, device="cpu")


def test_missing_explicit_local_path_does_not_download(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def unexpected_download(*args, **kwargs):
        pytest.fail("Missing local paths must not be downloaded as model IDs")

    monkeypatch.setattr(minilm.AutoTokenizer, "from_pretrained", unexpected_download)
    with pytest.raises(FileNotFoundError, match="directory does not exist"):
        scale.MiniLMEmbedder("./missing-local-model", device="cpu")


def test_incomplete_local_model_fails_without_fallback(tmp_path):
    path = tmp_path / "incomplete-model"
    path.mkdir()
    (path / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
    with pytest.raises((OSError, ValueError, TypeError)):
        scale.MiniLMEmbedder(path, device="cpu")


def test_smoke_writes_nested_shots_and_metrics(local_encoder, tmp_path, monkeypatch):
    texts = [f"sample {i}" for i in range(110)]
    task = scale.get_task("sst5")
    labels = [task.label_names[i % 5] for i in range(len(texts))]
    monkeypatch.setattr(scale, "load_split", lambda *a, **kw: (texts, labels))
    calls = []

    class TinyScorer:
        def __init__(self, **kwargs):
            assert kwargs["torch_dtype"] == "bfloat16"
            assert kwargs["scoring_batch_size"] == 1

        def score_choices(self, prompt, choices):
            calls.append(prompt)
            return -np.arange(len(choices), dtype=float)

    monkeypatch.setattr(scale, "HFCausalModel", TinyScorer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out_dir = tmp_path / "results"
    assert scale.main([
        "--datasets", "sst5", "--num-experiments", "2",
        "--embedding-model", str(local_encoder), "--output-dir", str(out_dir),
    ]) == 0
    assert len(calls) == 12
    with next(out_dir.glob("*.csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert len(rows[0]) == 45
    payload = json.loads(next(out_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert payload["shots"] == [0, 1, 5, 10, 50, 100]
    for row, experiment in zip(rows, payload["experiments"]):
        query_index = texts.index(experiment["query"])
        demos = experiment["demo_indices"]
        assert len(demos) == len(set(demos)) == 100
        assert query_index not in demos
        for shot in payload["shots"]:
            recorded = experiment["shots"][str(shot)]
            assert recorded["demo_indices"] == demos[:shot]
            assert len(recorded["log_probs"]) == 5
            probability = float(row[f"shot{shot}_true_label_probability"])
            assert 0 <= probability <= 1
            assert -1 <= float(row[f"shot{shot}_avg_similarity"]) <= 1
            assert float(row[f"shot{shot}_js_divergence"]) == 0
