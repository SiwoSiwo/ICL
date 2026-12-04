"""Offline smoke matrix: real adapters/selectors, mocked download boundaries."""

import json
from pathlib import Path

import pytest

from experiments.run_benchmark import Resources, expand_benchmark, load_yaml, run_single
from src.datasets.tasks import TASKS

ROOT = Path(__file__).resolve().parents[1]
RUNS = expand_benchmark(load_yaml(ROOT / "configs/experiments.yaml"), "smoke_all_datasets")


def test_smoke_matrix_covers_registry():
    assert {run.dataset for run in RUNS} == set(TASKS)
    assert len(RUNS) == len(TASKS) * 3
    assert {run.method for run in RUNS} == {"random", "topk", "bm25"}
    assert all(run.model == "dummy" for run in RUNS)


@pytest.fixture
def mock_extended_downloads(monkeypatch):
    from src.datasets import extended

    def load_dataset(source, config, split, **kwargs):
        kind = next(key for key, value in extended.SOURCES.items() if value == source)
        rows = []
        for i in range(100):
            text = f"{kind} {config} {split} example {i}"
            row = {
                "banking77": {"text": text, "label": i % 77},
                "math": {"problem": text, "solution": rf"Solution: \boxed{{{i}}}"},
                "gsm8k": {"question": text, "answer": f"Calculation #### {i}"},
                "gpqa": {
                    "Question": text,
                    "Correct Answer": "correct",
                    "Incorrect Answer 1": "wrong one",
                    "Incorrect Answer 2": "wrong two",
                    "Incorrect Answer 3": "wrong three",
                },
                "bbh": {"input": text, "target": "yes"},
                "flores200": {"sentence_eng_Latn": text, "sentence_zho_Hans": f"翻译{i}"},
                "xsum": {"document": text, "summary": f"Summary {i}"},
            }[kind]
            rows.append(row)
        return rows

    monkeypatch.setattr(extended, "load_dataset", load_dataset)
    monkeypatch.setattr(
        extended, "get_dataset_config_names", lambda *a, **kw: ["subset_a", "subset_b"]
    )


@pytest.mark.parametrize("cfg", RUNS, ids=lambda cfg: cfg.run_id)
def test_smoke_all_datasets(
    cfg, mock_hf_datasets, mock_extended_downloads, mock_sentence_transformer
):
    result = run_single(
        cfg, Resources(load_yaml(ROOT / "configs/models.yaml")["models"]), progress_every=0
    )
    assert result["task"]["num_train"] == 40
    assert len(result["records"]) == 12
    expected_mode = "score" if TASKS[cfg.dataset].label_names else "generate"
    for record in result["records"]:
        assert record["mode"] == expected_mode
        assert len(set(record["demo_indices"])) == cfg.k
        assert all(0 <= index < 40 for index in record["demo_indices"])
    assert 0 <= result["metrics"]["accuracy"] <= 1
    if cfg.dataset == "flores200":
        assert "chrf" in result["metrics"]
    if cfg.dataset == "xsum":
        assert all(key in result["metrics"] for key in ("rouge1", "rouge2", "rougeL"))
    json.dumps(result)
