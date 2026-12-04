import pytest

from src.datasets import get_task, load_split, load_train_without_holdout
from src.datasets.extended import parse_answer
from src.models.dummy import DummyModel
from src.prompting import ICLInference, PromptBuilder


def test_answers():
    assert parse_answer("work #### 1,234", "gsm8k") == "1234"
    assert parse_answer(r"work \boxed{\frac{1}{2}}", "math") == r"\frac{1}{2}"


@pytest.mark.parametrize("name", ["gpqa", "bbh"])
def test_disjoint(monkeypatch, name):
    from src.datasets import extended

    rows = [
        {
            "input": str(i),
            "target": "yes",
            "Question": str(i),
            "Correct Answer": "yes",
            "Incorrect Answer 1": "no",
            "Incorrect Answer 2": "maybe",
            "Incorrect Answer 3": "never",
        }
        for i in range(20)
    ]
    monkeypatch.setattr(extended, "load_dataset", lambda *a, **kw: rows)
    monkeypatch.setattr(extended, "get_dataset_config_names", lambda *a, **kw: ["test_task"])
    train, _ = load_train_without_holdout(name, seed=3)
    val, _ = load_split(name, "validation", seed=3)
    test, _ = load_split(name, "test", seed=3)
    assert (len(train), len(val), len(test)) == (12, 4, 4)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))


def test_generation():
    task = get_task("gsm8k")
    assert ICLInference(DummyModel()).predict([], "question", task)["mode"] == "generate"
    with pytest.raises(ValueError):
        ICLInference(DummyModel(), prediction_mode="score").predict([], "question", task)


@pytest.mark.parametrize("shots", [0, 1])
def test_banking77_intent_mapping_in_scoring_prompt(shots):
    task = get_task("banking77")
    model = DummyModel(label_names=task.label_names, output_prefix=task.output_prefix)
    inference = ICLInference(model, PromptBuilder(task.instruction), prediction_mode="score")
    demo = task.format_demo("How do I activate my card?", "0")
    query = task.format_query("Where is my new card?")
    result = inference.predict([demo] if shots else [], query, task)

    mapping = result["prompt"].split("Label ID -> intent:\n", 1)[1].split("\n\n", 1)[0]
    entries = dict(line.split(": ", 1) for line in mapping.splitlines())
    assert list(entries) == list(map(str, range(77)))
    assert len(set(entries.values())) == 77
    assert entries["0"] == "activate_my_card"
    assert entries["11"] == "card_arrival"
    assert entries["51"] == "Refund_not_showing_up"
    assert entries["53"] == "reverted_card_payment?"
    assert entries["76"] == "wrong_exchange_rate_for_cash_withdrawal"
    assert task.choices() == [f" {i}" for i in range(77)]
    assert len(result["raw"]) == 77
    assert result["prompt"].count("Label ID -> intent:") == 1
    assert (demo in result["prompt"]) == bool(shots)
    assert result["prompt"].endswith(query)


@pytest.mark.parametrize(
    "label,label_text,error",
    [
        (11, "card_arrival", None),
        (11, "activate_my_card", "mapping mismatch"),
        (77, "card_arrival", "Unknown Banking77 label ID"),
    ],
)
def test_banking77_loader_checks_intent_mapping(monkeypatch, label, label_text, error):
    from src.datasets import extended

    rows = [{"text": "Where is my card?", "label": label, "label_text": label_text}]
    monkeypatch.setattr(extended, "load_dataset", lambda *a, **kw: rows)
    if error:
        with pytest.raises(ValueError, match=error):
            load_split("banking77", "test", num_samples=1)
    else:
        assert load_split("banking77", "test", num_samples=1) == (["Where is my card?"], ["11"])
