"""Seeded adapters for additional classification and generation benchmarks."""

import random
import re
from functools import partial

from datasets import get_dataset_config_names, load_dataset

from .banking77 import BANKING77_INSTRUCTION, BANKING77_INTENTS


def parse_answer(text, kind):
    text = text.strip()
    if kind == "gsm8k":
        values = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.split("####")[-1])
        return values[-1].replace(",", "") if values else text
    if kind == "math" and r"\boxed{" in text:
        start = text.rfind(r"\boxed{") + 7
        depth = 1
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                return text[start:end].strip()
    return text


SOURCES = {
    "banking77": "mteb/banking77",
    "math": "EleutherAI/hendrycks_math",
    "gsm8k": "openai/gsm8k",
    "gpqa": "Idavidrein/gpqa",
    "bbh": "lukaemon/bbh",
    "flores200": "facebook/flores",
    "xsum": "EdinburghNLP/xsum",
}


def load_extended(kind, split, num_samples, seed):
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be nonnegative")
    configs = {"gsm8k": ["main"], "gpqa": ["gpqa_main"], "flores200": ["eng_Latn-zho_Hans"]}.get(
        kind, [None]
    )
    if kind in ("math", "bbh"):
        configs = sorted(get_dataset_config_names(SOURCES[kind], revision="refs/convert/parquet"))
    rows = []
    for config in configs:
        upstream = "train" if kind == "gpqa" else "test" if kind == "bbh" else split
        batch = []
        for i, row in enumerate(
            load_dataset(SOURCES[kind], config, split=upstream, revision="refs/convert/parquet")
        ):
            if kind == "banking77":
                text, label = row["text"], str(row["label"])
                label_id = int(label)
                if not 0 <= label_id < len(BANKING77_INTENTS):
                    raise ValueError(f"Unknown Banking77 label ID: {label}")
                if "label_text" in row and row["label_text"] != BANKING77_INTENTS[label_id]:
                    raise ValueError(
                        f"Banking77 label mapping mismatch for ID {label}: "
                        f"expected {BANKING77_INTENTS[label_id]!r}, got {row['label_text']!r}"
                    )
            elif kind == "math":
                text, label = row["problem"], parse_answer(row["solution"], kind)
            elif kind == "gsm8k":
                text, label = row["question"], parse_answer(row["answer"], kind)
            elif kind == "gpqa":
                options = [row["Correct Answer"]] + [
                    row[f"Incorrect Answer {j}"] for j in range(1, 4)
                ]
                order = list(range(4))
                random.Random(seed + i).shuffle(order)
                text = (
                    row["Question"]
                    + "\n"
                    + "\n".join(f"{chr(65+j)}. {options[k]}" for j, k in enumerate(order))
                )
                label = chr(65 + order.index(0))
            elif kind == "bbh":
                text, label = f"Task: {config}\n{row['input']}", row["target"]
            elif kind == "flores200":
                text, label = row["sentence_eng_Latn"], row["sentence_zho_Hans"]
            else:
                text, label = row["document"], row["summary"]
            batch.append((text.strip(), label.strip()))
        random.Random(seed).shuffle(batch)
        if kind in ("gpqa", "bbh"):
            a, b = int(len(batch) * 0.6), int(len(batch) * 0.8)
            batch = {"train": batch[:a], "validation": batch[a:b], "test": batch[b:]}[split]
        rows.extend(batch)
    random.Random(seed).shuffle(rows)
    if num_samples is not None:
        rows = rows[:num_samples]
    return [r[0] for r in rows], [r[1] for r in rows]


def extended_tasks(task_class):
    tasks = {}
    for name in SOURCES:
        labels = (
            tuple(map(str, range(len(BANKING77_INTENTS))))
            if name == "banking77"
            else tuple("ABCD") if name == "gpqa" else ()
        )
        instruction = {
            "banking77": BANKING77_INSTRUCTION,
            "gpqa": "Answer with the correct option letter.",
            "flores200": "Translate English into Simplified Chinese. Return only the translation.",
            "xsum": "Summarize the article in one sentence. Return only the summary.",
        }.get(name, "Solve the problem. Return only the final answer.")
        splits = {"train": "train", "validation": None, "test": "test"}
        if name in ("gpqa", "bbh", "xsum"):
            splits["validation"] = "validation"
        if name == "flores200":
            splits = {"train": "dev", "validation": None, "test": "devtest"}
        tasks[name] = task_class(
            name, labels, instruction, "Input: ", "Answer:", splits, partial(load_extended, name)
        )
    return tasks
