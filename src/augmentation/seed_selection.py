"""Query-specific TopK+CoNE seed selection for ICV augmentation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np

from src.augmentation.icv import text_key
from src.selection.topk_cone import TopKCoNE


def prepare_candidates(examples, query, excluded, *, k=5):
    """Filter before retrieval: query/exclusions and duplicate texts never compete.

    Reject conflicting labels even on duplicate rows. Source indices refer to
    the caller's original candidate list, not the filtered retrieval pool.
    """
    query = query.strip()
    if not query:
        raise ValueError("TopK+CoNE requires a nonempty selection query")
    forbidden = set(excluded) | {text_key(query)}
    labels_by_text = {}
    kept, counts, seen = [], Counter(), set()
    for i, example in enumerate(examples):
        key = text_key(example["text"])
        if key in labels_by_text and labels_by_text[key] != example["label"]:
            raise ValueError(f"Conflicting labels for candidate text at source index {i}")
        labels_by_text[key] = example["label"]
        if key in forbidden:
            counts["query_or_excluded"] += 1
        elif key in seen:
            counts["duplicate"] += 1
        else:
            seen.add(key)
            kept.append({**example, "candidate_source_index": i})
    if len(kept) < k:
        raise ValueError(
            f"Need {k} distinct eligible candidates after exclusions, found {len(kept)}"
        )
    return kept, dict(counts)


def select_topk_cone(task, examples, query, embedder, scorer, *, retrieve_k=30, k=5):
    """Reuse the project's selector: raw-text cosine, then conditional query NLL.

    Retrieval embeds only raw inputs. CoNE conditions on a formatted labeled
    demo and scores the formatted, UNLABELED query. All candidates score the
    same continuation; no query gold label or generation hook is involved.
    """
    if not 1 <= k <= retrieve_k or len(examples) < k:
        raise ValueError("Require 1 <= k <= retrieve_k and at least k candidates")
    texts = [ex["text"] for ex in examples]
    embeddings = np.asarray(embedder.encode(texts), dtype=np.float32)
    query_embedding = np.asarray(embedder.encode(query), dtype=np.float32)
    if not np.isfinite(embeddings).all() or not np.isfinite(query_embedding).all():
        raise ValueError("Nonfinite retrieval embeddings")
    formatted = [task.format_demo(ex["text"], ex["label"]) for ex in examples]
    selector = TopKCoNE(
        k=k, retrieve_k=retrieve_k, scorer=scorer, embedder=embedder, separator="\n\n"
    )
    selector.fit(formatted, candidate_embeddings=embeddings)
    retrieved = selector.get_topk(query_embedding)
    target = task.format_query(query)
    # LMScorer normally left-truncates. For selection, fail instead of silently
    # discarding different amounts of different candidate demonstrations.
    target_ids = scorer.tokenizer(target, add_special_tokens=False)["input_ids"]
    for index in retrieved:
        context_ids = scorer.tokenizer(
            formatted[int(index)] + selector.separator, add_special_tokens=True
        )["input_ids"]
        if len(context_ids) + len(target_ids) > scorer.max_length:
            raise ValueError(
                f"CoNE pair for candidate {int(index)} exceeds {scorer.max_length} tokens; "
                "increase --cone-max-length within available GPU memory"
            )
    chosen = selector.apply_cone(target, retrieved)
    if not all(np.isfinite(score) for score in selector.last_scores.values()):
        raise ValueError("Nonfinite CoNE scores")
    similarities = embeddings @ query_embedding
    selected = [
        {
            **examples[index],
            "selection_rank": rank + 1,
            "selection_similarity": float(similarities[index]),
            "selection_query_nll": selector.last_scores[index],
        }
        for rank, index in enumerate(chosen)
    ]
    digest = hashlib.sha256(
        json.dumps(examples, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    metadata = {
        "method": "topk_cone",
        "query": query,
        "k": k,
        "retrieve_k_requested": retrieve_k,
        "retrieve_k_actual": len(retrieved),
        "candidate_count": len(examples),
        "eligible_pool_sha256": digest,
        "embedding_model": embedder.model_name,
        "score": "sum token NLL of formatted unlabeled query conditioned on one labeled demo; lower is better",
        "retrieval": "raw input cosine similarity; no label information in retrieval embeddings",
        "cone_max_length": scorer.max_length,
        "cone_batch_size": scorer.batch_size,
        "retrieved_candidates": [
            {
                "candidate_source_index": examples[int(i)]["candidate_source_index"],
                "similarity": float(similarities[int(i)]),
                "query_nll": selector.last_scores[int(i)],
                "selected": int(i) in chosen,
            }
            for i in retrieved
        ],
    }
    return selected, metadata
