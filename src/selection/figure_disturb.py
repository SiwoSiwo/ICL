"""Paired zero/one-shot diagnostics; label-normalized probabilities, nats."""
import numpy as np
from .baselines import RandomSelector


class FigureDisturb(RandomSelector):
    name = "figure_disturb"

    def __init__(self, k=1, seed=0):
        if k != 1:
            raise ValueError("figure_disturb requires k=1; zero-shot is paired automatically")
        super().__init__(k=k, seed=seed)

    def select(self, query):
        indices = super().select(query)
        if len(indices) != 1:
            raise ValueError("figure_disturb requires a nonempty demonstration pool")
        return indices

    @staticmethod
    def compare(zero, one, labels, gold):
        def describe(out):
            if out["mode"] != "score":
                raise ValueError("figure_disturb requires label scoring")
            scores = np.asarray(out["raw"], dtype=float)
            if scores.shape != (len(labels),) or not np.all(np.isfinite(scores)):
                raise ValueError("Expected one finite score per label")
            p = np.exp(scores - scores.max())
            p /= p.sum()
            mask = p > 0
            return p, dict(prediction=out["prediction"], correct=int(out["prediction"] == gold),
                           label_scores=scores.tolist(), probabilities=p.tolist(),
                           true_label_probability=float(p[list(labels).index(gold)]),
                           entropy=float(-np.sum(p[mask] * np.log(p[mask]))))
        p, before = describe(zero)
        q, after = describe(one)
        m = (p + q) / 2
        def kl(x):
            mask = x > 0
            return np.sum(x[mask] * (np.log(x[mask]) - np.log(m[mask])))
        return dict(zero_shot=before, one_shot=after,
                    js_divergence=float(max(0., (kl(p) + kl(q)) / 2)))
