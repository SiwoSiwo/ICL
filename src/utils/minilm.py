"""Direct-transformers MiniLM embedding, including offline local directories."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

log = logging.getLogger("icl.minilm")


class MiniLMEmbedder:
    """Masked mean pooling + L2 normalization for all-MiniLM-L6-v2.

    Avoids SentenceTransformer's AutoProcessor path. No random-vector fallback.
    """

    def __init__(
        self, model_name="sentence-transformers/all-MiniLM-L6-v2", device=None, batch_size=64
    ):
        model_name = str(model_name)
        local_path = Path(model_name).expanduser()
        local_files_only = local_path.is_dir()
        if local_files_only:
            model_name = str(local_path.resolve())
        elif local_path.is_absolute() or model_name.startswith(("./", "../", "~", ".\\", "..\\")):
            raise FileNotFoundError(f"Embedding model directory does not exist: {local_path}")
        elif "/" not in model_name:
            model_name = f"sentence-transformers/{model_name}"
        self.model_name = model_name
        self.batch_size = batch_size
        if batch_size < 1:
            raise ValueError("Embedding batch_size must be positive")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info("loading embedding model %s (local_files_only=%s)", model_name, local_files_only)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(
            self.device
        )
        self.model.eval()
        self._cache: dict[str, np.ndarray] = {}

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        token_emb = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().numpy().astype(np.float32)

    def encode(self, texts):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float32)
        unique = list(dict.fromkeys(t for t in items if t not in self._cache))
        for start in range(0, len(unique), self.batch_size):
            chunk = unique[start : start + self.batch_size]
            for text, vector in zip(chunk, self._encode_batch(chunk)):
                self._cache[text] = vector
        out = np.stack([self._cache[text] for text in items])
        return out[0] if single else out
