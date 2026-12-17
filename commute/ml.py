"""The machine learning parts: sentence embeddings, an intent classifier and rank fusion.

Everything runs on a normal laptop CPU. If the embedding package is missing, the app falls back
to TF-IDF search and keyword rules.
"""
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

TRAINING = Path(__file__).parent / "intent_examples.json"


class Embedder:
    """WordLlama: 256-number token vectors taken from a large language model.

    A sentence vector is the average of its token vectors, scaled to length 1, so the dot product of
    two sentences is their cosine similarity.
    """

    def __init__(self):
        import wordllama
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer
        home = Path(wordllama.__file__).parent       # both files ship inside the package
        self.tokenizer = Tokenizer.from_file(str(home / "tokenizers" / "l2_supercat_tokenizer_config.json"))
        self.weights = load_file(str(home / "weights" / "l2_supercat_256.safetensors"))["embedding.weight"].astype(np.float32)

    def __call__(self, texts):
        out = np.zeros((len(texts), self.weights.shape[1]), np.float32)
        for i, e in enumerate(self.tokenizer.encode_batch(list(texts), add_special_tokens=False)):
            ids = [t for t, real in zip(e.ids, e.attention_mask) if real]
            if ids:
                out[i] = self.weights[ids].mean(axis=0)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@lru_cache(maxsize=1)
def get_embedder():
    try:
        return Embedder()
    except Exception as e:
        logging.getLogger(__name__).warning("No embeddings, using TF-IDF and rules only: %s", e)
        return None


class IntentClassifier:
    """Logistic regression on sentence embeddings. Labels: trip, facts, other.

    `mask` hides place names and bus numbers first, so the model learns the question, not the place.
    """

    def __init__(self, embed, mask):
        data = json.loads(TRAINING.read_text(encoding="utf-8"))
        texts = [t for label in data for t in data[label]]
        labels = [label for label in data for _ in data[label]]
        self.embed, self.mask = embed, mask
        self.model = LogisticRegression(C=30, max_iter=2000, class_weight="balanced").fit(embed([mask(t) for t in texts]), labels)

    def __call__(self, text):
        p = self.model.predict_proba(self.embed([self.mask(text)]))[0]
        i = int(p.argmax())
        return str(self.model.classes_[i]), float(p[i])


@lru_cache(maxsize=1)
def get_classifier():
    from .knowledge import mask_names
    embed = get_embedder()
    return IntentClassifier(embed, mask_names) if embed else None


def rank_fusion(*scores, k=60):
    """Reciprocal Rank Fusion: sum of 1 / (k + rank) over several rankings. Higher is better."""
    total = np.zeros(len(scores[0]))
    for s in scores:
        rank = np.empty(len(s))
        rank[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
        total += 1 / (k + rank)
    return total
