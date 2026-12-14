"Inference wrapper used by the API: ArabicMedicalClassifier(artifacts_dir).predict(text_or_list)."
import json
from pathlib import Path

import numpy as np

try:                                    # works as a package module and as a plain file next to the artifacts
    from .text_pipeline import Vocabulary, normalize_arabic
except ImportError:
    from text_pipeline import Vocabulary, normalize_arabic


class ArabicMedicalClassifier:
    def __init__(self, artifacts_dir="."):
        import tensorflow as tf         # imported here so that importing this module stays cheap
        d = Path(artifacts_dir)
        read = lambda f: json.loads((d / f).read_text(encoding="utf-8"))
        self.config = read("config.json")
        self.labels = read("labels.json")                      # [{"id", "ar", "en"}, ...]
        self.vocab = Vocabulary(read("vocab.json"))
        self.seq_len = int(self.config["seq_len"])
        self.min_confidence = float(self.config["min_confidence"])
        self.model = tf.keras.models.load_model(str(d / "model.keras"))
        self.model(np.zeros((1, self.seq_len), dtype="int32"), training=False)   # warm-up call

    def predict(self, texts, top_k=3):
        "One string -> one dict. A list of strings -> a list of dicts (same order)."
        single = isinstance(texts, str)
        texts = [texts] if single else list(texts)
        cleaned = [normalize_arabic(t) for t in texts]
        results = [self._empty() for _ in texts]
        keep = [i for i, c in enumerate(cleaned) if c]         # empty text gets no prediction
        if keep:
            x = self.vocab.encode([cleaned[i] for i in keep], self.seq_len)
            probs = self.model(x, training=False).numpy()
            for i, p in zip(keep, probs):
                order = np.argsort(p)[::-1]
                top = int(order[0])
                known = self.vocab.known_ratio(cleaned[i])
                confidence = float(p[top])
                results[i] = {
                    "category_id": top,
                    "category_ar": self.labels[top]["ar"],
                    "category_en": self.labels[top]["en"],
                    "confidence": confidence,
                    "accepted": bool(confidence >= self.min_confidence and known > 0),
                    "known_token_ratio": known,
                    "top_k": [{"category_ar": self.labels[int(j)]["ar"], "category_en": self.labels[int(j)]["en"],
                               "probability": float(p[j])} for j in order[:top_k]],
                }
        return results[0] if single else results

    @staticmethod
    def _empty():
        return {"category_id": None, "category_ar": None, "category_en": None, "confidence": 0.0,
                "accepted": False, "known_token_ratio": 0.0, "top_k": []}
