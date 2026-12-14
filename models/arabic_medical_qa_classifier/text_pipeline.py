"Shared text pipeline: imported by the training notebook AND by the API (single source of truth)."
import re
from collections import Counter

import numpy as np

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1

_DIGITS = {**{0x0660 + i: str(i) for i in range(10)}, **{0x06F0 + i: str(i) for i in range(10)}}
_DIACRITICS = re.compile("[\u064B-\u065F\u0670\u0640]")   # tashkeel, dagger alef, tatweel
_ALEF = re.compile("[\u0625\u0623\u0622\u0671]")           # alef with hamza / madda / wasla
_NUMBERS = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s]|_")
_REPEATS = re.compile(r"(.)\1{2,}")
_SPACES = re.compile(r"\s+")


def normalize_arabic(text) -> str:
    "Clean one Arabic text (uses no statistics from the data)."
    text = str(text).translate(_DIGITS)
    text = _DIACRITICS.sub("", text)
    text = _ALEF.sub("\u0627", text)
    text = (text.replace("\u0649", "\u064A").replace("\u0629", "\u0647")
                .replace("\u0624", "\u0648").replace("\u0626", "\u064A"))
    text = text.lower()
    text = _NUMBERS.sub(" NUM ", text)
    text = _PUNCT.sub(" ", text)
    text = _REPEATS.sub(r"\1\1", text)
    return _SPACES.sub(" ", text).strip()


class Vocabulary:
    "Word -> integer ID. ID 0 is padding, ID 1 is an unknown word. Input texts must already be cleaned."

    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.index = {t: i for i, t in enumerate(self.tokens)}

    @classmethod
    def build(cls, texts, max_tokens):
        counts = Counter(w for t in texts for w in t.split())
        words = sorted(counts, key=lambda w: (-counts[w], w))[: max_tokens - 2]
        return cls([PAD, UNK] + words)

    def __len__(self):
        return len(self.tokens)

    def encode(self, texts, seq_len):
        "Cleaned texts -> int32 matrix (n, seq_len). Longer texts are cut, shorter ones padded at the end."
        out = np.zeros((len(texts), seq_len), dtype="int32")
        for r, text in enumerate(texts):
            ids = [self.index.get(w, UNK_ID) for w in text.split()[:seq_len]]
            out[r, : len(ids)] = ids
        return out

    def known_ratio(self, text):
        "Share of words in a cleaned text that exist in the vocabulary."
        words = text.split()
        return sum(w in self.index for w in words) / len(words) if words else 0.0
