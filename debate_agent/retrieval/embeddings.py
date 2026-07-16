"""Deterministic CPU embeddings without a model download or network dependency."""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import re
from collections.abc import Iterable


_TOKENS = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def keyword_tokens(text: str) -> list[str]:
    """Return lower-case words plus overlapping Chinese bigrams for matching."""
    raw = _TOKENS.findall(text.lower())
    tokens: list[str] = []
    cjk_run: list[str] = []
    for item in raw:
        if len(item) == 1 and "\u4e00" <= item <= "\u9fff":
            cjk_run.append(item)
        else:
            tokens.append(item)
            tokens.extend(cjk_run)
            tokens.extend(
                "".join(cjk_run[index : index + 2]) for index in range(len(cjk_run) - 1)
            )
            cjk_run = []
    tokens.extend(cjk_run)
    tokens.extend(
        "".join(cjk_run[index : index + 2]) for index in range(len(cjk_run) - 1)
    )
    return tokens


class HashEmbedding:
    """A small hashed bag-of-terms embedding suitable for optional local ranking."""

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be at least 8")
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        """Embed one string deterministically using signed hashed token counts."""
        vector = [0.0] * self.dimensions
        for token, count in Counter(keyword_tokens(text)).items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign * count
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        """Embed an iterable without any external service call."""
        return [self.embed(text) for text in texts]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Calculate a defensive cosine similarity for pre-normalized vectors."""
    if len(left) != len(right) or not left or not right:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True))
