"""Lossless UTF-8 byte tokenizer shared with the C++ engine."""

from __future__ import annotations

from typing import Iterable


class ByteTokenizer:
    """Maps UTF-8 bytes to token IDs 0..255.

    This bootstrap tokenizer is intentionally simple. It handles arbitrary
    Unicode text losslessly, but uses more tokens than a trained BPE tokenizer.
    """

    vocab_size = 256

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(tokens: Iterable[int]) -> str:
        values = list(tokens)
        if any(not isinstance(token, int) or token < 0 or token > 255 for token in values):
            raise ValueError("Kix byte token IDs must be integers in the range [0, 255]")
        return bytes(values).decode("utf-8", errors="replace")
