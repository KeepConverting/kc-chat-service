"""Splits page text into passages for embedding.

Passages stay within one page, so every answer can cite its page. A passage is about MAX_CHARS long
(roughly 500 tokens of English; Arabic uses more tokens per character, which is still well within limits),
breaking at paragraph, then sentence, then word boundaries. Neighbouring passages on a page share OVERLAP_CHARS
so a fact split across a boundary is still found.
"""

import re
from dataclasses import dataclass

MAX_CHARS = 2000
OVERLAP_CHARS = 200


@dataclass
class Chunk:
    page: int
    chunk_index: int
    content: str


def _pieces(text: str, max_chars: int) -> list[str]:
    """Break text into pieces no longer than max_chars, preferring paragraph, sentence, then word breaks."""
    pieces = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        for sentence in re.split(r"(?<=[.!?؟。])\s+", paragraph):
            if len(sentence) <= max_chars:
                pieces.append(sentence)
                continue
            words, current = sentence.split(), ""
            for word in words:
                while len(word) > max_chars:  # a single unbroken run of characters
                    if current:
                        pieces.append(current)
                        current = ""
                    pieces.append(word[:max_chars])
                    word = word[max_chars:]
                if current and len(current) + 1 + len(word) > max_chars:
                    pieces.append(current)
                    current = word
                else:
                    current = f"{current} {word}" if current else word
            if current:
                pieces.append(current)
    return pieces


def _overlap_tail(text: str, overlap_chars: int) -> str:
    if len(text) <= overlap_chars:
        return text
    tail = text[-overlap_chars:]
    space = tail.find(" ")
    return tail[space + 1:] if 0 <= space < len(tail) - 1 else tail


def split_page(page: int, text: str, max_chars: int = MAX_CHARS, overlap_chars: int = OVERLAP_CHARS) -> list[Chunk]:
    chunks: list[str] = []
    current = ""
    # Room for the overlap and the blank line before each piece, so no passage goes over max_chars.
    for piece in _pieces(text, max_chars - overlap_chars - 2):
        candidate = f"{current}\n\n{piece}" if current else piece
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = f"{_overlap_tail(current, overlap_chars)}\n\n{piece}"
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [Chunk(page, i, c) for i, c in enumerate(chunks)]
