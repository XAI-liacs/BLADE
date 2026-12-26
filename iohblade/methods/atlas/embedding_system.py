# Ported from ATLAS, framework/embedding_system.py
# Copyright (c) 2026 Danial Yazdani, MIT License (see LICENSE in this folder)
"""One embedding per algorithm, of its name, description and code."""

from __future__ import annotations

import importlib.util
import re
import threading
from collections.abc import Callable

import numpy as np

from ..shinka_evolve.novelty import ngram_embedding

GTE_MODEL = "Alibaba-NLP/gte-large-en-v1.5"
OPENAI_MODELS = ("text-embedding-3-small", "text-embedding-3-large")
SEPARATOR = "\n\n---\n\n"

Embedding = Callable[[str], "np.ndarray | list[float]"]


def preprocess_code(code: str) -> str:
    """Strip docstrings, comments, empty lines and repeated spaces."""
    if not code:
        return code
    processed = re.sub(r'"""[\s\S]*?"""', "", code)
    processed = re.sub(r"'''[\s\S]*?'''", "", processed)
    lines = [_strip_comment(line) for line in processed.split("\n")]
    normalised = []
    for line in lines:
        stripped = line.lstrip()
        if not stripped:
            continue
        indent = line[: len(line) - len(stripped)]
        normalised.append(indent + re.sub(r"  +", " ", stripped))
    return "\n".join(normalised).strip()


def _strip_comment(line: str) -> str:
    quote = None
    for i, char in enumerate(line):
        if char in "\"'":
            if quote is None:
                quote = char
            elif char == quote and line[i - 1] != "\\":
                quote = None
        elif char == "#" and quote is None:
            return line[:i]
    return line


def embedding_text(name: str, description: str, code: str) -> str:
    return SEPARATOR.join((name, description, preprocess_code(code)))


def check_embedding(embedding: str | Embedding) -> None:
    """Raise if the packages for ``embedding`` are not installed.

    Raises:
        ImportError: With the command that installs them.
    """
    if callable(embedding) or embedding == "ngram" or embedding in OPENAI_MODELS:
        return
    if importlib.util.find_spec("sentence_transformers") is None:
        raise ImportError(
            f"ATLAS's embedding model {embedding!r} needs the `atlas` dependency "
            "group (`uv sync --group atlas`, or `pip install "
            "sentence-transformers`). Use embedding='ngram' for an embedding "
            "without a model."
        )


def resolve_embedding(embedding: str | Embedding, device: str = "auto") -> Embedding:
    """The function from text to a vector for the ``embedding`` parameter."""
    if callable(embedding):
        return embedding
    if embedding == "ngram":
        return ngram_embedding
    if embedding in OPENAI_MODELS:
        return _openai_embedding(embedding)
    check_embedding(embedding)
    model = _sentence_transformer(embedding, device)
    return lambda text: model.encode(
        text, normalize_embeddings=True, show_progress_bar=False
    )


# Runs in the same process (one after another, or in threads) share a model.
_models: dict[tuple[str, str], object] = {}
_models_lock = threading.Lock()


def _sentence_transformer(name: str, device: str):
    with _models_lock:
        if (name, device) not in _models:
            from sentence_transformers import SentenceTransformer

            _models[name, device] = SentenceTransformer(
                name, device=None if device == "auto" else device
            )
        return _models[name, device]


def _openai_embedding(model: str) -> Embedding:
    from openai import OpenAI

    client = OpenAI(timeout=240.0, max_retries=3)

    def embed(text: str) -> np.ndarray:
        response = client.embeddings.create(input=text[:30000], model=model)
        vector = np.array(response.data[0].embedding)
        return vector / np.linalg.norm(vector)

    return embed
