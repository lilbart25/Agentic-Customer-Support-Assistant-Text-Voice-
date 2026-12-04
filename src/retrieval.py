"""KB retrieval: chunk the markdown docs by section, embed locally, exact search with FAISS.

Embeddings: BAAI/bge-small-en-v1.5 via sentence-transformers, run locally on CPU.
Groq does not serve embeddings; a local model needs no second key, has no rate limit and
gives the same vectors every run. Known weakness: it is English-centric, so Hinglish
queries retrieve worse.

Index: FAISS IndexFlatIP over normalised vectors (inner product = cosine similarity).
With ~70 chunks an exact search is instant; an approximate index would add nothing.
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from src.models import Passage

KB_DIR = Path(__file__).resolve().parents[1] / "kb"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 recommends this prefix on short retrieval queries (not on the passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

TOP_K = 4
SIMILARITY_FLOOR = 0.55  # chosen from evals/results/retrieval_probe.csv, see DECISIONS.md


def chunk_markdown(doc: str, markdown: str) -> list[Passage]:
    """One passage per '## ' section. The doc title is kept with every section."""
    title, section, body, passages = doc, None, [], []

    def flush():
        text = "\n".join(body).strip()
        if section and text:
            passages.append(Passage(doc=doc, title=title, section=section, text=text))

    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            section, body = line[3:].strip(), []
        else:
            body.append(line)
    flush()
    return passages


def load_kb(kb_dir: Path = KB_DIR) -> list[Passage]:
    passages: list[Passage] = []
    for path in sorted(kb_dir.glob("*.md")):
        passages.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
    return passages


class Retriever:
    def __init__(self, passages: list[Passage], *, model_name: str = EMBED_MODEL, encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer  # slow import, only when needed
            encoder = SentenceTransformer(model_name, device="cpu")
        self._encoder = encoder
        self.passages = passages
        vectors = self._embed([f"{p.title} — {p.section}\n{p.text}" for p in passages])
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vectors, dtype="float32")

    def search(self, query: str, k: int = 4) -> list[Passage]:
        """Top-k passages by cosine similarity, best first, each with its score."""
        query_vec = self._embed([QUERY_PREFIX + query])
        scores, ids = self._index.search(query_vec, min(k, len(self.passages)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            p = self.passages[idx]
            results.append(Passage(p.doc, p.title, p.section, p.text, float(score)))
        return results
