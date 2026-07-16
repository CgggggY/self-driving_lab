import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class LocalVectorStore:
    """Simple local vector database for RAG.

    This uses a persisted vector matrix and metadata. It can be replaced with
    Chroma, FAISS, Milvus, or Qdrant without changing the agent contract.
    """

    def __init__(self, root: str = "rag") -> None:
        self.root = Path(root)
        if not self.root.is_absolute():
            self.root = Path(__file__).resolve().parents[1] / self.root
        self.index_path = self.root / "vector_index.pkl"
        self.vectorizer = HashingVectorizer(n_features=4096, alternate_sign=False, norm="l2")
        self.texts: List[str] = []
        self.metadata: List[Dict[str, Any]] = []
        self.matrix = None
        self.load_or_build()

    def load_or_build(self) -> None:
        if self.index_path.exists():
            with self.index_path.open("rb") as f:
                payload = pickle.load(f)
            self.texts = payload["texts"]
            self.metadata = payload["metadata"]
            self.matrix = payload["matrix"]
            return
        self.build()

    def build(self) -> None:
        docs_dir = self.root / "documents"
        docs_dir.mkdir(parents=True, exist_ok=True)
        chunks: List[str] = []
        metadata: List[Dict[str, Any]] = []
        for path in docs_dir.glob("*.md"):
            text = path.read_text(encoding="utf-8")
            for i, chunk in enumerate(self._chunk_text(text)):
                chunks.append(chunk)
                metadata.append({"source": path.name, "chunk_id": i})
        if not chunks:
            chunks = ["No domain documents found."]
            metadata = [{"source": "empty", "chunk_id": 0}]
        self.texts = chunks
        self.metadata = metadata
        self.matrix = self.vectorizer.transform(chunks)
        with self.index_path.open("wb") as f:
            pickle.dump({"texts": self.texts, "metadata": self.metadata, "matrix": self.matrix}, f)

    def query(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if self.matrix is None:
            return []
        q = self.vectorizer.transform([query])
        scores = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "text": self.texts[int(i)],
                "metadata": self.metadata[int(i)],
                "score": float(scores[int(i)]),
            }
            for i in order
        ]

    def _chunk_text(self, text: str, max_chars: int = 900) -> List[str]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: List[str] = []
        current = ""
        for para in paragraphs:
            if len(current) + len(para) > max_chars and current:
                chunks.append(current)
                current = para
            else:
                current = f"{current}\n\n{para}".strip()
        if current:
            chunks.append(current)
        return chunks
