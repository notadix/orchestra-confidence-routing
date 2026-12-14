from __future__ import annotations

from typing import Dict, List

from .. import config


class ChromaStore:
    def __init__(self, collection_name: str = "task_memory"):
        self.collection_name = collection_name
        self._backend = None
        self._fallback: List[Dict] = []
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
            self._collection = self._client.get_or_create_collection(
                name=collection_name)
            self._backend = "chroma"
        except Exception:
            self._backend = "memory"

    def store(self, task: Dict, answer: str) -> None:
        doc = f"{task.get('prompt','')} => {answer}"
        meta = {
            "task_id": str(task.get("id")),
            "task_type": str(task.get("task_type", "general")),
            "domain": str(task.get("domain", "general")),
        }
        if self._backend == "chroma":
            self._collection.upsert(
                ids=[str(task.get("id"))], documents=[doc], metadatas=[meta])
        else:
            self._fallback.append({"doc": doc, "meta": meta,
                                   "prompt": task.get("prompt", "")})

    def retrieve(self, query: str, k: int = 2) -> List[str]:
        if not query:
            return []
        if self._backend == "chroma":
            try:
                n = self._collection.count()
            except Exception:
                n = 0
            if n == 0:
                return []
            res = self._collection.query(query_texts=[query],
                                         n_results=min(k, n))
            docs = res.get("documents", [[]])
            return docs[0] if docs else []
        qwords = set(query.lower().split())
        scored = []
        for item in self._fallback:
            overlap = len(qwords & set(item["prompt"].lower().split()))
            if overlap:
                scored.append((overlap, item["doc"]))
        scored.sort(reverse=True)
        return [d for _, d in scored[:k]]

    def count(self) -> int:
        if self._backend == "chroma":
            try:
                return self._collection.count()
            except Exception:
                return 0
        return len(self._fallback)
