from __future__ import annotations

import asyncio

from langchain_core.embeddings import Embeddings
from pymilvus import MilvusClient


class MilvusSymptomIndex:
    def __init__(self, embeddings: Embeddings, client: MilvusClient, collection: str = "symptom_index"):
        self.embeddings = embeddings
        self.client = client
        self.collection = collection

    async def nearest(
        self, names: list[str], threshold: float
    ) -> tuple[dict[str, str], list[str]]:
        mapped, unmatched, _scores = await self.nearest_with_scores(names, threshold)
        return mapped, unmatched

    async def nearest_with_scores(
        self, names: list[str], threshold: float
    ) -> tuple[dict[str, str], list[str], dict[str, float | None]]:
        if not names:
            return {}, [], {}
        vectors = await self.embeddings.aembed_documents(names)
        mapped: dict[str, str] = {}
        unmatched: list[str] = []
        scores: dict[str, float | None] = {}
        for name, vector in zip(names, vectors):
            try:
                hits = await asyncio.to_thread(
                    self.client.search,
                    collection_name=self.collection,
                    data=[vector],
                    limit=1,
                    output_fields=["name"],
                )
                hit = hits[0][0] if hits and hits[0] else None
                scores[name] = float(hit["distance"]) if hit else None
                if hit and hit["distance"] >= threshold:
                    mapped[name] = hit["entity"]["name"]
                else:
                    unmatched.append(name)
            except Exception:
                scores[name] = None
                unmatched.append(name)
        return mapped, unmatched, scores
