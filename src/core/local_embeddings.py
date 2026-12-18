"""本地中文 ONNX 嵌入，首次加载和 CPU 推理均在线程执行。"""
import asyncio
import math
import threading

from langchain_core.embeddings import Embeddings


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str, model_path: str, dimensions: int, threads: int = 4):
        self.model_name = model_name
        self.model_path = model_path
        self.dimensions = dimensions
        self.threads = threads
        self._model = None
        self._lock = threading.Lock()

    def _encode(self, values: list[str], *, query: bool) -> list[list[float]]:
        if not values:
            return []
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding
                self._model = TextEmbedding(
                    model_name=self.model_name, specific_model_path=self.model_path,
                    threads=self.threads, providers=["CPUExecutionProvider"], local_files_only=True,
                )
            iterator = self._model.query_embed(values[0]) if query else self._model.passage_embed(values, batch_size=16)
            vectors = [vector.tolist() for vector in iterator]
        if len(vectors) != len(values) or any(
            len(vector) != self.dimensions or not all(math.isfinite(number) for number in vector)
            for vector in vectors
        ):
            raise ValueError("本地嵌入输出维度或数量不匹配")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, query=False)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], query=True)[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self.embed_query, text))
