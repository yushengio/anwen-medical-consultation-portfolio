import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any, Iterable

from langchain_core.embeddings import Embeddings
from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

from src.core.config import get_settings

# 集合名
COLLECTION_NAME = get_settings().memory_collection


# 保证集合存在
def _ensure_collection(alias: str, dims: int) -> Collection:
    """确保 Milvus Collection 存在，不存在则创建。alias 为 Milvus 数据库名。默认是 default。"""
    if utility.has_collection(COLLECTION_NAME, using=alias):
        return Collection(COLLECTION_NAME, using=alias, consistency_level="Strong")

    fields = [
        FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=512, is_primary=True),
        FieldSchema(name="namespace", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="key", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="value_json", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dims),
        FieldSchema(name="created_at", dtype=DataType.DOUBLE),
    ]
    schema = CollectionSchema(fields, description="Agent long-term memory")
    collection = Collection(COLLECTION_NAME, schema=schema, using=alias, consistency_level="Strong")

    # 创建向量索引
    collection.create_index(
        field_name="embedding",
        index_params={
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128},
        },
    )
    collection.load()
    return collection


class MilvusStore(BaseStore):
    """
    基于 Milvus 的长期记忆 Store，支持语义相似度检索。

    用法：
        store = MilvusStore(
            alias="tiangong_milvus",
            embeddings=your_embedding_model,
            dims=1536,
        )
        agent = create_agent(model=llm, tools=tools, store=store)
    """

    def __init__(
        self,
        alias: str,
        embeddings: Embeddings,
        dims: int = 1024,
    ):
        self._alias = alias
        self._embeddings = embeddings
        self._dims = dims
        self._collection = _ensure_collection(alias, dims)

    # ------------------------------------------------------------------ #
    # 内部工具方法
    # ------------------------------------------------------------------ #

    def _ns_to_str(self, namespace: tuple[str, ...]) -> str:
        return "/".join(namespace)

    def _make_id(self, namespace: tuple[str, ...], key: str) -> str:
        return f"{self._ns_to_str(namespace)}::{key}"

    def _embed_text(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)

    async def _aembed_text(self, text: str) -> list[float]:
        return await self._embeddings.aembed_query(text)

    def _item_from_hit(self, hit: dict) -> SearchItem:
        value = json.loads(hit["value_json"])
        ns_str = hit["namespace"]
        namespace = tuple(ns_str.split("/")) if ns_str else ()
        return SearchItem(
            namespace=namespace,
            key=hit["key"],
            value=value,
            created_at=datetime.fromtimestamp(hit["created_at"], timezone.utc),
            updated_at=datetime.fromtimestamp(hit["created_at"], timezone.utc),
            score=hit.get("score"),
        )

    # ------------------------------------------------------------------ #
    # BaseStore 必须实现的两个核心方法：batch / abatch
    # 其余 get/put/search/delete 都由 BaseStore 默认实现调用 batch
    # ------------------------------------------------------------------ #

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """同步批量执行操作。
        注意：使用 asyncio.run() 而不是 get_event_loop().run_until_complete()。
        因为 LangGraph 在执行 sync tool 时会放入 thread pool，
        而 thread pool 的线程没有 event loop，get_event_loop() 会抛 RuntimeError。
        asyncio.run() 每次都创建独立的新 event loop，在任意线程中都能安全运行。
        """
        return asyncio.run(self.abatch(list(ops)))

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """异步批量执行操作（核心实现）。"""
        results: list[Result] = []
        for op in ops:
            if isinstance(op, GetOp):
                results.append(await self._aget(op.namespace, op.key))
            elif isinstance(op, PutOp):
                await self._aput(op.namespace, op.key, op.value, op.index)
                results.append(None)
            elif isinstance(op, SearchOp):
                items = await self._asearch(op.namespace_prefix, op.query, op.limit, op.offset, op.filter)
                results.append(items)
            elif isinstance(op, ListNamespacesOp):
                results.append(await self._alist_namespaces(op))
            else:
                results.append(None)
        return results

    # ------------------------------------------------------------------ #
    # 具体操作实现
    # ------------------------------------------------------------------ #

    async def _aput(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any] | None,
        index=None,
    ) -> None:
        """写入或删除一条记忆。"""
        doc_id = self._make_id(namespace, key)

        # value 为 None 表示删除
        if value is None:
            expr = f"id == {json.dumps(doc_id, ensure_ascii=False)}"
            await asyncio.to_thread(self._collection.delete, expr)
            return

        # 将 value 序列化为文本用于生成向量
        text_for_embed = json.dumps(value, ensure_ascii=False)
        embedding = [0.0] * self._dims if index is False else await self._aembed_text(text_for_embed)
        await asyncio.to_thread(self._collection.upsert, [{
            "id": doc_id,
            "namespace": self._ns_to_str(namespace),
            "key": key,
            "value_json": text_for_embed,
            "embedding": embedding,
            "created_at": time.time(),
        }])

    async def _aget(
        self,
        namespace: tuple[str, ...],
        key: str,
    ) -> Item | None:
        """精确查询一条记忆。"""
        doc_id = self._make_id(namespace, key)
        results = await asyncio.to_thread(self._collection.query,
            expr=f"id == {json.dumps(doc_id, ensure_ascii=False)}",
            output_fields=["id", "namespace", "key", "value_json", "created_at"],
        )
        if not results:
            return None
        row = results[0]
        return Item(
            namespace=namespace,
            key=key,
            value=json.loads(row["value_json"]),
            created_at=datetime.fromtimestamp(row["created_at"], timezone.utc),
            updated_at=datetime.fromtimestamp(row["created_at"], timezone.utc),
        )

    async def _asearch(
        self,
        namespace_prefix: tuple[str, ...],
        query: str | None,
        limit: int = 10,
        offset: int = 0,
        filters: dict | None = None,
    ) -> list[SearchItem]:
        """语义相似度检索记忆。"""
        ns_filter = self._ns_to_str(namespace_prefix)
        expr = "namespace != ''"
        if ns_filter:
            exact = json.dumps(ns_filter, ensure_ascii=False)
            descendant = json.dumps(ns_filter + "/%", ensure_ascii=False)
            # UUID 及数字账号不含 LIKE 通配符。任意命名空间仍在结果层再次精确校验。
            expr = f"(namespace == {exact} or namespace like {descendant})"
        window = limit + offset
        if not query:
            def collect_matches():
                iterator = self._collection.query_iterator(
                    expr=expr, output_fields=["id", "namespace", "key", "value_json", "created_at"], batch_size=500,
                )
                items = []
                try:
                    while rows := iterator.next():
                        items.extend(self._item_from_hit(row) for row in rows)
                finally:
                    iterator.close()
                items.sort(key=lambda item: (item.namespace, item.key))
                return self._filter_items(items, namespace_prefix, filters, limit, offset)
            return await asyncio.to_thread(collect_matches)

        # 分批扩大排名窗口，在过滤后应用 offset。达到数据库窗口上限时明确报错。
        query_vec = await self._aembed_text(query)
        while True:
            search_results = await asyncio.to_thread(
                self._collection.search, data=[query_vec], anns_field="embedding",
                param={"metric_type": "COSINE", "params": {"nprobe": 16}},
                limit=window, expr=expr,
                output_fields=["id", "namespace", "key", "value_json", "created_at"],
            )
            hits = search_results[0]
            items = [
                self._item_from_hit({
                    "namespace": hit.entity.get("namespace", ""),
                    "key": hit.entity.get("key", ""),
                    "value_json": hit.entity.get("value_json", "{}"),
                    "created_at": hit.entity.get("created_at"),
                    "score": hit.score,
                }) for hit in hits
            ]
            matched = self._filter_items(items, namespace_prefix, filters, limit, offset)
            if len(matched) == limit or len(hits) < window:
                return matched
            if window >= 16384:
                raise ValueError("向量过滤结果超过存储搜索窗口")
            window = min(16384, max(window * 2, 20))

    @staticmethod
    def _filter_items(items, namespace, filters, limit, offset):
        return [
            item for item in items if item.namespace[:len(namespace)] == namespace
            and all(item.value.get(key) == value for key, value in (filters or {}).items())
        ][offset:offset + limit]

    async def _alist_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        def collect():
            iterator = self._collection.query_iterator(
                expr="namespace != ''", output_fields=["namespace"], batch_size=500,
            )
            values = set()
            try:
                while rows := iterator.next():
                    values.update(tuple(row["namespace"].split("/")) for row in rows if row["namespace"])
            finally:
                iterator.close()
            return values

        namespaces = await asyncio.to_thread(collect)
        for match in op.match_conditions or ():
            length = len(match.path)
            def matches(namespace):
                segment = namespace[:length] if match.match_type == "prefix" else namespace[-length:] if length else ()
                return len(segment) == length and all(
                    part == "*" or part == value for part, value in zip(match.path, segment, strict=True)
                )
            namespaces = {namespace for namespace in namespaces if matches(namespace)}
        if op.max_depth is not None:
            namespaces = {namespace[:op.max_depth] for namespace in namespaces}
        return sorted(namespaces)[op.offset:op.offset + op.limit]
