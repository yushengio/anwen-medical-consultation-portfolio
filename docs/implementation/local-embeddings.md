# 本地中文嵌入

系统支持使用固定版本的 BAAI/bge-small-zh-v1.5 ONNX 模型进行本地向量化。模型分发版本为 Qdrant/bge-small-zh-v1.5，固定 revision 为 `46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59`，采用 MIT 许可。模型输出为 512 维向量，权重保存在 `data/models/`，不会随代码提交。

安装 `fastembed` 后运行：

```bash
python -m scripts.download_local_embeddings
```

在 `.env` 设置 `EMBEDDING_PROVIDER=local`，并按需配置 `LOCAL_EMBEDDING_PATH`。症状索引可用以下命令初始化：

```bash
python -m scripts.init_symptom_index
```

同一索引的入库和查询必须使用相同的 Embedding 模型及向量维度。切换模型时应重建到独立集合，再通过配置切换；不要将不同维度的向量混入一个集合。

模型来源：[BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) 与 [Qdrant 分发模型](https://huggingface.co/Qdrant/bge-small-zh-v1.5)。
