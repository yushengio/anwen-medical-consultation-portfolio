# 知识文档索引

知识文档按审核后的 UTF-8 JSON 清单导入。每项记录源文件、文档类型和访问范围；科室级访问需提供科室编号。未明确授权的资料默认保持受限。

```json
[
  {"path": "reviewed-guideline.txt", "doc_type": "guideline", "category": "指南", "scope": "doctor", "department_id": 7}
]
```

运行 `python -m scripts.rebuild_knowledge_index manifest.json --collection <新集合名称>` 构建索引，并在部署配置中选择目标集合。更新或撤权时使用独立集合，完成访问验证后再切换；旧集合不会自动公开。权限变更和索引版本由 Redis 注册表核验，检查失败时不返回对应文档。

系统使用向量与 BM25 混合检索并重排结果。建立和查询索引必须使用相同的 Embedding 模型及维度；变更模型时应构建新集合。
