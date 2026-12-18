# 天宫医疗 Agent

天宫医疗 Agent 是基于 FastAPI、LangChain 和 LangGraph 的医疗领域多 Agent 项目。当前核心流程支持多轮症状追问、急症提示、分诊建议与模拟挂号，并将结构化问诊记录写入 PostgreSQL。

系统结合 Neo4j 医学图谱、Milvus 症状向量索引和 Redis 会话存储。问诊结果仅供分诊参考，不能代替医生面诊。

## 工作台截图

截图来自本地运行的 Gradio 工作台，使用合成数据，不连接真实模型或患者资料。

<table>
  <tr>
    <td colspan="2" align="center"><img src="docs/images/01-inquiry-workbench.png" alt="智慧问诊工作台" width="75%"><br><strong>智慧问诊</strong></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="docs/images/02-knowledge-retrieval.png" alt="知识检索与通道状态" width="100%"><br><strong>知识检索</strong></td>
    <td width="50%" align="center"><img src="docs/images/03-operations-dashboard.png" alt="运营统计表格与图表" width="100%"><br><strong>运营统计</strong></td>
  </tr>
</table>

## 本地演示

复制 `.env.example` 为 `.env`，配置中间件、模型和一个至少 32 字节的随机 `AUTH_JWT_SECRET`。示例数据库口令只适用于隔离的本机演示环境；Compose 服务端口仅绑定 `127.0.0.1`。不要将示例口令用于共享或生产环境。启动后端之前执行数据库迁移，模型和数据使用受控演示环境。

~~~bash
conda create -n tiangong python=3.13
conda activate tiangong
pip install -r requirements.txt
docker compose up -d
alembic upgrade head
alembic check
python -m scripts.create_account demo_patient patient
python -m scripts.create_account demo_ops operation
uvicorn src.main:app --host 127.0.0.1 --port 8000
~~~

另开终端运行 `python -m demos.gradio_rag`。医生账号使用 `--department-id` 绑定科室编号，患者使用 `--patient-id` 关联演示档案。Gradio 根据登录账号的角色和权限显示管理、处方审核和演示过程面板；过程面板还要求启用 `DEMO_TRACE_ENABLED`。工作台包含问诊、文档/图谱/SQL 检索、运营查询与 Apache ECharts 图表、报告辅助页。后端地址由 `DEMO_API_URL` 配置。

远程 Embedding 服务不可用时，可在 `.env` 显式设置 `EMBEDDING_PROVIDER=local` 并重启服务。安装 `fastembed` 依赖后运行 `python -m scripts.download_local_embeddings` 下载固定版本的本地中文 BGE 模型，再运行 `python -m scripts.init_symptom_index` 建立隔离的症状索引。新文档必须使用相同模型重新索引，不能混用不同维度的向量。详见[本地嵌入说明](docs/implementation/local-embeddings.md)。

~~~
POST /api/v1/auth/login
POST /api/v1/chat
POST /api/v1/knowledge/search
POST /api/v1/knowledge/upload
POST /api/v1/operations/query
GET  /api/v1/auth/me
POST /api/v1/prescriptions/review
POST /api/v1/prescriptions/submit
POST /api/v1/reports
GET  /api/v1/reports
GET  /api/v1/reports/{report_id}
DELETE /api/v1/reports/{report_id}
~~~

业务接口通过 Authorization Bearer 使用登录令牌。文本和带文本层 PDF 仅用于检验条目辅助核对，不补充参考范围、不作诊断；扫描件与影像不支持。报告按当前账号隔离，支持删除和自动过期。参见[报告支持边界](docs/implementation/report-analysis.md)。

## 知识检索

文档切分、向量化入库；向量 + BM25 混合召回加重排序；按问题路由至文档、图谱、统计查询三类通道。

## 会话与查询安全

Supervisor 对话历史在消息 token 数超过 4000 或消息数超过 12 时触发摘要，摘要后保留最近 12 条消息；对应 Settings 为 `SUMMARIZATION_TRIGGER_TOKENS`、`SUMMARIZATION_TRIGGER_MESSAGES` 和 `SUMMARIZATION_KEEP_MESSAGES`。聊天限流默认每个用户每分钟 20 次，由 Redis Lua 脚本在一次 `EVAL` 中原子补充和扣减令牌，键为 `chat:rate:v1:{user_id}`。

问诊会话使用 `thread_id = f"{user_id}:{session_id}"`，Redis 键为 `inquiry:state:{thread_id}`、`inquiry_active:{thread_id}` 和 `inquiry:lock:{thread_id}`。状态和激活标记使用 `INQUIRY_SESSION_TTL`（默认 3600 秒）；并发锁有效 60 秒。演示 trace 默认关闭，只有 `DEMO_TRACE_ENABLED=true` 且当前角色为 doctor 或 operation 时 API 才返回，Gradio 按 `/api/v1/auth/me` 返回的有效能力显示过程面板。

Graph RAG 使用 NL2Cypher：模型结构化生成 `{cypher, params}`，提示中包含图谱节点、属性、关系和方向。执行前只接受只读子句和参数化用户值，整条查询的关系模式跳数累计最多三跳；未提供时补 `LIMIT 50`，最终通过 Neo4j `execute_read` 在 6 秒期限内运行。Schema 用作生成提示，执行器的确定性校验负责语法与操作边界。

数据查询使用表字段白名单、语法校验、只读事务。

处方审核和提交接口仅医生可用。剂量规则决定最终规则结论，LLM 分数和理由仅作补充；配伍禁忌会阻止提交并要求删除对应药品，其他风险必须由医生逐项确认。`/review` 接收处方文本，返回绑定医生的 `review_id` 及脱敏审核结果；完整快照保存在 Redis `prescription:review:{review_id}`，`PRESCRIPTION_REVIEW_TTL_SECONDS` 默认 1800 秒。风险 ID 绑定检查类型与风险内容。`/submit` 仅接收 `{review_id, acknowledged_risks}`，直接引用该次结果，不再调用模型审核；过期、越权、未全部确认和重复提交会被拒绝。验证后以 `GETDEL` 原子消费快照，提交记录保存医生 ID、review_id、药品和已确认风险，不保存患者手机号或身份证号。写库失败会回滚并要求重新审核，不恢复已消费快照。

## 离线回归

26 类业务场景离线回归 26/26 通过（其中 10 类为常见症状问诊，使用替身依赖，只验证流程，不代表医学效果）。

GitHub Actions 的 **Offline Scenario E2E** 会在推送、Pull Request 和手动触发时重跑这 26 类场景。该工作流使用替身依赖，属于离线流程端到端回归；真实模型和中间件集成测试需单独配置环境。

~~~bash
ruff check src scripts test demos
pytest -m "not integration"
PYTHONPATH=. python scripts/run_scenario_evaluation.py --output output/evaluations/scenarios-offline.json
~~~

## 数据

使用 `scripts/bootstrap.py` 导入 `medical.json` 后，本地数据统计如下（实际核验）：

医学数据文件和演示记录未随仓库发布；以下为本地导入数据的聚合计数，不包含患者明细。

| PostgreSQL 实体/关联 | 数量 |
|---|---:|
| 科室 | 54 |
| 疾病 | 8,807 |
| 症状 | 5,998 |
| 药品 | 3,828 |
| 疾病-症状关联 | 54,707 |
| 疾病-药品关联 | 74,119 |

| Neo4j 节点 | 数量 | Neo4j 关系 | 数量 |
|---|---:|---|---:|
| Disease | 8,807 | HAS_SYMPTOM | 54,710 |
| Symptom | 5,998 | BELONGS_TO | 16,781 |
| Drug | 3,828 | COMMON_DRUG | 14,647 |
| Department | 54 | RECOMMEND_DRUG | 59,465 |
| Check | 3,353 | NEED_CHECK | 39,418 |
| Food | 4,746 | DO_EAT | 40,221 |
| Producer | 0 | NO_EAT | 22,239 |
|  |  | ACOMPANY_WITH | 12,024 |

Milvus `symptom_index` 向量数为 5,998，与 PostgreSQL 症状行数一致。Neo4j 的关系数量按关系对计数，数据源中同一疾病可以关联多个科室，因此不要求与 PostgreSQL 的疾病-症状关联表行数完全相同。

## 智慧问诊

问诊流程的节点与条件分支见[智慧问诊状态图](docs/inquiry_graph.md)。

```text
收到患者消息
  ├─ 入口纯规则检查退出词与急症关键词/组合 → emergency_check 后结束
  ├─ round == 0 → load_context → emergency_check → extract_symptoms
  ├─ 追问/澄清阶段 → parse_answer（结构化解析或症状提取）→ query_candidates
  ├─ extract_symptoms / parse_answer 更新肯定症状后复查单项急症及组合 → 命中则 emergency_check → END
  ├─ Top5 候选与上下文加权、收敛判断
  │    ├─ 未收敛 → ask，等待下一轮
  │    └─ 收敛/轮数已满 → conclude，写 pending_booking 记录
  ├─ 无症状或无匹配候选 → clarify（必要时结束并写 no_match 记录）
  └─ AWAIT_BOOKING → 入口直达 booking；同意、拒绝或二次不明确后结束
```

年龄、性别只给候选疾病置信度加权。急症规则同时检查当轮原文与已确认症状，图谱“惊厥”“呕血”等明确同义词映射到既有单关键词；否认和不确定症状不参与。局部肌肉跳动按完整图谱名称排除，原文关键词匹配保持不变。发热后确认惊厥会独立触发急症提示；普通发热仍不等于高热。图谱映射、排除项和待复核的保守保留清单见[问诊状态图说明](docs/inquiry_graph.md)。

基础置信度为命中症状数除以该疾病的全部症状数，按基础分取 Top5 后再叠加上下文权重并重排。患者既往病史和最近 5 次就诊诊断加 0.15、长期记忆加 0.10、年龄/性别与易感人群匹配加 0.05、否认候选疾病独有核心症状减 0.20，最终截断到 0–1。至少确认两个症状且已问过追问后，Top1 达到 0.70 或领先 Top2 至少 0.30 时收敛；最多问诊 10 轮，第 5 轮后候选很接近时标注可能性接近，达到轮数上限或无可问症状时标注信息有限。

运行终端演示：

```bash
python scripts/demo_inquiry.py --patient-id 2
```

以下对话来自本地 Docker 数据与 DeepSeek 实际运行 `demo_inquiry.py` 的一次演示（输出已省略医生个人信息；演示挂号使用固定虚构医生）：

```text
患者：这两天头疼，还有点发烧，流鼻涕
系统：我再问您几个症状，您看有没有：
① 发烧并发冷
② 嗓子干、发烫
③ 情绪性感冒
有的话告诉我哪些有，没有的不用说。

患者：有的
系统：根据您描述的症状（头痛、流鼻涕、发烧、发热伴寒战、咽喉干燥及灼热感、情绪性感冒），初步分析如下：
· 可能相关的疾病：感冒（可能性：较高）
· 建议就诊科室：呼吸内科
· 可能需要的检查：肺和胸膜听诊、白细胞计数（WBC）、血常规、尿常规、内科检查
……（固定免责声明及预约询问）

患者：需要
系统：已为您成功预约挂号！
预约号：APT……
就诊科室：呼吸内科
就诊医生：呼吸内科门诊医生
就诊时间：演示时段（模拟挂号）
（演示系统，模拟挂号）
```

演示依赖当前导入的医学词表，样例词表中有个别可疑症状节点（如“情绪性感冒”）；系统会按图谱原样展示并建议医生确认，不将其当作诊断结论。

