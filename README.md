# Financial Agent · 金融知识问答与模拟银行业务助手

[![Tests](https://github.com/ningyiweixia/financial-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/ningyiweixia/financial-agent/actions/workflows/tests.yml)

基于 FastAPI、DeepSeek 和 SQLite 的后端学习项目。通过 Tool Calling 执行确定性的银行业务工具，通过 RAG 检索公开金融法规节选并生成带来源的回答。贷款记录和材料规则均为演示数据。

## 功能

- **金融 Agent**根据自然语言选择工具，检查借记卡开户和个人贷款申请材料，查询模拟贷款进度，或检索法规。支持同一批次的多个工具调用。
- **金融知识问答**提供独立 RAG 接口，以 BGE 中文向量模型检索法规节选，并返回文档标题和链接。
- **聊天与会话**支持单轮、多轮对话。SQLite 在一个事务内保存用户消息和助手回复，支持历史分页及会话级联删除。

## 快速启动

使用 Python 3.12。克隆仓库并安装依赖：

```bash
git clone https://github.com/ningyiweixia/financial-agent.git
cd financial-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Windows PowerShell 下用 `py -3.12 -m venv .venv` 创建环境，运行 `.venv\Scripts\Activate.ps1` 激活，再用 `Copy-Item .env.example .env` 创建配置。

在 `.env` 中填写 `API_KEY`（DeepSeek API Key）。`DB_PATH` 默认为 `chat_messages.db`，相对路径以启动目录为准。首次启动会从 Hugging Face 下载 `BAAI/bge-small-zh-v1.5`（已有缓存时可复用），并自动创建数据库和三条模拟贷款记录。

```bash
python -m uvicorn main:app --reload
```

打开 [Swagger UI](http://127.0.0.1:8000/docs) 查看请求与响应结构。

## API 与演示

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| POST | `/bank/agent` | 选择并执行金融工具 |
| POST | `/bank/knowledge` | 独立法规知识问答 |
| POST | `/chat` | 单轮聊天 |
| POST | `/chat/multi` | 按会话持续聊天 |
| GET | `/sessions/{session_id}/messages` | 分页查看历史消息 |
| DELETE | `/sessions/{session_id}` | 删除会话及消息 |

```bash
curl http://127.0.0.1:8000/bank/agent \
  -H 'Content-Type: application/json' \
  -d '{"question":"查询 LN1001 的贷款进度，同时告诉我存款保险最高偿付限额。"}'
```

模拟申请编号包括 `LN1001`（审核中）、`LN1002`（已通过）和 `LN1003`（已拒绝）。可用 `LN8888` 验证未找到记录时的返回。法规问答响应包含 `answer` 和 `sources`，具体措辞由模型生成。

## 实现

- `main.py` 在 FastAPI lifespan 中初始化 SQLite、加载法规并计算文档向量。路由通过 `Depends` 取得共享资源。
- `bank_agent_router.py` 处理 HTTP 请求与异常。`bank_agent_service.py` 完成一次模型工具选择、Pydantic 参数校验、同批工具分发与结果汇总。`bank_tools.py` 实现具体业务逻辑。对单个工具未查到贷款或法规的场景，后端直接返回结果。
- `rag/` 清洗法规文本，按 200 字符切分并保留 40 字符重叠。BGE 编码后按余弦相似度取 Top-3，再以默认阈值 `0.53` 过滤。该阈值来自 11 道演示问题的小样本实验，可通过 `FinancialRetriever` 构造参数调整。
- `llm_client.py` 使用 OpenAI Python SDK 调用 DeepSeek Responses API。`llm_service.py` 按字符数裁剪聊天上下文，SQLite Store 封装参数化查询及事务。
- `test/` 保留正式测试。`experiments/` 收录早期检索演示和手动验证脚本，例如可从仓库根目录运行 `python -m experiments.inspect_retrieval` 查看阈值实验输出。

## 测试

```bash
python -m pytest -q
```

测试覆盖接口校验、应用启动、临时 SQLite 数据库隔离、工具调度、空结果及检索阈值。测试替换了外部模型调用，无需配置 DeepSeek API Key 或下载 BGE 模型。GitHub Actions 在推送和发起 Pull Request 时运行同一套测试。

## 知识库与局限

项目自带本地法规节选。来源为[征信业管理条例](https://xzfg.moj.gov.cn/front/law/detail?LawID=362)和[存款保险条例](https://policy.mofcom.gov.cn/claw/clawContent.shtml?id=6641)。

法规文本为静态快照，`sources` 表示实际检索到的文档。向量在每次启动时重新计算，Agent 每次请求最多执行一批工具，模拟业务声明仍依赖提示词。项目用于本地学习和演示，当前接口未实现身份认证和权限控制。
