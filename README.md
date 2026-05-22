# PRD 智能问答 Agent

基于 RAG (检索增强生成) 的 PRD 产品需求文档智能问答系统。

## 架构

三 Agent 流水线 + LangGraph 编排：

```
用户提问 → Agent 1 (意图改写) → Agent 2 (ReAct 检索) ⇄ Agent 3 (答案审核)
                                        ↑________________________↓
                                             最多 3 轮修正
```

- **Agent 1** — 意图分析与查询改写（闲聊过滤 + 口语转精确检索词）
- **Agent 2** — ReAct 工具调用，搜索向量知识库并生成答案
- **Agent 3** — 答案审核，检测幻觉并反馈修正

## 技术栈

| 组件 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| LLM | DeepSeek Chat |
| Agent 编排 | LangGraph StateGraph |
| 向量库 | ChromaDB（持久化） |
| Embedding | BAAI/bge-small-zh-v1.5 |
| 文档处理 | LangChain TextLoader + RecursiveCharacterTextSplitter |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 DeepSeek API Key
```

### 3. 准备知识库文档

将 PRD 文档放到 `data/prd.md`（已有示例）。

### 4. 启动服务

```bash
cd prd_agent
python main.py
```

服务运行在 `http://127.0.0.1:8080`。

### 5. 调用 API

```bash
curl -X POST http://127.0.0.1:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "购物车能放多少件商品？", "session_id": "user_001"}'
```

## 运行测试

```bash
pytest tests/ -v
```

## 项目结构

```
more_agent/
├── common/              # 共享模块（数据路径配置）
├── data/                # 知识库文档
│   └── prd.md           # PRD 产品需求文档
├── prd_agent/           # 主应用
│   ├── agents/          # 三个 Agent 的实现
│   │   ├── intent_rewriter.py   # Agent 1
│   │   ├── react_executor.py    # Agent 2
│   │   └── answer_verifier.py   # Agent 3
│   ├── knowledge_base.py  # 向量库初始化
│   ├── rag_chain.py       # LangGraph 流水线编排
│   ├── tools.py           # LangChain 工具定义
│   ├── session.py         # 会话管理
│   ├── config.py          # 配置
│   └── main.py            # FastAPI 入口
├── tests/               # 测试
├── requirements.txt
└── .env.example
```
