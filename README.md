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

将 PRD 文档放到 `data/` 目录（已有示例）。

### 4. 启动服务

```bash
cd more_agent
python -m api.main
```

服务运行在 `http://127.0.0.1:8080`。

### 5. 调用 API

```bash
curl -X POST http://127.0.0.1:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "购物车能放多少件商品？", "session_id": "user_001"}'
```

交互式文档：浏览器打开 `http://127.0.0.1:8080/docs`

## 项目结构

```
more_agent/
├── agents/                      # Agent 定义
│   ├── intent_rewriter.py       # Agent 1：意图审查 + 查询改写
│   ├── react_executor.py        # Agent 2：ReAct 执行器
│   └── answer_verifier.py       # Agent 3：答案审核
├── tools/                       # 工具定义
│   ├── __init__.py              # 导出 create_search_tool
│   └── search_prd.py            # search_prd 工具（metadata 过滤）
├── knowledge/                   # 向量库初始化
│   └── vectorstore.py           # ChromaDB 统一向量库
├── core/                        # 核心配置与编排
│   ├── config.py                # 配置（API Key、模型、路径）
│   ├── session.py               # 会话管理
│   └── chain.py                 # LangGraph 流水线编排
├── api/                         # API 入口
│   └── main.py                  # FastAPI 入口
├── data/                        # PRD 文档
│   ├── prd.md                   # 购物车模块
│   ├── prd_payment.md           # 支付模块
│   └── prd_order.md             # 订单模块
├── .env                         # 环境变量（不提交 git）
├── .env.example                 # 环境变量模板
├── requirements.txt             # Python 依赖
└── README.md                    # 项目说明
```

## 运行测试

```bash
pytest tests/ -v
```
