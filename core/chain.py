import re
from typing import TypedDict

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import BaseMessage

from core.config import DEEPSEEK_API_KEY, DEEPSEEK_API_BASE, LLM_MODEL_NAME, PRD_DOCUMENTS
from core.session import get_session_history
from agents.intent_rewriter import build_agent1_node
from agents.answer_verifier import build_agent3_node
from agents.react_executor import build_react_agent, agent2_react_execute
from tools import create_search_tool

MAX_OUTER_LOOP = 3
AVAILABLE_CATEGORIES = list(PRD_DOCUMENTS.keys())

llm = ChatOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_API_BASE,
    model=LLM_MODEL_NAME
)

class RAGState(TypedDict):
    input: str
    rewritten_query: str
    category: str
    chat_history: list[BaseMessage]
    context: str
    answer: str
    verdict: str
    verify_round: int


def _parse_agent1_output(raw_output):
    """解析 Agent 1 的输出，提取 category 和 rewritten_query"""
    if "<CHAT>" in raw_output:
        return "chat", ""

    # 解析 <MODULE>xxx</MODULE>
    module_match = re.search(r"<MODULE>(.*?)</MODULE>", raw_output)
    if module_match:
        category = module_match.group(1).strip()
        # 去掉 MODULE 标签，剩余部分作为检索词
        rewritten_query = re.sub(r"<MODULE>.*?</MODULE>", "", raw_output).strip()
    else:
        # 解析失败，回退为 all
        category = "all"
        rewritten_query = raw_output.strip()

    return category, rewritten_query


def build_rag_chain(vectorstore):
    """构建 RAG 流水线
    Args:
        vectorstore: 统一的 ChromaDB 向量库对象
    """
    agent1_node_fn = build_agent1_node(llm)
    agent3_node_fn = build_agent3_node(llm)
    search_tool = create_search_tool(vectorstore, AVAILABLE_CATEGORIES)
    search_tools = [search_tool]

    # 只创建一次 ReAct Agent，后续请求复用
    react_agent = build_react_agent(llm, search_tools)

    print(f"已创建搜索工具: {search_tool.name}，支持模块: {AVAILABLE_CATEGORIES}")

    def rewrite(state):
        result = agent1_node_fn.invoke({
            "input": state["input"],
            "chat_history": state.get("chat_history", [])
        })
        print(f"\n{'='*50}")
        print(f"[Agent1-改写] 原始: {state['input']}")
        print(f"[Agent1-改写] 输出: {result}")

        category, rewritten_query = _parse_agent1_output(result)
        print(f"[Agent1-改写] 模块: {category}, 检索词: {rewritten_query}")

        return {"rewritten_query": rewritten_query, "category": category, "verify_round": 0}

    def check_chat(state):
        if state.get("category") == "chat" or "<CHAT>" in state.get("rewritten_query", ""):
            return "chat"
        return "search"

    def chat_response(state):
        return {"answer": "你好！我是你的专属 PRD 智能问答助手，有什么问题随时问我。"}

    def execute_react(state):
        verdict = state.get("verdict", "")
        prev_answer = state.get("answer", "")

        if prev_answer and verdict and not verdict.strip().upper().startswith("PASS"):
            is_retry = True
        else:
            is_retry = False

        if is_retry:
            print("[Agent2-ReAct] 开始执行（修正模式）...")
            previous_answer = prev_answer
            feedback = verdict
        else:
            print("[Agent2-ReAct] 开始执行...")
            previous_answer = None
            feedback = None

        answer, context = agent2_react_execute(
            agent=react_agent,
            original_input=state["input"],
            rewritten_query=state["rewritten_query"],
            chat_history=state.get("chat_history", []),
            previous_answer=previous_answer,
            feedback=feedback,
            category=state.get("category", "all")
        )

        return {"answer": answer, "context": context}

    def verify(state):
        context = state.get("context", "")
        if not context.strip():
            print("[Agent3-审核] 无检索上下文，跳过审核")
            return {"verdict": "PASS"}

        round_num = state.get("verify_round", 0) + 1
        print(f"\n[Agent3-审核] 第{round_num}轮 审核中...")

        verdict = agent3_node_fn.invoke({
            "context": context,
            "answer": state["answer"]
        })
        print(f"[Agent3-审核] 第{round_num}轮 判定: {verdict[:100]}...")

        if verdict.strip().upper().startswith("PASS"):
            print(f"[Agent3-审核] 第{round_num}轮 通过")
        return {"verdict": verdict, "verify_round": round_num}

    def check_verdict(state):
        verdict = state.get("verdict", "")
        round_num = state.get("verify_round", 0)

        if verdict.strip().upper().startswith("PASS"):
            return "pass"
        if round_num >= MAX_OUTER_LOOP:
            print(f"[Agent3-审核] 已达最大外循环 {MAX_OUTER_LOOP} 轮，强制输出")
            return "max_retries"
        print(f"[Agent3-审核] 第{round_num}轮 退回 Agent 2 修正")
        return "retry"

    def max_retries_handler(state):
        return {"answer": state["answer"] + "\n\n[审核未完全通过，以上信息仅供参考]"}

    graph = StateGraph(RAGState)

    graph.add_node("rewrite", rewrite)
    graph.add_node("chat_response", chat_response)
    graph.add_node("react", execute_react)
    graph.add_node("verify", verify)
    graph.add_node("max_retries", max_retries_handler)

    graph.set_entry_point("rewrite")

    graph.add_conditional_edges("rewrite", check_chat, {
        "chat": "chat_response",
        "search": "react"
    })
    graph.add_edge("chat_response", END)
    graph.add_edge("react", "verify")
    graph.add_conditional_edges("verify", check_verdict, {
        "pass": END,
        "retry": "react",
        "max_retries": "max_retries"
    })
    graph.add_edge("max_retries", END)

    from langchain_core.runnables import RunnableLambda

    compiled = graph.compile()  # 固定写法

    chain = compiled | RunnableLambda(lambda state: state.get("answer", ""))

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history"
    )

    return chain_with_history
