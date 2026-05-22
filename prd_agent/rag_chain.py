from typing import TypedDict

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import BaseMessage

from config import DEEPSEEK_API_KEY, DEEPSEEK_API_BASE, LLM_MODEL_NAME
from session import get_session_history
from agents.intent_rewriter import build_agent1_node
from agents.answer_verifier import build_agent3_node
from agents.react_executor import agent2_react_execute

MAX_OUTER_LOOP = 3

llm = ChatOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_API_BASE,
    model=LLM_MODEL_NAME
)

class RAGState(TypedDict):
    input: str
    rewritten_query: str
    chat_history: list[BaseMessage]
    context: str
    answer: str
    verdict: str
    verify_round: int

def build_rag_chain(retriever):
    agent1_node_fn = build_agent1_node(llm)
    agent3_node_fn = build_agent3_node(llm)

    def rewrite(state: RAGState):
        result = agent1_node_fn.invoke({
            "input": state["input"],
            "chat_history": state.get("chat_history", [])
        })
        print(f"\n{'='*50}")
        print(f"[Agent1-改写员] 原始: {state['input']}")
        print(f"[Agent1-改写员] 改写: {result}")
        return {"rewritten_query": result, "verify_round": 0}

    def check_chat(state: RAGState) -> str:
        if "<CHAT>" in state.get("rewritten_query", ""):
            return "chat"
        return "search"

    def chat_response(state: RAGState):
        return {"answer": "你好！我是你的专属 PRD 测试助手，有什么关于需求文档的问题随时问我哦。"}

    def execute_react(state: RAGState):
        verdict = state.get("verdict", "")
        prev_answer = state.get("answer", "")
        is_retry = bool(
            prev_answer
            and verdict
            and not verdict.strip().upper().startswith("PASS")
        )

        print(f"[Agent2-ReAct] 开始执行{' (修正模式)' if is_retry else ''}...")
        answer, context = agent2_react_execute(
            llm=llm,
            retriever=retriever,
            original_input=state["input"],
            rewritten_query=state["rewritten_query"],
            chat_history=state.get("chat_history", []),
            previous_answer=prev_answer if is_retry else None,
            feedback=verdict if is_retry else None
        )
        return {"answer": answer, "context": context}

    def verify(state: RAGState):
        context = state.get("context", "")
        if not context.strip():
            print("[Agent3-审查员] 无检索上下文，跳过审核")
            return {"verdict": "PASS"}

        round_num = state.get("verify_round", 0) + 1
        print(f"\n[Agent3-审查员 第{round_num}轮] 审核中...")

        verdict = agent3_node_fn.invoke({
            "context": context,
            "answer": state["answer"]
        })
        print(f"[Agent3-审查员 第{round_num}轮] 判定: {verdict[:100]}...")

        if verdict.strip().upper().startswith("PASS"):
            print(f"[Agent3-审查员 第{round_num}轮] ✓ 通过")
        return {"verdict": verdict, "verify_round": round_num}

    def check_verdict(state: RAGState) -> str:
        verdict = state.get("verdict", "")
        round_num = state.get("verify_round", 0)

        if verdict.strip().upper().startswith("PASS"):
            return "pass"
        if round_num >= MAX_OUTER_LOOP:
            print(f"[Agent3-审查员] 已达最大外循环 {MAX_OUTER_LOOP} 轮，强制输出")
            return "max_retries"
        print(f"[Agent3-审查员 第{round_num}轮] ✗ 退回 Agent 2 修改")
        return "retry"

    def max_retries_handler(state: RAGState):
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

    compiled = graph.compile()

    # 只输出 answer 字符串，避免 state dict 污染聊天记录
    chain = compiled | RunnableLambda(lambda state: state.get("answer", ""))

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history"
    )

    return chain_with_history
