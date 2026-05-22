from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from prd_agent.tools import create_search_tool

REACT_SYSTEM_PROMPT = """你是一个 ReAct 执行者，负责根据 PRD 产品需求文档回答用户问题。

## 规则
- 每个论断必须有文档依据，文档没提到的直接说"文档中未提到"
- 效率优先，不要无意义地重复搜索"""


def agent2_react_execute(llm, retriever, original_input, rewritten_query,
                         chat_history=None, previous_answer=None, feedback=None):
    search_tool = create_search_tool(retriever)
    agent = create_react_agent(llm, [search_tool])

    user_parts = [f"用户问题: {original_input}"]
    if rewritten_query:
        user_parts.append(f"建议检索词: {rewritten_query}")

    if feedback and previous_answer:
        user_parts.append(f"\n[上一版答案]: {previous_answer}")
        user_parts.append(f"[审核反馈 - 需要修正的问题]: {feedback}")
        user_parts.append("\n请根据审核反馈，必要时重新搜索文档，修正你的答案。")
    else:
        user_parts.append("\n请搜索相关文档并回答。")

    messages = [
        SystemMessage(content=REACT_SYSTEM_PROMPT),
        HumanMessage(content="\n".join(user_parts))
    ]

    try:
        result = agent.invoke({"messages": messages})
    except Exception as e:
        print(f"  [ReAct Error] {e}")
        return f"执行出错: {str(e)}", ""

    all_messages = result.get("messages", [])

    # 提取最终答案：最后一个有 content 且无 tool_calls 的 AIMessage
    answer = ""
    for msg in reversed(all_messages):
        if hasattr(msg, "content") and msg.content and not getattr(msg, "tool_calls", None):
            answer = msg.content
            break

    # 提取所有工具返回的上下文
    context_parts = []
    for msg in all_messages:
        if isinstance(msg, ToolMessage):
            context_parts.append(msg.content)

    context = "\n\n".join(context_parts)
    return answer or "未能生成回答", context
