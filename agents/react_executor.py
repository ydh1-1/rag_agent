from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

REACT_SYSTEM_PROMPT = """你是一个【PRD 智能问答助手】，负责根据产品需求文档回答用户问题。
## 规则
- 你有一个 search_prd 搜索工具，通过 category 参数指定搜索哪个模块的文档。
- category 可选值：购物车、支付、订单、all。上游已根据问题推荐了 category，你可以沿用，也可以根据实际情况调整。
- 每个论断必须有文档依据，文档没提到的直接说"文档中未提到"。
- 效率优先，不要无意义地重复搜索同一个模块。
- 如果问题涉及多个模块的联动规则，需要分别搜索相关模块后综合回答。
- 始终用中文回答。"""


def build_react_agent(llm, tools):
    """创建 ReAct Agent 实例（只调用一次，后续复用）"""
    return create_react_agent(llm, tools)


def agent2_react_execute(agent, original_input, rewritten_query,
                         chat_history=None, previous_answer=None, feedback=None,
                         category="all"):
    """ReAct 执行器：复用预创建的 agent 实例"""

    # 组装发给大模型的消息内容
    user_parts = []
    user_parts.append(f"用户问题: {original_input}")
    if rewritten_query:
        user_parts.append(f"建议检索词: {rewritten_query}")
    if category:
        user_parts.append(f"建议检索模块: {category}")

    if feedback and previous_answer:
        user_parts.append(f"\n[上一版答案]: {previous_answer}")
        user_parts.append(f"[审核反馈 - 需要修正的问题]: {feedback}")
        user_parts.append("\n请根据审核反馈，必要时重新搜索文档，修正你的答案。")
    else:
        user_parts.append("\n请使用 search_prd 工具检索相关文档并回答。")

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
        has_content_attr = hasattr(msg, "content")
        if has_content_attr:
            content_is_not_empty = bool(msg.content)
        else:
            content_is_not_empty = False
        has_tool_calls = hasattr(msg, "tool_calls") and msg.tool_calls
        is_tool_call = bool(has_tool_calls)
        if has_content_attr and content_is_not_empty and not is_tool_call:
            answer = msg.content
            break

    # 提取所有工具返回的上下文
    context_parts = []
    for msg in all_messages:
        if isinstance(msg, ToolMessage):
            context_parts.append(msg.content)

    context = "\n\n".join(context_parts)
    return answer or "未能生成回答", context
