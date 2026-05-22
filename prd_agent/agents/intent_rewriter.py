from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# Agent 1: 意图审查 & 查询改写
# 职责：分析用户意图 + 改写为精确检索词
# ==========================================
AGENT1_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个【意图分析与搜索优化专家】。请结合【历史对话】和【当前提问】，完成以下两步：\n\n"
     "步骤1 - 意图分类：判断用户属于以下哪一类\n"
     "  - 打招呼/闲聊 (如'你好'、'谢谢') → 输出 <CHAT>\n"
     "  - 文档查询 (询问 PRD 相关内容) → 进入步骤2\n\n"
     "步骤2 - 查询改写：将用户口语化的提问，改写为适合在 PRD 文档库中做精确检索的查询短语。\n"
     "  - 补全代词和省略的主语（例如'它' → 具体的功能名）\n"
     "  - 使用文档中可能出现的专业术语\n"
     "  - 只输出改写后的检索词，不要解释\n\n"
     "注意：只有打招呼/闲聊才输出 <CHAT>，怀疑是查询的都走步骤2。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "当前提问: {input}\n输出结果:")
])


def build_agent1_node(llm):
    """构建 Agent 1 节点：意图审查 + 查询改写"""
    return AGENT1_PROMPT | llm | StrOutputParser()
