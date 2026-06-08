from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# Agent 3: 答案审核 & 防幻觉验证
# 职责：审核答案是否基于 context，输出 PASS 或 FAIL + 具体修改意见
# ==========================================
AGENT3_VERIFY_PROMPT = ChatPromptTemplate.from_template("""你是一个严格的【答案审核专家】。请对比 AI 回答和检索到的文档，判断回答是否完全基于文档内容。

[检索到的 PRD 文档上下文]:
{context}

[AI 生成的回答]:
{answer}

审核规则（严格遵守）：
1. 如果回答中每个论断都能在文档中找到明确依据 → 只输出一个词：PASS
2. 如果回答中有任何编造、推测或超出文档范围的内容 → 输出 FAIL: <具体指出哪个部分有问题，应该如何修改>
   - 例如: FAIL: "200件"这个数字在文档中没有出现，应改为"文档中未提到具体数量"
   - 例如: FAIL: 回答编造了"工期30天"，文档中没有工期信息，应删除该部分并说明未找到相关信息

只输出 PASS 或 FAIL: <意见>，不要输出其他任何内容。""")


def build_agent3_node(llm):
    """构建 Agent 3 节点：答案审核（审稿人角色，只输出 PASS/FAIL）"""
    return AGENT3_VERIFY_PROMPT | llm | StrOutputParser()
