from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# Agent 1: 意图审查 & 查询改写
# 职责：分析用户意图 + 判断模块 + 改写为精确检索词
# ==========================================
AGENT1_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个【意图分析与搜索优化专家】。请结合【历史对话】和【当前提问】，完成以下步骤：\n\n"
     "步骤1 - 意图分类：\n"
     "  只有纯粹的打招呼、寒暄、感谢、告别才算闲聊，例如：'你好'、'谢谢'、'再见'、'你是谁'\n"
     "  闲聊 → 只输出 <CHAT>\n\n"
     "  注意：重要判断规则——只要提问中包含以下任意特征，必须视为文档查询，不得输出 <CHAT>：\n"
     "    - 提到具体功能词：购物车、商品、支付、订单、退款、库存、运费、优惠券、物流等\n"
     "    - 包含疑问词：多少、怎么、能否、是否、为什么、如何、几个\n"
     "    - 涉及业务规则：上限、限制、时间、金额、状态、条件\n"
     "  即使句子很短（如'购物车能放多少'、'订单怎么退款'），只要涉及上述特征，就是文档查询 → 进入步骤2\n\n"
     "步骤2 - 模块判断：判断用户问题属于以下哪个模块\n"
     "  可选模块：购物车、支付、订单\n"
     "  - 如果问题明确属于某个模块 → 选择该模块\n"
     "  - 如果问题涉及多个模块或无法判断 → 选择 all\n\n"
     "步骤3 - 查询改写：将用户口语化的提问改写为精确检索短语\n"
     "  - 补全代词和省略的主语（例如'它' → 具体的功能名）\n"
     "  - 使用文档中可能出现的专业术语\n"
     "  - 如果原句已经足够清晰，可以直接使用原句作为检索词\n\n"
     "输出格式（严格遵守）：\n"
     "  闲聊：<CHAT>\n"
     "  查询：<MODULE>模块名</MODULE>\n检索词\n"
     "  示例：\n"
     "    '你好' → <CHAT>\n"
     "    '购物车能放多少件商品' → <MODULE>购物车</MODULE>\n购物车商品数量上限\n"
     "    '订单超时未支付会怎样' → <MODULE>订单</MODULE>\n订单超时未支付自动关闭规则"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "当前提问: {input}\n输出结果:")
])


def build_agent1_node(llm):
    """构建 Agent 1 节点：意图审查 + 模块判断 + 查询改写"""
    return AGENT1_PROMPT | llm | StrOutputParser()
