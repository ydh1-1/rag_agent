from langchain_core.tools import tool


def create_search_tool(retriever):
    """把检索器包装成 LangChain Tool，供 Agent 2 ReAct 循环调用"""

    @tool
    def search_prd(query: str) -> str:
        """搜索 PRD 产品需求文档库。传入关键词或问题，返回最相关的文档片段。
        适用场景：需要了解功能规则、业务逻辑、约束条件、支付方式等产品定义时。"""
        docs = retriever.invoke(query)
        if not docs:
            return "未找到相关文档"
        return "\n\n".join(
            f"[片段{i + 1}]: {doc.page_content}"
            for i, doc in enumerate(docs)
        )

    return search_prd
