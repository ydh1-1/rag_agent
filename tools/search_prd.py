from langchain_core.tools import tool
from core.config import VECTOR_SEARCH_K


def create_search_tool(vectorstore, available_categories):
    """创建单个搜索工具，通过 category 参数过滤模块。retriever 在创建时预生成，避免重复创建。"""

    categories_str = "、".join(available_categories)

    # 预创建所有 retriever（只创建一次）
    retriever_all = vectorstore.as_retriever(
        search_kwargs={"k": VECTOR_SEARCH_K * len(available_categories)}
    )
    retriever_map = {}
    for cat in available_categories:
        retriever_map[cat] = vectorstore.as_retriever(
            search_kwargs={"k": VECTOR_SEARCH_K, "filter": {"module": cat}}
        )

    def search_prd(query: str, category: str = "all") -> str:
        """搜索 PRD 产品需求文档。

        Args:
            query: 搜索关键词或问题
            category: 文档模块名。可选值：{categories}。搜全部传 "all"。
        """
        # 校验 category 是否合法，不合法则回退为 all
        if category != "all" and category not in available_categories:
            print(f"  [search_prd] 不合法的 category '{category}'，回退为 'all'")
            category = "all"

        if category == "all":
            docs = retriever_all.invoke(query)
        else:
            docs = retriever_map[category].invoke(query)

        if not docs:
            return "未找到相关内容"
        return "\n\n".join(
            f"[片段{i + 1}]: {doc.page_content}"
            for i, doc in enumerate(docs)
        )

    search_prd.__name__ = "search_prd"
    search_prd.__doc__ = search_prd.__doc__.format(categories=categories_str)
    return tool(search_prd)
