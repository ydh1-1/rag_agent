from langchain_core.chat_history import InMemoryChatMessageHistory

# 全局字典，存放不同用户的聊天记录（生产环境可换成 Redis）
session_store = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """根据 session_id 获取对应的聊天记录"""
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]
