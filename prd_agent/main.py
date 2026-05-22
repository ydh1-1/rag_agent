from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import JSONResponse

from knowledge_base import init_retriever
from rag_chain import build_rag_chain
import uvicorn

app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("========== 系统启动中：正在加载大模型和向量库 ==========")
    try:
        retriever = init_retriever()
        app_state["rag_chain"] = build_rag_chain(retriever)
        print("========== 启动完成：API 已准备就绪！ ==========")
    except Exception as e:
        print(f"========== 启动失败: {e} ==========")
        raise

    yield

    print("========== 服务器正在关闭，释放资源 ==========")
    app_state.clear()


app = FastAPI(
    title="公司 PRD 智能问答 API",
    description="基于本地知识库的 RAG 测试助手",
    version="1.0.0",
    lifespan=lifespan
)


class ChatRequest(BaseModel):
    question: str
    session_id: str = "default_user_123"


@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    chain = app_state.get("rag_chain")
    if chain is None:
        return JSONResponse(
            status_code=503,
            content={"code": 503, "msg": "服务尚未初始化完成", "data": None}
        )

    try:
        result = chain.invoke(
            {"input": request.question},
            config={"configurable": {"session_id": request.session_id}}
        )
        # StateGraph 返回完整 state dict，提取 answer 字段
        answer = result if isinstance(result, str) else result.get("answer", str(result))
    except Exception as e:
        print(f"[API Error] {e}")
        return JSONResponse(
            status_code=500,
            content={"code": 500, "msg": f"处理请求时出错: {str(e)}", "data": None}
        )

    return {
        "code": 200,
        "msg": "success",
        "data": {
            "session_id": request.session_id,
            "answer": answer
        }
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8080, reload=True)
