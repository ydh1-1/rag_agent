from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import JSONResponse, HTMLResponse

from knowledge.vectorstore import init_vectorstore
from core.chain import build_rag_chain
import uvicorn

app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("========== 系统启动中：正在加载大模型和统一向量库 ==========")
    try:
        vectorstore = init_vectorstore()
        app_state["rag_chain"] = build_rag_chain(vectorstore)
        print("========== 启动完成：API 已准备就绪！==========")
    except Exception as e:
        print(f"========== 启动失败: {e} ==========")
        raise

    yield

    print("========== 服务器正在关闭，释放资源 ==========")
    app_state.clear()


app = FastAPI(
    title="公司 PRD 智能问答 API",
    description="基于统一向量库的 RAG 问答助手，支持购物车、支付、订单等模块",
    version="3.0.0",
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


CHAT_HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PRD 智能问答</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f0f2f5; height: 100vh; display: flex; flex-direction: column; }
  .header { background: #1677ff; color: white; padding: 16px 24px; font-size: 18px; font-weight: 600; }
  .chat-box { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; }
  .msg { max-width: 70%; padding: 12px 16px; border-radius: 12px; line-height: 1.6; font-size: 14px; white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: #1677ff; color: white; border-bottom-right-radius: 4px; }
  .msg.bot { align-self: flex-start; background: white; color: #333; border-bottom-left-radius: 4px; box-shadow: 0 1px 2px rgba(0,0,0,0.1); }
  .msg.bot.loading { color: #999; }
  .input-area { padding: 16px 24px; background: white; border-top: 1px solid #e8e8e8; display: flex; gap: 12px; }
  .input-area input { flex: 1; padding: 12px 16px; border: 1px solid #d9d9d9; border-radius: 8px; font-size: 14px; outline: none; }
  .input-area input:focus { border-color: #1677ff; }
  .input-area button { padding: 12px 24px; background: #1677ff; color: white; border: none; border-radius: 8px; font-size: 14px; cursor: pointer; }
  .input-area button:hover { background: #4096ff; }
  .input-area button:disabled { background: #ccc; cursor: not-allowed; }
</style>
</head>
<body>
  <div class="header">PRD 智能问答助手</div>
  <div class="chat-box" id="chatBox"></div>
  <div class="input-area">
    <input type="text" id="input" placeholder="请输入你的问题..." onkeydown="if(event.key==='Enter')send()">
    <button onclick="send()" id="btn">发送</button>
  </div>
<script>
const box = document.getElementById('chatBox');
const input = document.getElementById('input');
const btn = document.getElementById('btn');
let sending = false;

function addMsg(text, cls) {
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  box.appendChild(d);
  box.scrollTop = box.scrollHeight;
  return d;
}

async function send() {
  const q = input.value.trim();
  if (!q || sending) return;
  sending = true;
  btn.disabled = true;
  input.value = '';
  addMsg(q, 'user');
  const loading = addMsg('正在思考中...', 'bot loading');
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q, session_id: 'web_user'})
    });
    const data = await res.json();
    loading.remove();
    addMsg(data.data?.answer || data.msg || '请求失败', 'bot');
  } catch(e) {
    loading.remove();
    addMsg('网络错误: ' + e.message, 'bot');
  }
  sending = false;
  btn.disabled = false;
  input.focus();
}
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def chat_page():
    return CHAT_HTML


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="127.0.0.1", port=8080, reload=True)
