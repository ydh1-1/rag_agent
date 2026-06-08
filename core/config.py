import os
from dotenv import load_dotenv

# 强制离线模式，避免 HuggingFace 联网超时
os.environ["HF_HUB_OFFLINE"] = "1"

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE")
LLM_MODEL_NAME = "deepseek-chat"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
VECTOR_SEARCH_K = 3

# PRD 文档路径配置（原 common/data_loader.py）
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

PRD_DOCUMENTS = {
    "购物车": os.path.join(DATA_DIR, "prd.md"),
    "支付": os.path.join(DATA_DIR, "prd_payment.md"),
    "订单": os.path.join(DATA_DIR, "prd_order.md"),
}

# 向量库路径
VECTOR_DB_BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
VECTOR_DB_UNIFIED_DIR = os.path.join(VECTOR_DB_BASE_DIR, "chroma_unified")
