import os
import sys
from dotenv import load_dotenv

# 添加父目录到 sys.path，确保能导入 common 模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common import data_loader

# 加载环境变量
load_dotenv()

# --- 模型配置 ---
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE")
LLM_MODEL_NAME = "deepseek-chat"

# --- 向量模型与数据库配置 ---
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
VECTOR_SEARCH_K = 2 # 每次检索最相关的几条片段

# --- 路径配置 ---
PRD_FILE_PATH = data_loader.PATH['prd']