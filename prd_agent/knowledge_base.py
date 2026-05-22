import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from config import PRD_FILE_PATH, EMBEDDING_MODEL_NAME, VECTOR_SEARCH_K

PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")


def init_retriever():
    """初始化并返回本地向量库检索器（带持久化）"""
    print("正在加载和切分文档...")
    if not os.path.exists(PRD_FILE_PATH):
        raise FileNotFoundError(f"PRD 文档不存在: {PRD_FILE_PATH}")

    loader = TextLoader(PRD_FILE_PATH, encoding="utf-8")
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    splits = text_splitter.split_documents(docs)

    print("正在构建本地向量数据库...")
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print(f"加载已有向量库: {PERSIST_DIR}")
        vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embedding_model,
        )


    else:
        print(f"创建新向量库: {PERSIST_DIR}")
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embedding_model,
            persist_directory=PERSIST_DIR,
        )

    retriever = vectorstore.as_retriever(search_kwargs={"k": VECTOR_SEARCH_K})
    return retriever
