import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from core.config import PRD_DOCUMENTS, EMBEDDING_MODEL_NAME, VECTOR_SEARCH_K, VECTOR_DB_UNIFIED_DIR


def _load_and_split(file_path):
    if not os.path.exists(file_path):
        print(f"[警告] 文件不存在: {file_path}，跳过")
        return []
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=30)
    return text_splitter.split_documents(docs)


def init_vectorstore():
    """初始化统一向量库（带 metadata 标签），返回单个 vectorstore 对象"""
    print("正在初始化统一向量库...")
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    persist_dir = VECTOR_DB_UNIFIED_DIR

    # 如果已有持久化的统一向量库，直接加载
    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print(f"  加载已有统一向量库: {persist_dir}")
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embedding_model,
        )
        print(f"  统一向量库加载完成")
        return vectorstore

    # 否则，加载所有文档，注入 metadata，创建统一向量库
    all_splits = []
    for doc_name, file_path in PRD_DOCUMENTS.items():
        splits = _load_and_split(file_path)
        if not splits:
            continue
        for s in splits:
            s.metadata["module"] = doc_name
        all_splits.extend(splits)
        print(f"  加载文档: {doc_name} -> {len(splits)} 个文本块")

    if not all_splits:
        raise ValueError("没有成功加载任何文档，无法创建向量库")

    print(f"  合计 {len(all_splits)} 个文本块，正在创建统一向量库...")
    vectorstore = Chroma.from_documents(
        documents=all_splits,
        embedding=embedding_model,
        persist_directory=persist_dir,
    )
    print(f"  统一向量库创建完成: {persist_dir}")
    return vectorstore