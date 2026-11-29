"""文档加载与切分。"""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import SUPPORTED_EXTENSIONS, Settings
from .schema import FILENAME_FIELD, SOURCE_FIELD


def _with_file_metadata(doc: Document) -> Document:
    source_path = doc.metadata.get("source", "")
    doc.metadata[FILENAME_FIELD] = os.path.basename(source_path)
    doc.metadata[SOURCE_FIELD] = source_path
    return doc


def load_documents(data_dir: Path) -> list[Document]:
    """递归加载目录下的 txt / md 文档。"""
    all_documents: list[Document] = []

    for ext in SUPPORTED_EXTENSIONS:
        loader = DirectoryLoader(
            str(data_dir),
            glob=f"**/*{ext}",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8", "autodetect_encoding": True},
            show_progress=False,
            use_multithreading=True,
            recursive=True,
        )
        try:
            docs = loader.load()
        except Exception as exc:  # 单个格式失败不影响其他格式
            print(f"  - 跳过 {ext}（{exc}）")
            continue
        print(f"  ✓ 加载 {ext} 文件 {len(docs)} 个")
        all_documents.extend(_with_file_metadata(doc) for doc in docs)

    if not all_documents:
        formats = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"目录 {data_dir} 下没有可加载的文档（支持: {formats}）")

    return all_documents


def load_single_document(source: Path) -> list[Document]:
    """加载单个文件，用于增量更新。"""
    loader = TextLoader(str(source), encoding="utf-8", autodetect_encoding=True)
    return [_with_file_metadata(doc) for doc in loader.load()]


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """按配置切分为 chunk。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return splitter.split_documents(documents)
