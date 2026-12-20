"""集中配置：从环境变量读取，避免在模块导入时抛错。

设计要点：
- 所有可调参数都支持环境变量覆盖
- 不在 import 阶段强制校验 API Key，方便单元测试和离线构建
- 路径默认值基于项目根目录推导，保证从任意工作目录运行都一致
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_EXTENSIONS = (".txt", ".md")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: str) -> Path:
    """相对路径统一按项目根目录解析，保证从任意工作目录运行都一致。"""
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


@dataclass(slots=True)
class Settings:
    """运行期配置。"""

    # --- LLM ---
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # --- Milvus ---
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""
    milvus_db_name: str = ""
    milvus_collection: str = "rag_documents"

    # --- 路径 ---
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "sample")
    manifest_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data_manifest.json")
    image_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "images")
    image_collection: str = "rag_images"
    image_embedding_model: str = "OFA-Sys/chinese-clip-vit-base-patch16"
    image_embedding_dimension: int = 512
    image_caption_model: str = "Salesforce/blip-image-captioning-base"

    # --- 模型 ---
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dimension: int = 512
    cross_encoder_model: str = "BAAI/bge-reranker-base"
    enable_reranker: bool = True

    # --- 切分与检索 ---
    chunk_size: int = 200
    chunk_overlap: int = 40
    retrieve_k: int = 8
    rerank_top_k: int = 4
    context_max_chars: int = 1800
    scan_limit: int = 2000

    # --- 融合权重 ---
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    rrf_k: int = 60

    @classmethod
    def load(cls) -> "Settings":
        """读取 .env 与系统环境变量。"""
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        load_dotenv(override=False)

        data_dir = _resolve_path(os.getenv("DATA_DIR", "data/sample"))
        manifest_path = _resolve_path(os.getenv("MANIFEST_PATH", "data_manifest.json"))

        return cls(
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
            milvus_token=os.getenv("MILVUS_TOKEN", ""),
            milvus_db_name=os.getenv("MILVUS_DB_NAME", ""),
            milvus_collection=os.getenv("MILVUS_COLLECTION_NAME", "rag_documents"),
            data_dir=data_dir,
            manifest_path=manifest_path,
            image_dir=_resolve_path(os.getenv("IMAGE_DIR", "data/images")),
            image_collection=os.getenv("IMAGE_COLLECTION_NAME", "rag_images"),
            image_embedding_model=os.getenv(
                "IMAGE_EMBEDDING_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16"
            ),
            image_embedding_dimension=_env_int("IMAGE_EMBEDDING_DIMENSION", 512),
            image_caption_model=os.getenv("IMAGE_CAPTION_MODEL", "Salesforce/blip-image-captioning-base"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
            embedding_dimension=_env_int("EMBEDDING_DIMENSION", 512),
            cross_encoder_model=os.getenv("CROSS_ENCODER_MODEL", "BAAI/bge-reranker-base"),
            enable_reranker=_env_bool("ENABLE_RERANKER", True),
            chunk_size=_env_int("CHUNK_SIZE", 200),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 40),
            retrieve_k=_env_int("RETRIEVE_K", 8),
            rerank_top_k=_env_int("RERANK_TOP_K", 4),
            context_max_chars=_env_int("CONTEXT_MAX_CHARS", 1800),
            scan_limit=_env_int("SCAN_LIMIT", 2000),
            dense_weight=_env_float("DENSE_WEIGHT", 0.7),
            sparse_weight=_env_float("SPARSE_WEIGHT", 0.3),
            rrf_k=_env_int("RRF_K", 60),
        )

    def require_llm(self) -> None:
        """需要调用大模型前显式校验。"""
        if not self.deepseek_api_key:
            raise ValueError(
                "未配置 DEEPSEEK_API_KEY，请复制 .env.example 为 .env 并填入密钥。"
            )

    def describe(self) -> str:
        """用于启动时打印的关键配置摘要。"""
        return (
            f"Milvus: {self.milvus_uri} | collection: {self.milvus_collection}\n"
            f"Embedding: {self.embedding_model} (dim={self.embedding_dimension})\n"
            f"Reranker: {self.cross_encoder_model} (enabled={self.enable_reranker})\n"
            f"LLM: {self.deepseek_model}\n"
            f"Data dir: {self.data_dir}"
        )
