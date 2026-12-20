"""Image indexing and cross-modal retrieval backed by an independent Milvus collection."""

from __future__ import annotations

import hashlib
import random
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from pymilvus import DataType, MilvusClient

from .config import Settings
from .indexer import build_client

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGE_FIELDS = ["image_id", "path", "filename", "caption", "tags", "content_hash"]


def _query_all(client: MilvusClient, collection: str, output_fields: list[str]) -> list[dict[str, Any]]:
    iterator = client.query_iterator(collection_name=collection, filter='image_id != ""',
                                     output_fields=output_fields, batch_size=1000)
    rows: list[dict[str, Any]] = []
    try:
        while batch := iterator.next():
            rows.extend(batch)
    finally:
        iterator.close()
    return rows


def count_images(settings: Settings, client: MilvusClient | None = None) -> int:
    client = client or build_client(settings)
    if not client.has_collection(settings.image_collection):
        return 0
    return len(_query_all(client, settings.image_collection, ["image_id"]))


@lru_cache(maxsize=2)
def _clip_model(model_name: str):
    try:
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor
    except ImportError as exc:  # pragma: no cover - optional image feature
        raise RuntimeError("Image search requires the 'image' extra: pip install -e .[image]") from exc
    processor = ChineseCLIPProcessor.from_pretrained(model_name)
    model = ChineseCLIPModel.from_pretrained(model_name)
    model.eval()
    return model, processor


@lru_cache(maxsize=1)
def _captioner(model_name: str):
    try:
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except ImportError as exc:  # pragma: no cover - optional image feature
        raise RuntimeError("Caption generation requires the 'image' extra: pip install -e .[image]") from exc
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model.eval()
    return processor, model


def _open_image(path: Path):
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Image indexing requires Pillow: pip install -e .[image]") from exc
    with Image.open(path) as image:
        return image.convert("RGB")


def _embed_text(text: str, settings: Settings) -> list[float]:
    import torch

    model, processor = _clip_model(settings.image_embedding_model)
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.inference_mode():
        vector = model.get_text_features(**inputs)
        vector = _coerce_feature(vector, model, "text")
    vector = torch.nn.functional.normalize(vector, p=2, dim=-1)
    return vector[0].cpu().tolist()


def _embed_image(path: Path, settings: Settings) -> list[float]:
    import torch

    model, processor = _clip_model(settings.image_embedding_model)
    inputs = processor(images=_open_image(path), return_tensors="pt")
    with torch.inference_mode():
        vector = model.get_image_features(**inputs)
        vector = _coerce_feature(vector, model, "image")
    vector = torch.nn.functional.normalize(vector, p=2, dim=-1)
    return vector[0].cpu().tolist()


def _coerce_feature(output, model, modality: str):
    """Normalize differences in Transformers feature APIs across releases."""
    if hasattr(output, "pooler_output"):
        output = output.pooler_output
        projection = getattr(model, f"{modality}_projection", None)
        if projection is None:
            projection = getattr(model, "visual_projection" if modality == "image" else "text_projection")
        # Some Transformers releases return pooled features before projection;
        # others already return the projected CLIP embedding in pooler_output.
        if output.shape[-1] == projection.in_features:
            output = projection(output)
        elif output.shape[-1] != projection.out_features:
            raise ValueError(
                f"Unexpected {modality} feature dimension {output.shape[-1]}; "
                f"expected {projection.in_features} or {projection.out_features}"
            )
    elif hasattr(output, "image_embeds"):
        output = output.image_embeds
    elif hasattr(output, "text_embeds"):
        output = output.text_embeds
    if not hasattr(output, "ndim"):
        raise TypeError(f"Unexpected {modality} feature output: {type(output).__name__}")
    return output


def generate_image_tags(path: Path, settings: Settings) -> tuple[str, str]:
    """Return a generated caption and compact tags. Human review belongs in review CSV."""
    if not settings.image_caption_model:
        return "", ""
    processor, model = _captioner(settings.image_caption_model)
    image = _open_image(path)
    import torch

    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=40, repetition_penalty=1.2,
                                no_repeat_ngram_size=3)
    caption = processor.decode(output[0], skip_special_tokens=True).strip()
    tags = ", ".join(dict.fromkeys(re.findall(r"[\w\u4e00-\u9fff-]+", caption.lower())))
    return caption, tags


def ensure_image_collection(client: MilvusClient, settings: Settings) -> None:
    name = settings.image_collection
    if client.has_collection(name):
        return
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("image_id", DataType.VARCHAR, is_primary=True, max_length=1024)
    schema.add_field("path", DataType.VARCHAR, max_length=4096)
    schema.add_field("filename", DataType.VARCHAR, max_length=1024)
    schema.add_field("caption", DataType.VARCHAR, max_length=4096)
    schema.add_field("tags", DataType.VARCHAR, max_length=4096)
    schema.add_field("content_hash", DataType.VARCHAR, max_length=64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=settings.image_embedding_dimension)
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
    client.create_collection(collection_name=name, schema=schema, index_params=indexes)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_images(settings: Settings, client: MilvusClient | None = None, refresh_tags: bool = False) -> dict[str, int]:
    client = client or build_client(settings)
    ensure_image_collection(client, settings)
    settings.image_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(path for path in settings.image_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    known_rows = _query_all(client, settings.image_collection, IMAGE_FIELDS)
    known = {row["image_id"]: row for row in known_rows}
    current: set[str] = set()
    added = updated = 0
    for path in paths:
        image_id = path.relative_to(settings.image_dir).as_posix()
        current.add(image_id)
        digest = _digest(path)
        existing = known.get(image_id)
        if existing and existing.get("content_hash") == digest and not refresh_tags:
            continue
        caption, tags = generate_image_tags(path, settings)
        relative_path = str(path.resolve())
        record = {
            "image_id": image_id, "path": relative_path, "filename": path.name,
            "caption": caption, "tags": tags, "content_hash": digest,
            "vector": _embed_image(path, settings),
        }
        client.upsert(collection_name=settings.image_collection, data=[record])
        if existing:
            updated += 1
        else:
            added += 1
    deleted = set(known) - current
    for image_id in deleted:
        client.delete(collection_name=settings.image_collection, filter=f'image_id == "{image_id.replace(chr(34), chr(92)+chr(34))}"')
    client.load_collection(settings.image_collection)
    return {"added": added, "updated": updated, "deleted": len(deleted), "total": len(current)}


_VISUAL_TERMS = {
    "红色": ("red",), "红": ("red",), "蓝色": ("blue",), "蓝": ("blue",),
    "绿色": ("green",), "黑色": ("black",), "白色": ("white",), "黄色": ("yellow",),
    "室内": ("indoors", "indoor", "inside", "room"),
    "室外": ("outdoors", "outdoor", "outside"),
    "人": ("person", "people", "man", "woman"), "男人": ("man", "male"),
    "女人": ("woman", "female"), "狗": ("dog",), "猫": ("cat",), "车": ("car",),
    "衣服": ("shirt", "clothing", "wearing"),
}


def _tokens(query: str) -> list[str]:
    lowered = query.lower()
    words = re.findall(r"[a-zA-Z0-9]+", lowered)
    # BLIP captions are usually English. Map common Chinese visual attributes to
    # caption vocabulary so attribute filtering also works for Chinese queries.
    for phrase, equivalents in _VISUAL_TERMS.items():
        if phrase in lowered:
            words.extend(equivalents)
    return list(dict.fromkeys(words))


def _filter_groups(query: str) -> list[list[str]]:
    lowered = query.lower()
    groups = [list(synonyms) for phrase, synonyms in _VISUAL_TERMS.items() if phrase in lowered]
    groups.extend([[word] for word in re.findall(r"[a-zA-Z0-9]+", lowered)])
    return groups


def search_images(query: str, settings: Settings, client: MilvusClient | None = None,
                  top_k: int = 12, strategy: str = "dense") -> tuple[list[dict[str, Any]], float]:
    """Strategies: dense CLIP baseline, filtered CLIP, and filtered plus lexical reranking."""
    client = client or build_client(settings)
    if not client.has_collection(settings.image_collection):
        return [], 0.0
    client.load_collection(settings.image_collection)
    terms = _tokens(query)
    expression = ""
    groups = _filter_groups(query)
    if strategy in {"filtered", "rerank"} and groups:
        group_clauses = []
        for group in groups:
            clauses = []
            for term in group:
                escaped = term.replace('"', '\\"')
                clauses.extend([
                    f'caption like "%{escaped}%"',
                    f'tags like "%{escaped}%"',
                    f'filename like "%{escaped}%"',
                    f'image_id like "%{escaped}%"',
                ])
            group_clauses.append("(" + " or ".join(clauses) + ")")
        expression = "(" + " and ".join(group_clauses) + ")"
    started = time.perf_counter()
    hits = client.search(collection_name=settings.image_collection, data=[_embed_text(query, settings)],
                         anns_field="vector", search_params={"metric_type": "COSINE"},
                         limit=max(top_k * 5 if strategy == "rerank" else top_k, top_k),
                         filter=expression or None, output_fields=IMAGE_FIELDS)[0]
    rows = []
    for hit in hits:
        entity = hit.get("entity", {})
        score = float(hit.get("distance", 0) or 0)
        searchable_text = " ".join(
            str(entity.get(field, "")) for field in ("caption", "tags", "filename", "image_id")
        ).lower()
        lexical = sum(1 for term in terms if term in searchable_text)
        entity.update({"score": score, "lexical_matches": lexical})
        rows.append(entity)
    if strategy == "rerank":
        rows.sort(key=lambda row: (row["lexical_matches"], row["score"]), reverse=True)
    elapsed = (time.perf_counter() - started) * 1000
    return rows[:top_k], elapsed


def export_tag_review(settings: Settings, output: Path, sample_size: int = 100, seed: int = 7,
                      client: MilvusClient | None = None) -> int:
    """Export a reproducible sample for human label quality review."""
    client = client or build_client(settings)
    if not client.has_collection(settings.image_collection):
        raise RuntimeError("Image collection is missing; index images first.")
    rows = _query_all(client, settings.image_collection, IMAGE_FIELDS)
    random.Random(seed).shuffle(rows)
    import csv
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "path", "generated_caption", "generated_tags",
                                                    "human_correct", "human_tags", "reviewer_notes"])
        writer.writeheader()
        for row in rows[:sample_size]:
            writer.writerow({"image_id": row["image_id"], "path": row["path"],
                             "generated_caption": row.get("caption", ""), "generated_tags": row.get("tags", ""),
                             "human_correct": "", "human_tags": "", "reviewer_notes": ""})
    return min(sample_size, len(rows))
