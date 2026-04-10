from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from rag_app.config import EMBEDDING_MODEL_NAME


BASE_DIR = Path("/Users/mk/PycharmProjects/VKR")
PREPARED_DIR = BASE_DIR / "prepared_laws"

DATASET_PATH = PREPARED_DIR / "dataset.jsonl"
INDEX_DIR = PREPARED_DIR / "index"

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
METADATA_PATH = INDEX_DIR / "metadata.json"
BM25_CORPUS_PATH = INDEX_DIR / "bm25_corpus.json"


def load_dataset(dataset_path: Path) -> List[Dict]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Не найден dataset.jsonl: {dataset_path}")

    rows: List[Dict] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        raise RuntimeError("dataset.jsonl пустой")

    return rows


def prepare_texts_and_metadata(rows: List[Dict]) -> tuple[List[str], List[Dict], List[Dict]]:
    texts: List[str] = []
    metadata_rows: List[Dict] = []
    bm25_rows: List[Dict] = []

    for row in rows:
        text = row["text"]
        source_file = row["source_file"]
        chunk_id = row["chunk_id"]
        metadata = row.get("metadata", {})

        texts.append(text)

        metadata_row = {
            "id": row.get("id"),
            "source_file": source_file,
            "chunk_id": chunk_id,
            "text": text,
            "metadata": metadata,
        }
        metadata_rows.append(metadata_row)

        bm25_row = {
            "text": text,
            "source_file": source_file,
            "chunk_id": chunk_id,
            "metadata": metadata,
        }
        bm25_rows.append(bm25_row)

    return texts, metadata_rows, bm25_rows


def build_embeddings(texts: List[str], model_name: str) -> np.ndarray:
    print("Загружаю модель эмбеддингов...")
    model = SentenceTransformer(model_name)

    print("Строю эмбеддинги...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(embeddings, dtype="float32")
    return embeddings


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    if embeddings.ndim != 2:
        raise ValueError("Эмбеддинги должны быть двумерным массивом")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_outputs(
    index: faiss.Index,
    metadata_rows: List[Dict],
    bm25_rows: List[Dict],
) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(FAISS_INDEX_PATH))
    print(f"FAISS индекс сохранен: {FAISS_INDEX_PATH}")

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata_rows, f, ensure_ascii=False, indent=2)
    print(f"Метаданные сохранены: {METADATA_PATH}")

    with open(BM25_CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(bm25_rows, f, ensure_ascii=False, indent=2)
    print(f"Корпус для BM25 сохранен: {BM25_CORPUS_PATH}")


def main() -> None:
    print(f"Читаю dataset: {DATASET_PATH}")
    rows = load_dataset(DATASET_PATH)

    print(f"Загружено чанков: {len(rows)}")

    texts, metadata_rows, bm25_rows = prepare_texts_and_metadata(rows)

    embeddings = build_embeddings(texts, EMBEDDING_MODEL_NAME)
    index = build_faiss_index(embeddings)

    save_outputs(index, metadata_rows, bm25_rows)

    print("Готово.")


if __name__ == "__main__":
    main()