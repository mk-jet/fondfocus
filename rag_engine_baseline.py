from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover
    BM25Okapi = None

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT_DIR = Path(os.getenv("VKR_PROJECT_DIR", ROOT_DIR))
DEFAULT_DATASET_PATH = Path(os.getenv("VKR_DATASET_PATH", str(DEFAULT_PROJECT_DIR / "prepared_laws" / "dataset.jsonl")))
DEFAULT_INDEX_DIR = Path(os.getenv("VKR_INDEX_DIR", str(DEFAULT_PROJECT_DIR / "prepared_laws" / "index")))
DEFAULT_METADATA_PATH = Path(os.getenv("VKR_METADATA_PATH", str(DEFAULT_INDEX_DIR / "metadata.json")))
DEFAULT_OLLAMA_MODEL = os.getenv("VKR_OLLAMA_MODEL", "qwen2.5:7b-instruct")

STOPWORDS = {
    "и", "или", "в", "во", "на", "с", "со", "по", "для", "при", "от", "до",
    "как", "какие", "какой", "какая", "каким", "какими", "что", "где", "когда",
    "ли", "не", "а", "но", "если", "то", "об", "обо", "о", "у", "из", "за",
    "над", "под", "без", "между", "меж", "это", "этот", "эта", "эти", "также",
    "нужно", "надо", "можно", "должна", "должен", "должны",
}

LAW_SOURCE_MAP = {
    "218": "218-fz.txt",
    "156": "156-fz.txt",
    "152": "152-fz.txt",
    "149": "149-fz.txt",
    "135": "135-fz.txt",
    "39": "39-fz.txt",
    "214": "214-fz.txt",
    "190": "190-fz.txt",
    "208": "208-fz.txt",
    "101": "101-fz.txt",
    "14": "14-fz.txt",
}


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    title: str = ""
    article_number: str = ""
    article_heading: str = ""
    law_name: str = ""
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class EngineInitError(RuntimeError):
    pass


class LocalRAGEngine:
    def __init__(
        self,
        dataset_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        top_k: int = 5,
        use_ollama: bool = False,
        ollama_model: Optional[str] = None,
        debug: bool = False,
        **_: Any,
    ) -> None:
        self.dataset_path = Path(dataset_path) if dataset_path else DEFAULT_DATASET_PATH
        self.metadata_path = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH
        self.top_k = int(top_k)
        self.use_ollama = bool(use_ollama)
        self.ollama_model = ollama_model or DEFAULT_OLLAMA_MODEL
        self.debug = debug

        self.chunks: List[Chunk] = []
        self.tokenized_corpus: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

        self._load_corpus()
        self._build_bm25()

    def ask(self, query: str, mode: str = "full", top_k: Optional[int] = None, **kwargs: Any) -> Dict[str, Any]:
        top_k = int(top_k or self.top_k)
        debug_enabled = bool(kwargs.get("debug", self.debug))
        retrieved = self._retrieve(query, top_k=max(top_k + 3, 8))
        answer = self._build_answer(query, retrieved[:top_k])
        sources = [self._source_dict(c, i + 1) for i, c in enumerate(retrieved[:top_k])]
        suggestions = [self._source_dict(c, i + 1) for i, c in enumerate(retrieved[top_k: top_k + 3])]
        result: Dict[str, Any] = {
            "query": query,
            "mode": mode,
            "answer": answer,
            "main_answer": answer,
            "quick_answer": self._quick_answer(answer),
            "sources": sources,
            "suggestions": suggestions,
            "used_subqueries": [query],
            "route": "baseline_bm25",
            "debug": {"qtype": "baseline", "search_plan_used": False, "aspects": []},
        }
        if debug_enabled:
            result["debug"]["retrieved"] = [self._chunk_to_dict(c) for c in retrieved]
        return result

    def _load_corpus(self) -> None:
        if not self.dataset_path.exists():
            raise EngineInitError(f"Не найден dataset.jsonl: {self.dataset_path}")
        meta_by_chunk, meta_by_pos = self._load_metadata_maps()
        with self.dataset_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = str(item.get("text") or item.get("chunk_text") or "").strip()
                if not text:
                    continue
                chunk_id = str(item.get("chunk_id") or item.get("id") or f"chunk_{line_no}")
                meta = meta_by_chunk.get(chunk_id) or meta_by_pos.get(line_no) or {}
                merged = {**meta, **item}
                source = self._pick_source(merged, text)
                law_name = self._pick_law_name(merged, source, text)
                article_number, article_heading = self._pick_article(merged, text)
                title = self._pick_title(merged, law_name, article_number, article_heading, source, text)
                self.chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        text=text,
                        source=source,
                        title=title,
                        article_number=article_number,
                        article_heading=article_heading,
                        law_name=law_name,
                        metadata=merged,
                    )
                )
        if not self.chunks:
            raise EngineInitError("Корпус пуст: baseline не загрузил ни одного чанка.")

    def _load_metadata_maps(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[int, Dict[str, Any]]]:
        by_chunk: Dict[str, Dict[str, Any]] = {}
        by_pos: Dict[int, Dict[str, Any]] = {}
        if not self.metadata_path.exists():
            return by_chunk, by_pos
        try:
            items = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except Exception:
            return by_chunk, by_pos
        if not isinstance(items, list):
            return by_chunk, by_pos
        for pos, item in enumerate(items, 1):
            if not isinstance(item, dict):
                continue
            chunk_id = str(item.get("chunk_id") or item.get("id") or "")
            if chunk_id:
                by_chunk[chunk_id] = item
            by_pos[pos] = item
        return by_chunk, by_pos

    def _pick_source(self, item: Dict[str, Any], text: str) -> str:
        for key in ("source", "source_file", "file", "file_name", "doc_id", "filename"):
            value = item.get(key)
            if value:
                return str(value)
        law_name = str(item.get("law_name") or item.get("document_title") or "")
        m = re.search(r"(?:№|N\s*)(\d{1,4})[-–‑]?(?:фз|fz)?", law_name.lower())
        if not m:
            m = re.search(r"\b(\d{1,4})[-–‑](?:фз|fz)\b", text.lower())
        if m and m.group(1) in LAW_SOURCE_MAP:
            return LAW_SOURCE_MAP[m.group(1)]
        if "персональн" in text.lower():
            return "152-fz.txt"
        if "государственн" in text.lower() and "регистрац" in text.lower() and "недвиж" in text.lower():
            return "218-fz.txt"
        return "unknown"

    def _pick_law_name(self, item: Dict[str, Any], source: str, text: str) -> str:
        for key in ("law_name", "document_title", "doc_title"):
            value = item.get(key)
            if value:
                return str(value)
        source_lower = source.lower()
        if source_lower != "unknown":
            return source
        first = " ".join(text.split()[:14]).strip()
        return first[:180]

    def _pick_article(self, item: Dict[str, Any], text: str) -> Tuple[str, str]:
        article_number = str(item.get("article_number") or item.get("article") or "").strip()
        article_heading = str(item.get("article_heading") or item.get("article_title") or "").strip()
        if article_number or article_heading:
            return article_number, article_heading
        m = re.search(r"Статья\s+([0-9]+(?:\.[0-9]+)?(?:-[0-9]+)?)", text)
        if m:
            article_number = m.group(1)
            after = text[m.start():].splitlines()[0].strip()
            article_heading = after[:240]
        return article_number, article_heading

    def _pick_title(self, item: Dict[str, Any], law_name: str, article_number: str, article_heading: str, source: str, text: str) -> str:
        for key in ("title", "header", "section_title"):
            value = item.get(key)
            if value:
                return str(value)
        if law_name and article_number:
            return f"{law_name}, статья {article_number}"
        if law_name and article_heading:
            return f"{law_name}, {article_heading}"
        first = " ".join(text.split()[:18]).strip()
        return first[:200] if first else source

    def _build_bm25(self) -> None:
        if BM25Okapi is None:
            raise EngineInitError("Не установлена библиотека rank-bm25.")
        self.tokenized_corpus = [self._tokenize(self._searchable_text(c)) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _retrieve(self, query: str, top_k: int) -> List[Chunk]:
        if self.bm25 is None:
            raise EngineInitError("BM25 не инициализирован.")
        q_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked: List[Chunk] = []
        for idx, score in enumerate(scores):
            if score <= 0:
                continue
            c = self._copy_chunk(self.chunks[idx])
            c.score = float(score) * self._overlap_boost(q_tokens, self.tokenized_corpus[idx])
            ranked.append(c)
        ranked.sort(key=lambda x: x.score, reverse=True)
        ranked = self._dedup(ranked)
        return ranked[:top_k]

    def _build_answer(self, query: str, chunks: Sequence[Chunk]) -> str:
        if not chunks:
            return "Краткий ответ. По найденным фрагментам не удалось собрать достаточный контекст для ответа."
        if self.use_ollama:
            packed = self._pack_with_ollama(query, chunks)
            if packed:
                return packed
        lines = ["Краткий ответ.", "Ответ подготовлен только по найденным фрагментам.", "", "Основные положения."]
        for i, chunk in enumerate(chunks[:3], 1):
            lines.append(f"{i}. {self._first_sentence(chunk.text)}")
        lines.extend(["", "Источники:"])
        for i, chunk in enumerate(chunks[:3], 1):
            lines.append(f"[{i}] {self._best_header(chunk)}.")
        return "\n".join(lines)

    def _pack_with_ollama(self, query: str, chunks: Sequence[Chunk]) -> str:
        blocks = []
        for i, c in enumerate(chunks[:3], 1):
            blocks.append(f"[{i}] {self._best_header(c)}\n{c.text.strip()}")
        prompt = (
            "Собери очень короткий юридический ответ только по приведенным фрагментам. Не додумывай. "
            "Структура: Краткий ответ. Основные положения. 1. ... 2. ... Источники: [1], [2].\n\n"
            f"Вопрос: {query}\n\nФрагменты:\n" + "\n\n".join(blocks)
        )
        try:
            proc = subprocess.run(["ollama", "run", self.ollama_model], input=prompt, text=True, capture_output=True, timeout=60)
        except Exception:
            return ""
        if proc.returncode != 0:
            return ""
        return (proc.stdout or "").strip()

    def _best_header(self, chunk: Chunk) -> str:
        if chunk.law_name and chunk.article_number:
            return f"{chunk.law_name}, статья {chunk.article_number}"
        if chunk.law_name and chunk.article_heading:
            return f"{chunk.law_name}, {chunk.article_heading}"
        return chunk.title or chunk.source

    def _source_dict(self, chunk: Chunk, n: int) -> Dict[str, Any]:
        header = self._best_header(chunk)
        return {
            "n": n,
            "title": header,
            "source": header,
            "source_file": chunk.source,
            "file": chunk.source,
            "article_number": chunk.article_number,
            "article_heading": chunk.article_heading,
            "chunk_id": chunk.chunk_id,
            "preview": self._preview(chunk.text),
            "full_text": chunk.text,
            "score": round(chunk.score, 6),
        }

    def _chunk_to_dict(self, chunk: Chunk) -> Dict[str, Any]:
        return {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "title": chunk.title,
            "law_name": chunk.law_name,
            "article_number": chunk.article_number,
            "article_heading": chunk.article_heading,
            "score": round(chunk.score, 6),
            "text": chunk.text,
        }

    def _searchable_text(self, chunk: Chunk) -> str:
        return " ".join(x for x in [chunk.law_name, chunk.title, chunk.article_number, chunk.article_heading, chunk.source, chunk.text] if x)

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower().replace("ё", "е")
        toks = re.findall(r"[а-яa-z0-9\-]+", text)
        return [t for t in toks if len(t) > 1 and t not in STOPWORDS]

    def _overlap_boost(self, q_tokens: Sequence[str], d_tokens: Sequence[str]) -> float:
        if not q_tokens or not d_tokens:
            return 1.0
        q = Counter(q_tokens)
        d = Counter(d_tokens)
        overlap = sum(min(q[t], d[t]) for t in q)
        ratio = overlap / max(len(set(q_tokens)), 1)
        return 1.0 + min(ratio * 0.2, 0.2)

    def _dedup(self, chunks: Sequence[Chunk]) -> List[Chunk]:
        seen = set()
        out: List[Chunk] = []
        for c in chunks:
            key = re.sub(r"\s+", " ", c.text[:280].lower()).strip()
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
        return out

    def _copy_chunk(self, chunk: Chunk) -> Chunk:
        return Chunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            source=chunk.source,
            title=chunk.title,
            article_number=chunk.article_number,
            article_heading=chunk.article_heading,
            law_name=chunk.law_name,
            score=chunk.score,
            metadata=dict(chunk.metadata),
        )

    def _first_sentence(self, text: str) -> str:
        clean = " ".join((text or "").split())
        parts = re.split(r"(?<=[.!?])\s+", clean)
        sent = parts[0].strip() if parts and parts[0].strip() else clean[:420].strip()
        if len(sent) > 420:
            sent = sent[:417].rstrip() + "..."
        return sent

    def _preview(self, text: str, limit: int = 320) -> str:
        clean = " ".join((text or "").split())
        return clean if len(clean) <= limit else clean[:limit].rstrip() + "..."

    def _quick_answer(self, answer: str) -> str:
        lines = [x.strip() for x in answer.splitlines() if x.strip()]
        return lines[0][:280] if lines else ""
