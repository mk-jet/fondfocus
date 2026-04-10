from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


BASE_DIR = Path("/Users/mk/PycharmProjects/VKR")

INPUT_DIR = BASE_DIR / "new_docs"
PREPARED_DIR = BASE_DIR / "prepared_laws"

RAW_UTF8_DIR = PREPARED_DIR / "raw_utf8"
CHUNKS_DIR = PREPARED_DIR / "chunks_txt"
DATASET_PATH = PREPARED_DIR / "dataset.jsonl"
REGISTRY_PATH = PREPARED_DIR / "registry.json"
CLASSIFICATION_CACHE_PATH = PREPARED_DIR / "classification_cache.json"

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:7b-instruct"

TARGET_LEN = 1200
MAX_LEN = 1800
MIN_LEN = 220
OVERLAP_SENTENCES = 2

ALLOWED_NORM_TYPES = {
    "disclosure",
    "reporting",
    "valuation",
    "security_measures",
    "liability",
    "requirements",
    "amount",
    "conflict",
    "general",
}

ALLOWED_SUBJECT_TYPES = {
    "management_company",
    "physical_person",
    "legal_person",
    "operator",
    "appraiser",
    "registrar",
    "general",
}

ARTICLE_RE = re.compile(r"^\s*Статья\s+\d+(\.\d+)?", re.IGNORECASE)
POINT_RE = re.compile(r"^\s*(\d+(\.\d+)*[.)]|[а-я]\))\s+", re.IGNORECASE)

STRICT_OBLIGATION_PATTERNS = [
    r"\bобязан\b",
    r"\bобязана\b",
    r"\bобязаны\b",
    r"\bдолжен\b",
    r"\bдолжна\b",
    r"\bдолжны\b",
]

PROHIBITION_PATTERNS = [
    r"\bне вправе\b",
    r"\bне допускается\b",
    r"\bзапрещается\b",
]

DEADLINE_PATTERNS = [
    r"\bне позднее\b",
    r"\bв течение\b",
    r"\bсрок\b",
    r"\b\d+\s+(дней|дня|день|месяцев|месяца|месяц|лет|года|год)\b",
]

MONEY_PATTERNS = [
    r"\bруб",
    r"\bмлн\b",
    r"\bмиллион",
    r"\bне менее\b",
    r"\bразмер имущества\b",
    r"\bдоход\b",
    r"\bобъем сделок\b",
]


# =========================
# Общие утилиты
# =========================

def ensure_dirs() -> None:
    for path in [INPUT_DIR, RAW_UTF8_DIR, CHUNKS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)} сек"
    if seconds < 3600:
        return f"{int(seconds // 60)} мин {int(seconds % 60)} сек"
    return f"{int(seconds // 3600)} ч {int((seconds % 3600) // 60)} мин"


def print_progress(current: int, total: int, start_time: float, prefix: str = "") -> None:
    elapsed = time.time() - start_time
    rate = current / elapsed if elapsed > 0 else 0.0
    remaining = (total - current) / rate if rate > 0 else 0.0

    print(
        f"{prefix}{current}/{total} | "
        f"прошло: {format_time(elapsed)} | "
        f"осталось: ~{format_time(remaining)}"
    )


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def read_text_file(path: Path) -> Tuple[str, str]:
    raw = path.read_bytes()

    try:
        return normalize_text(raw.decode("mac_cyrillic")), "mac_cyrillic"
    except Exception:
        pass

    for encoding in ["utf-8", "cp1251"]:
        try:
            return normalize_text(raw.decode(encoding)), encoding
        except Exception:
            continue

    return normalize_text(raw.decode("utf-8", errors="replace")), "fallback"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_json_file(path: Path, default):
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json_file(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_dataset_rows() -> List[Dict]:
    if not DATASET_PATH.exists():
        return []

    rows: List[Dict] = []
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_dataset_rows(rows: List[Dict]) -> None:
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# =========================
# Разбиение на чанки
# =========================

def split_articles(text: str) -> List[str]:
    lines = text.split("\n")
    articles: List[str] = []
    current: List[str] = []

    for line in lines:
        if ARTICLE_RE.match(line):
            if current:
                articles.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)

    if current:
        articles.append("\n".join(current).strip())

    return [article for article in articles if article.strip()]


def split_points(text: str) -> List[str]:
    lines = text.split("\n")
    blocks: List[str] = []
    current: List[str] = []

    for line in lines:
        if POINT_RE.match(line) and current:
            blocks.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)

    if current:
        blocks.append("\n".join(current).strip())

    return [block for block in blocks if block.strip()]


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?;])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def has_pattern(text: str, patterns: List[str]) -> bool:
    text_l = text.lower()
    return any(re.search(pattern, text_l) for pattern in patterns)


def is_important_short_legal_text(text: str) -> bool:
    text_l = text.lower()

    if has_pattern(text_l, STRICT_OBLIGATION_PATTERNS):
        return True
    if has_pattern(text_l, PROHIBITION_PATTERNS):
        return True
    if has_pattern(text_l, DEADLINE_PATTERNS):
        return True
    if has_pattern(text_l, MONEY_PATTERNS):
        return True
    if "ответственность" in text_l or "конфликт интересов" in text_l:
        return True

    return False


def build_overlap_prefix(previous_chunk: str, sentence_count: int = OVERLAP_SENTENCES) -> str:
    sentences = split_sentences(previous_chunk)
    if not sentences:
        return ""
    return " ".join(sentences[-sentence_count:]).strip()


def split_long_text(text: str, limit: int, with_overlap: bool = True) -> List[str]:
    if len(text) <= limit:
        return [text]

    sentences = split_sentences(text)
    if not sentences:
        return [text]

    chunks: List[str] = []
    current_sentences: List[str] = []

    for sentence in sentences:
        candidate = " ".join(current_sentences + [sentence]).strip()

        if len(candidate) <= limit:
            current_sentences.append(sentence)
        else:
            if current_sentences:
                chunk_text = " ".join(current_sentences).strip()
                chunks.append(chunk_text)

                if with_overlap:
                    overlap = build_overlap_prefix(chunk_text, OVERLAP_SENTENCES)
                    current_sentences = [overlap, sentence] if overlap else [sentence]
                    current_sentences = [x for x in current_sentences if x.strip()]
                else:
                    current_sentences = [sentence]
            else:
                chunks.append(sentence.strip())
                current_sentences = []

    if current_sentences:
        chunk_text = " ".join(current_sentences).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return [chunk for chunk in chunks if chunk.strip()]


def extract_article_number(text: str) -> Optional[int]:
    match = re.search(r"\bстатья\s+(\d+)(?:\.\d+)?\b", text.lower())
    if match:
        return int(match.group(1))
    return None


def extract_article_heading(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    for index, line in enumerate(lines):
        if re.match(r"^статья\s+\d+(?:\.\d+)?", line.lower()):
            if index + 1 < len(lines):
                next_line = lines[index + 1]
                if not re.match(r"^\d", next_line) and len(next_line) < 200:
                    return next_line
            return line

    return lines[0]


def cleanup_chunk_list(chunks: List[str]) -> List[str]:
    result: List[str] = []

    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue

        if len(chunk) >= MIN_LEN or is_important_short_legal_text(chunk):
            result.append(chunk)

    return result


def chunk_article(article_text: str) -> List[str]:
    article_heading_line = extract_article_heading(article_text)
    article_number = extract_article_number(article_text)

    header = ""
    if article_number is not None:
        header = f"Статья {article_number}"
        if article_heading_line and article_heading_line.lower() != header.lower():
            header = f"{header}\n\n{article_heading_line}"

    body = article_text
    if header:
        header_norm = header.replace("\n\n", "\n")
        if article_text.startswith(header_norm):
            body = article_text[len(header_norm):].strip()

    points = split_points(body)

    if len(points) <= 1:
        chunks = split_long_text(article_text, TARGET_LEN, with_overlap=True)
        return cleanup_chunk_list(chunks)

    chunks: List[str] = []
    current = ""

    for point in points:
        candidate = f"{current}\n\n{point}".strip() if current else point

        if len(candidate) <= TARGET_LEN:
            current = candidate
        else:
            if current:
                chunks.append(f"{header}\n\n{current}".strip())

                overlap_sentences = split_sentences(current)
                overlap_tail = " ".join(overlap_sentences[-OVERLAP_SENTENCES:]).strip() if overlap_sentences else ""
                current = f"{overlap_tail}\n\n{point}".strip() if overlap_tail else point
            else:
                chunks.append(f"{header}\n\n{point}".strip())
                current = ""

    if current:
        chunks.append(f"{header}\n\n{current}".strip())

    expanded_chunks: List[str] = []
    for chunk in chunks:
        if len(chunk) <= MAX_LEN:
            expanded_chunks.append(chunk)
        else:
            expanded_chunks.extend(split_long_text(chunk, MAX_LEN, with_overlap=True))

    return cleanup_chunk_list(expanded_chunks)


def smart_chunk(text: str) -> List[str]:
    articles = split_articles(text)

    if not articles:
        return cleanup_chunk_list(split_long_text(text, TARGET_LEN, with_overlap=True))

    chunks: List[str] = []

    for article in articles:
        if len(article) <= TARGET_LEN:
            chunks.append(article.strip())
        else:
            chunks.extend(chunk_article(article))

    return cleanup_chunk_list(chunks)


# =========================
# Классификация и metadata
# =========================

def detect_document_domain(source_file: str, text: str) -> str:
    source_l = source_file.lower()
    text_l = text.lower()

    if "152-fz" in source_l or "персональных данных" in text_l:
        return "personal_data"

    if "7060" in source_l or "квалифицированным инвестором" in text_l:
        return "qualified_investor"

    if "156-fz" in source_l or "паевой инвестиционный фонд" in text_l or "управляющая компания" in text_l:
        return "funds"

    if "39-fz" in source_l:
        return "securities_market"

    return "general"


def detect_subject_type_heuristic(text: str) -> str:
    text_l = text.lower()

    if "управляющая компания" in text_l:
        return "management_company"
    if "физическое лицо" in text_l or "физического лица" in text_l:
        return "physical_person"
    if "юридическое лицо" in text_l or "юридического лица" in text_l:
        return "legal_person"
    if "оператор" in text_l and "персональн" in text_l:
        return "operator"
    if "оценщик" in text_l or "оценщиками" in text_l:
        return "appraiser"
    if "лицо, осуществляющее ведение реестра" in text_l:
        return "registrar"

    return "general"


def detect_norm_type_heuristic(text: str, heading: str) -> str:
    combined = f"{heading.lower()} {text.lower()}"

    if any(x in combined for x in [
        "ответственность",
        "возмещает убытки",
        "несет ответственность",
        "реального ущерба",
    ]):
        return "liability"

    if any(x in combined for x in [
        "конфликт интересов",
        "предотвращению реализации конфликта",
        "конфликта интересов",
    ]):
        return "conflict"

    if any(x in combined for x in [
        "оценка активов",
        "оценщик",
        "стоимость активов",
        "оценка имущества",
    ]):
        return "valuation"

    if any(x in combined for x in [
        "раскрытие информации",
        "предоставлять информацию",
        "предоставляет информацию",
        "предоставляемая информация",
        "обязанность предоставлять",
        "подлежащая раскрытию",
        "сведения предоставляются",
        "информация предоставляется",
        "предоставляемых сведений",
    ]):
        return "disclosure"

    if any(x in combined for x in [
        "банк россии",
        "представляются",
        "представлять",
        "представлены",
        "уведомление",
        "отчет",
        "представление документов",
        "реестр",
        "направляет",
    ]):
        return "reporting"

    if any(x in combined for x in [
        "персональных данных",
        "меры по обеспечению безопасности",
        "организационные и технические меры",
    ]):
        return "security_measures"

    if any(x in combined for x in [
        "требования",
        "должен",
        "обязан",
        "условия",
        "правила доверительного управления",
        "договор доверительного управления",
        "существенные условия",
    ]):
        return "requirements"

    if any(x in combined for x in [
        "не менее",
        "руб",
        "миллион",
        "размер имущества",
        "доход",
        "объем сделок",
    ]):
        return "amount"

    return "general"


def ollama_available() -> bool:
    try:
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/tags",
            method="GET",
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


def classify_with_ollama(
    prompt: str,
    fallback: str,
    allowed_values: set[str],
) -> str:
    if not ollama_available():
        return fallback

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
        },
    }

    try:
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        with urllib.request.urlopen(request, timeout=90) as response:
            data = json.loads(response.read().decode("utf-8"))

        raw_answer = str(data.get("response", "")).strip().lower()
        answer = re.sub(r"[^a-z_]", "", raw_answer)

        if answer in allowed_values:
            return answer

        return fallback
    except Exception:
        return fallback


def build_cache_key(
    source_file: str,
    article_number: Optional[int],
    article_heading: str,
    classifier_type: str,
    chunk_hash: str,
) -> str:
    return f"{classifier_type}||{source_file}||{article_number}||{article_heading}||{chunk_hash}"


def classify_norm_type(
    source_file: str,
    article_number: Optional[int],
    article_heading: str,
    chunk_text: str,
    cache: Dict[str, str],
) -> str:
    chunk_hash = sha256_bytes(chunk_text.encode("utf-8"))
    key = build_cache_key(source_file, article_number, article_heading, "norm_type", chunk_hash)

    if key in cache and cache[key] in ALLOWED_NORM_TYPES:
        return cache[key]

    fallback = detect_norm_type_heuristic(chunk_text, article_heading)

    prompt = f"""
Ты классифицируешь фрагменты нормативных актов для юридического поиска.

Нужно выбрать РОВНО ОДИН тип нормы из списка:
- disclosure
- reporting
- valuation
- security_measures
- liability
- requirements
- amount
- conflict
- general

Правила:
- disclosure: раскрытие, предоставление, распространение информации и сведений
- reporting: представление документов, отчетности, уведомлений, сведений в Банк России или другой орган
- valuation: оценка активов, имущества, оценщика, стоимость активов
- security_measures: защита персональных данных, организационные и технические меры, безопасность информации
- liability: ответственность, убытки, возмещение, реальный ущерб
- requirements: требования, условия, состав правил, содержание договора, обязательные положения
- amount: суммы, пороги, не менее, размер имущества, доход, объем сделок
- conflict: конфликт интересов и меры по его предотвращению
- general: если ничего из этого не подходит

Ответь только одним словом из списка выше. Без пояснений.

Источник: {source_file}
Номер статьи: {article_number}
Заголовок: {article_heading}

Фрагмент:
{chunk_text[:2200]}
""".strip()

    result = classify_with_ollama(prompt, fallback, ALLOWED_NORM_TYPES)
    cache[key] = result
    return result


def classify_subject_type(
    source_file: str,
    article_number: Optional[int],
    article_heading: str,
    chunk_text: str,
    cache: Dict[str, str],
) -> str:
    chunk_hash = sha256_bytes(chunk_text.encode("utf-8"))
    key = build_cache_key(source_file, article_number, article_heading, "subject_type", chunk_hash)

    if key in cache and cache[key] in ALLOWED_SUBJECT_TYPES:
        return cache[key]

    fallback = detect_subject_type_heuristic(chunk_text)

    prompt = f"""
Ты классифицируешь фрагменты нормативных актов по основному субъекту нормы.

Нужно выбрать РОВНО ОДИН вариант из списка:
- management_company
- physical_person
- legal_person
- operator
- appraiser
- registrar
- general

Правила:
- management_company: управляющая компания инвестиционного фонда / ПИФ
- physical_person: физическое лицо, гражданин
- legal_person: юридическое лицо
- operator: оператор персональных данных
- appraiser: оценщик
- registrar: лицо, осуществляющее ведение реестра
- general: если главный субъект явно не выделяется

Ответь только одним словом из списка выше. Без пояснений.

Источник: {source_file}
Номер статьи: {article_number}
Заголовок: {article_heading}

Фрагмент:
{chunk_text[:2200]}
""".strip()

    result = classify_with_ollama(prompt, fallback, ALLOWED_SUBJECT_TYPES)
    cache[key] = result
    return result


def count_topic_markers(text: str) -> int:
    text_l = text.lower()
    groups = [
        ["обязан", "должен", "обязана", "обязаны"],
        ["не вправе", "не допускается", "запрещается"],
        ["банк россии", "уведом", "отчет"],
        ["персональных данных", "защита", "безопасност"],
        ["ответственность", "убытк", "реального ущерба"],
        ["конфликт интересов"],
        ["оценка активов", "оценщик", "стоимость активов"],
        ["не менее", "руб", "миллион", "доход"],
    ]

    count = 0
    for group in groups:
        if any(token in text_l for token in group):
            count += 1

    return count


def build_metadata(source_file: str, chunk_id: int, chunk_text: str, cache: Dict[str, str]) -> Dict:
    article_number = extract_article_number(chunk_text)
    article_heading = extract_article_heading(chunk_text)

    norm_type = classify_norm_type(
        source_file=source_file,
        article_number=article_number,
        article_heading=article_heading,
        chunk_text=chunk_text,
        cache=cache,
    )

    subject_type = classify_subject_type(
        source_file=source_file,
        article_number=article_number,
        article_heading=article_heading,
        chunk_text=chunk_text,
        cache=cache,
    )

    text_l = chunk_text.lower()

    has_strict_obligation = has_pattern(text_l, STRICT_OBLIGATION_PATTERNS)
    has_prohibition = has_pattern(text_l, PROHIBITION_PATTERNS)
    has_deadline = has_pattern(text_l, DEADLINE_PATTERNS)
    has_money = has_pattern(text_l, MONEY_PATTERNS)
    topic_marker_count = count_topic_markers(chunk_text)

    return {
        "source_file": source_file,
        "chunk_id": chunk_id,
        "len": len(chunk_text),
        "article_number": article_number,
        "article_heading": article_heading,
        "norm_type": norm_type,
        "subject_type": subject_type,
        "document_domain": detect_document_domain(source_file, chunk_text),
        "has_money": has_money,
        "has_bank_of_russia": "банк россии" in text_l,
        "has_personal_data": "персональн" in text_l,
        "has_conflict": "конфликт интересов" in text_l,
        "has_liability": "ответствен" in text_l or "реального ущерба" in text_l or "убытк" in text_l,
        "has_strict_obligation": has_strict_obligation,
        "has_prohibition": has_prohibition,
        "has_deadline": has_deadline,
        "is_multi_topic_chunk": topic_marker_count >= 3,
    }


# =========================
# Инкрементальное обновление
# =========================

def remove_file_artifacts(file_name: str) -> None:
    raw_file = RAW_UTF8_DIR / file_name
    if raw_file.exists():
        raw_file.unlink()

    chunk_dir = CHUNKS_DIR / Path(file_name).stem
    if chunk_dir.exists() and chunk_dir.is_dir():
        shutil.rmtree(chunk_dir)


def build_rows_for_file(file_path: Path, classification_cache: Dict[str, str]) -> Tuple[List[Dict], Dict]:
    text, encoding = read_text_file(file_path)
    utf8_path = RAW_UTF8_DIR / file_path.name
    utf8_path.write_text(text, encoding="utf-8")

    chunks = smart_chunk(text)

    chunk_dir = CHUNKS_DIR / file_path.stem
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []

    chunk_start = time.time()
    total_chunks = len(chunks)

    for chunk_id, chunk_text in enumerate(chunks):
        if total_chunks >= 20 and chunk_id > 0 and chunk_id % 20 == 0:
            print_progress(chunk_id, total_chunks, chunk_start, prefix="  чанки: ")

        metadata = build_metadata(
            source_file=file_path.name,
            chunk_id=chunk_id,
            chunk_text=chunk_text,
            cache=classification_cache,
        )

        chunk_file = chunk_dir / f"{chunk_id:04d}.txt"
        chunk_file.write_text(chunk_text, encoding="utf-8")

        rows.append({
            "id": f"{file_path.stem}_{chunk_id}",
            "source_file": file_path.name,
            "chunk_id": chunk_id,
            "text": chunk_text,
            "metadata": metadata,
        })

    registry_entry = {
        "hash": sha256_file(file_path),
        "chunks": len(chunks),
        "encoding": encoding,
        "updated_at": int(time.time()),
    }

    return rows, registry_entry


def update_corpus() -> None:
    ensure_dirs()

    registry = load_json_file(REGISTRY_PATH, {})
    dataset_rows = load_dataset_rows()
    classification_cache = load_json_file(CLASSIFICATION_CACHE_PATH, {})

    current_files = {path.name: path for path in sorted(INPUT_DIR.glob("*.txt"))}
    existing_files = set(registry.keys())

    new_files: List[str] = []
    changed_files: List[str] = []
    unchanged_files: List[str] = []
    deleted_files: List[str] = []

    for name, path in current_files.items():
        file_hash = sha256_file(path)

        if name not in registry:
            new_files.append(name)
        elif registry[name].get("hash") != file_hash:
            changed_files.append(name)
        else:
            unchanged_files.append(name)

    for name in existing_files:
        if name not in current_files:
            deleted_files.append(name)

    print("=" * 80)
    print(f"INPUT_DIR      = {INPUT_DIR}")
    print(f"RAW_UTF8_DIR   = {RAW_UTF8_DIR}")
    print(f"CHUNKS_DIR     = {CHUNKS_DIR}")
    print(f"DATASET_PATH   = {DATASET_PATH}")
    print(f"REGISTRY_PATH  = {REGISTRY_PATH}")
    print(f"CACHE_PATH     = {CLASSIFICATION_CACHE_PATH}")
    print("=" * 80)

    print(f"Новые файлы: {len(new_files)}")
    print(f"Измененные файлы: {len(changed_files)}")
    print(f"Удаленные файлы: {len(deleted_files)}")
    print(f"Без изменений: {len(unchanged_files)}")

    if new_files:
        print("  + " + ", ".join(new_files))
    if changed_files:
        print("  * " + ", ".join(changed_files))
    if deleted_files:
        print("  - " + ", ".join(deleted_files))

    files_to_rebuild = set(new_files + changed_files)
    files_to_remove = set(changed_files + deleted_files)

    if files_to_remove:
        print("\nУдаляю старые записи измененных и удаленных файлов...")
        dataset_rows = [
            row for row in dataset_rows
            if row["source_file"] not in files_to_remove
        ]

        for file_name in files_to_remove:
            remove_file_artifacts(file_name)
            if file_name in registry:
                del registry[file_name]

    files_for_processing = new_files + changed_files
    total_files = len(files_for_processing)
    start_time = time.time()

    if total_files:
        print("\nНачинаю обработку новых и измененных файлов...\n")

    for index, file_name in enumerate(files_for_processing, start=1):
        file_path = current_files[file_name]

        print("-" * 80)
        print(f"[{index}/{total_files}] Обрабатываю: {file_name}")

        file_start = time.time()
        rows, registry_entry = build_rows_for_file(file_path, classification_cache)

        dataset_rows.extend(rows)
        registry[file_name] = registry_entry

        elapsed = time.time() - file_start
        print(f"готово: чанков = {len(rows)} | время = {format_time(elapsed)}")
        print_progress(index, total_files, start_time, prefix="файлы: ")

    dataset_rows.sort(key=lambda row: (row["source_file"], row["chunk_id"]))

    save_dataset_rows(dataset_rows)
    save_json_file(REGISTRY_PATH, registry)
    save_json_file(CLASSIFICATION_CACHE_PATH, classification_cache)

    print("\n" + "=" * 80)
    print("Готово.")
    print(f"Всего чанков в dataset: {len(dataset_rows)}")
    print(f"Dataset сохранен: {DATASET_PATH}")
    print(f"Registry сохранен: {REGISTRY_PATH}")
    print(f"Кэш классификации сохранен: {CLASSIFICATION_CACHE_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    update_corpus()