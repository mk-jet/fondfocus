from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type


BASE_DIR = Path("/Users/mk/PycharmProjects/VKR")
OUTPUT_DIR = BASE_DIR / "debug_runs"
QUESTIONS_PATH = BASE_DIR / "questions.json"
LAST_SUMMARY_PATH = OUTPUT_DIR / "last_summary.json"
LAST_FULL_PATH = OUTPUT_DIR / "last_suite_full.json"

EXPECTED_HINTS = {
    "раскрыти": ["статья 53", "статья 51", "5609"],
    "оценк": ["статья 37", "федеральные стандарты оценки", "135"],
    "справедливой стоимости": ["мсфо-13", "федеральные стандарты оценки", "135"],
    "регистрац": ["218", "паевой инвестиционный фонд", "общей долевой собственности"],
    "общей долевой собственности": ["218", "владельцев инвестиционных паев"],
    "включени": ["статья 13", "статья 21", "статья 15", "5301"],
    "сдел": ["статья 40"],
    "ограничени": ["статья 40"],
    "персональн": ["152", "персональных данных"],
    "пдн": ["152", "персональных данных"],
    "информационной безопасности": ["149", "152", "187"],
    "защиты информации": ["149", "152", "187"],
}


def normalize(text: str) -> str:
    return " ".join((text or "").lower().replace("ё", "е").split())


def short_answer(text: str, limit: int = 260) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def short_text(text: str, limit: int = 600) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [safe_value(v) for v in value]
    return repr(value)


def load_questions_file(path: Path) -> List[Dict[str, str]]:
    raw = load_json(path)
    if not isinstance(raw, list):
        raise ValueError("questions.json должен содержать JSON-массив.")

    questions: List[Dict[str, str]] = []
    for idx, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Элемент #{idx} должен быть объектом.")
        query = str(item.get("query", "")).strip()
        if not query:
            raise ValueError(f"У элемента #{idx} отсутствует поле query.")
        category = str(item.get("category", "general")).strip() or "general"
        qid = str(item.get("id", f"q{idx:03d}")).strip() or f"q{idx:03d}"
        questions.append({"id": qid, "category": category, "query": query})

    if not questions:
        raise ValueError("В questions.json нет вопросов.")
    return questions


def choose_expected_hints(question: str) -> List[str]:
    q = normalize(question)
    result: List[str] = []
    for trigger, hints in EXPECTED_HINTS.items():
        if trigger in q:
            result.extend(hints)

    out: List[str] = []
    seen = set()
    for item in result:
        key = normalize(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def source_blob(src: Dict[str, Any]) -> str:
    parts = [
        src.get("title", ""),
        src.get("source", ""),
        src.get("file", ""),
        str(src.get("article_number", "")),
        src.get("preview", ""),
    ]
    return normalize(" ".join(parts))


def normalize_source(src: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": src.get("title", "") or src.get("source", ""),
        "source": src.get("source", ""),
        "file": src.get("source_file", src.get("file", "")),
        "article_number": src.get("article_number", ""),
        "article_heading": src.get("article_heading", ""),
        "chunk_id": src.get("chunk_id", ""),
        "score": src.get("score", ""),
        "preview": src.get("preview", ""),
        "full_text": src.get("full_text", ""),
    }


def summarize_result(raw_result: Dict[str, Any]) -> Dict[str, Any]:
    sources = raw_result.get("sources", []) or []
    suggestions = raw_result.get("suggestions", []) or []
    answer = raw_result.get("answer", "") or ""
    top_sources = [normalize_source(src) for src in sources[:5]]
    top_suggestions = [normalize_source(src) for src in suggestions[:5]]

    return {
        "query": raw_result.get("query", ""),
        "mode": raw_result.get("mode", ""),
        "answer": answer,
        "answer_length": len(answer),
        "answer_paragraphs": len([p for p in answer.split("\n") if p.strip()]),
        "top_sources": top_sources,
        "top_suggestions": top_suggestions,
        "source_count": len(sources),
        "suggestion_count": len(suggestions),
    }


def analyze_result(question: str, result: Dict[str, Any]) -> Dict[str, Any]:
    answer = result.get("answer", "") or ""
    sources = result.get("top_sources", []) or []
    q_norm = normalize(question)
    a_norm = normalize(answer)

    flags: List[str] = []
    score = 0

    if answer.strip():
        score += 1
    else:
        flags.append("пустой ответ")

    if len(sources) >= 1:
        score += 1
    else:
        flags.append("нет источников")

    if len(sources) >= 3:
        score += 1

    if "ниже приведены только те выводы" in a_norm or "по найденным фрагментам наиболее релевантными являются" in a_norm:
        flags.append("ответ похож на шаблонный резервный режим")
    else:
        score += 1

    if len(answer) > 1600:
        flags.append("ответ слишком длинный")

    long_titles = sum(1 for src in sources[:3] if len(src.get("title", "") or "") > 160)
    if long_titles:
        flags.append(f"слишком длинные заголовки в top-3: {long_titles}")

    expected_hints = choose_expected_hints(question)
    matched = 0
    if expected_hints:
        blobs = [source_blob(src) for src in sources[:3]]
        for hint in expected_hints:
            hint_norm = normalize(hint)
            if any(hint_norm in blob for blob in blobs):
                matched += 1
        if matched == 0:
            flags.append("ожидаемые релевантные источники не попали в top-3")
        else:
            score += 1
        if matched >= 2:
            score += 1

    top3_blob = " ".join(source_blob(src) for src in sources[:3])
    if "квалифицированным инвестором" in a_norm and "раскрыти" in q_norm:
        flags.append("ответ ушел в частный случай про квалифицированного инвестора")
    if ("пдн" in q_norm or "персональн" in q_norm) and "152" not in top3_blob:
        flags.append("в top-3 не видно 152-ФЗ")
    if ("информационной безопасности" in q_norm or "защиты информации" in q_norm) and not any(key in top3_blob for key in ["149", "152", "187"]):
        flags.append("в top-3 не видно профильных ИБ-актов")

    return {
        "score": score,
        "flags": flags,
        "expected_hints": expected_hints,
        "matched_expected_hints": matched,
    }


def collect_source_metrics(raw_result: Dict[str, Any]) -> Dict[str, Any]:
    sources = [normalize_source(src) for src in (raw_result.get("sources", []) or [])]
    suggestions = [normalize_source(src) for src in (raw_result.get("suggestions", []) or [])]
    source_files = [src.get("file", "") for src in sources if src.get("file")]
    suggestion_files = [src.get("file", "") for src in suggestions if src.get("file")]
    unique_files = sorted(set(source_files))
    unique_suggestion_files = sorted(set(suggestion_files))

    article_keys = []
    for src in sources:
        file_name = src.get("file", "")
        article_number = str(src.get("article_number", "") or "")
        if file_name or article_number:
            article_keys.append(f"{file_name}::{article_number}")

    title_lengths_top3 = [len((src.get("title", "") or "")) for src in sources[:3]]
    return {
        "unique_source_files": unique_files,
        "unique_source_file_count": len(unique_files),
        "unique_suggestion_files": unique_suggestion_files,
        "unique_suggestion_file_count": len(unique_suggestion_files),
        "source_article_keys": sorted(set(article_keys)),
        "source_count": len(sources),
        "suggestion_count": len(suggestions),
        "title_lengths_top3": title_lengths_top3,
    }


def extract_debug_payload(raw_result: Dict[str, Any]) -> Dict[str, Any]:
    known_keys = {"answer", "sources", "suggestions", "query", "mode"}
    extra = {k: safe_value(v) for k, v in raw_result.items() if k not in known_keys}
    if "debug" in raw_result and isinstance(raw_result["debug"], dict):
        return safe_value(raw_result["debug"])
    return extra


def load_engine_class(engine_spec: str, class_name: str) -> Tuple[Type[Any], str]:
    spec = engine_spec.strip()
    path = Path(spec)
    if path.suffix == ".py" or path.exists():
        if not path.exists():
            raise FileNotFoundError(f"Не найден файл движка: {path}")
        module_name = f"engine_module_{path.stem}_{abs(hash(path.resolve()))}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"Не удалось загрузить модуль из файла: {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)
        engine_cls = getattr(module, class_name, None)
        if engine_cls is None:
            raise AttributeError(f"В файле {path} нет класса {class_name}")
        return engine_cls, str(path)

    module = importlib.import_module(spec)
    engine_cls = getattr(module, class_name, None)
    if engine_cls is None:
        raise AttributeError(f"В модуле {spec} нет класса {class_name}")
    return engine_cls, spec


def build_engine(args: argparse.Namespace) -> Any:
    # config imported lazily from project environment
    from config import DATASET_PATH, OLLAMA_MODEL, OLLAMA_URL, USE_LLM

    engine_cls, engine_origin = load_engine_class(args.engine, args.engine_class)
    print(f"Использую движок: {engine_origin}::{args.engine_class}")

    kwargs: Dict[str, Any] = {
        "dataset_path": str(DATASET_PATH),
        "ollama_url": OLLAMA_URL,
        "ollama_model": OLLAMA_MODEL,
        "use_llm": USE_LLM,
    }
    # allow light overrides without breaking old usage
    if args.dataset_path:
        kwargs["dataset_path"] = args.dataset_path
    if args.ollama_url:
        kwargs["ollama_url"] = args.ollama_url
    if args.ollama_model:
        kwargs["ollama_model"] = args.ollama_model
    if args.use_llm is not None:
        kwargs["use_llm"] = args.use_llm

    engine = engine_cls(**kwargs)
    setattr(engine, "_suite_engine_origin", engine_origin)
    return engine


def call_engine(engine: Any, query: str, mode: str) -> Dict[str, Any]:
    result = engine.ask(query, mode=mode)
    if not isinstance(result, dict):
        raise TypeError("engine.ask(...) должен возвращать dict")
    return result


def run_questions(engine: Any, questions: List[Dict[str, str]], mode: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    print(f"\nВсего вопросов: {len(questions)}")
    for idx, item in enumerate(questions, start=1):
        print(f"[{idx}/{len(questions)}] ({item['category']}) {item['query']}")
        started = time.perf_counter()
        raw_result = call_engine(engine, item["query"], mode=mode)
        elapsed = round(time.perf_counter() - started, 3)

        summary = summarize_result(raw_result)
        analysis = analyze_result(item["query"], summary)
        source_metrics = collect_source_metrics(raw_result)
        debug_payload = extract_debug_payload(raw_result)

        entry = {
            "id": item["id"],
            "category": item["category"],
            "query": item["query"],
            "timing": {"total_seconds": elapsed},
            "result": summary,
            "analysis": analysis,
            "source_metrics": source_metrics,
            "debug": debug_payload,
            "raw_result": safe_value(raw_result),
        }
        results.append(entry)

        print(f"  score: {analysis['score']}")
        print(f"  time:  {elapsed:.3f}s")
        if analysis["flags"]:
            for flag in analysis["flags"]:
                print(f"   - {flag}")
        top_sources = summary.get("top_sources", [])
        if top_sources:
            print("  top-3:")
            for i, src in enumerate(top_sources[:3], start=1):
                title = src.get("title", "") or src.get("source", "")
                print(f"   {i}. {title}")
    return results


def calc_summary(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(entries)
    if total == 0:
        return {"count": 0, "avg_score": 0.0, "with_flags": 0, "without_flags": 0, "avg_answer_length": 0.0, "avg_time_seconds": 0.0}
    scores = [entry["analysis"]["score"] for entry in entries]
    with_flags = sum(1 for entry in entries if entry["analysis"]["flags"])
    answer_lengths = [entry["result"].get("answer_length", 0) for entry in entries]
    times = [entry["timing"].get("total_seconds", 0.0) for entry in entries]
    return {
        "count": total,
        "avg_score": round(sum(scores) / total, 2),
        "with_flags": with_flags,
        "without_flags": total - with_flags,
        "avg_answer_length": round(sum(answer_lengths) / total, 1),
        "avg_time_seconds": round(sum(times) / total, 3),
    }


def calc_category_summary(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        groups[entry["category"]].append(entry)
    return {category: calc_summary(cat_entries) for category, cat_entries in groups.items()}


def build_summary(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"overall": calc_summary(entries), "by_category": calc_category_summary(entries)}


def build_short_report(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for entry in entries:
        result = entry["result"]
        analysis = entry["analysis"]
        source_metrics = entry["source_metrics"]
        out.append({
            "id": entry["id"],
            "category": entry["category"],
            "query": entry["query"],
            "score": analysis["score"],
            "flags": analysis["flags"],
            "time_seconds": entry["timing"]["total_seconds"],
            "answer_length": result.get("answer_length", 0),
            "answer_short": short_answer(result.get("answer", "")),
            "unique_source_files": source_metrics.get("unique_source_files", []),
            "top3": [
                {
                    "title": src.get("title", "") or src.get("source", ""),
                    "file": src.get("file", ""),
                    "article_number": src.get("article_number", ""),
                    "score": src.get("score", ""),
                }
                for src in result.get("top_sources", [])[:3]
            ],
        })
    return out


def build_full_report(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for entry in entries:
        result = entry["result"]
        out.append({
            "id": entry["id"],
            "category": entry["category"],
            "query": entry["query"],
            "timing": entry["timing"],
            "analysis": entry["analysis"],
            "source_metrics": entry["source_metrics"],
            "answer": result.get("answer", ""),
            "answer_short": short_answer(result.get("answer", "")),
            "answer_preview": short_text(result.get("answer", ""), limit=1200),
            "answer_length": result.get("answer_length", 0),
            "answer_paragraphs": result.get("answer_paragraphs", 0),
            "top_sources": result.get("top_sources", []),
            "top_suggestions": result.get("top_suggestions", []),
            "debug": entry.get("debug", {}),
            "raw_result": entry.get("raw_result", {}),
        })
    return out


def build_worst(entries: List[Dict[str, Any]], n: int = 10) -> List[Dict[str, Any]]:
    ordered = sorted(entries, key=lambda x: (x["analysis"]["score"], -len(x["analysis"]["flags"])))
    return [{
        "id": entry["id"],
        "category": entry["category"],
        "query": entry["query"],
        "score": entry["analysis"]["score"],
        "flags": entry["analysis"]["flags"],
        "answer_length": entry["result"].get("answer_length", 0),
        "time_seconds": entry["timing"].get("total_seconds", 0.0),
    } for entry in ordered[:n]]


def load_previous_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return load_json(path)


def compare_summaries(current: Dict[str, Any], previous_payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not previous_payload:
        return None
    previous = previous_payload.get("summary", previous_payload)
    result: Dict[str, Any] = {"overall": {}, "by_category": {}}
    cur_overall = current.get("overall", {})
    prev_overall = previous.get("overall", {})
    result["overall"] = {
        "avg_score_delta": round(cur_overall.get("avg_score", 0) - prev_overall.get("avg_score", 0), 2),
        "with_flags_delta": cur_overall.get("with_flags", 0) - prev_overall.get("with_flags", 0),
        "avg_answer_length_delta": round(cur_overall.get("avg_answer_length", 0) - prev_overall.get("avg_answer_length", 0), 1),
        "avg_time_seconds_delta": round(cur_overall.get("avg_time_seconds", 0) - prev_overall.get("avg_time_seconds", 0), 3),
    }
    cur_by_cat = current.get("by_category", {})
    prev_by_cat = previous.get("by_category", {})
    for key, cur_vals in cur_by_cat.items():
        prev_vals = prev_by_cat.get(key, {})
        result["by_category"][key] = {
            "avg_score_delta": round(cur_vals.get("avg_score", 0) - prev_vals.get("avg_score", 0), 2),
            "with_flags_delta": cur_vals.get("with_flags", 0) - prev_vals.get("with_flags", 0),
            "avg_answer_length_delta": round(cur_vals.get("avg_answer_length", 0) - prev_vals.get("avg_answer_length", 0), 1),
            "avg_time_seconds_delta": round(cur_vals.get("avg_time_seconds", 0) - prev_vals.get("avg_time_seconds", 0), 3),
        }
    return result


def _top3_signature(item: Dict[str, Any]) -> List[str]:
    return [f"{src.get('file', '')}::{src.get('article_number', '')}::{src.get('title', '')}" for src in item.get("top_sources", [])[:3]]


def compare_full_reports(current_payload: Dict[str, Any], previous_payload: Optional[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    if not previous_payload:
        return None
    current_items = {item["id"]: item for item in current_payload.get("items", [])}
    previous_items = {item["id"]: item for item in previous_payload.get("items", [])}
    rows: List[Dict[str, Any]] = []
    for qid, cur in current_items.items():
        prev = previous_items.get(qid)
        if not prev:
            rows.append({"id": qid, "category": cur.get("category", ""), "query": cur.get("query", ""), "is_new": True})
            continue
        cur_files = set(cur.get("source_metrics", {}).get("unique_source_files", []))
        prev_files = set(prev.get("source_metrics", {}).get("unique_source_files", []))
        cur_top3 = _top3_signature(cur)
        prev_top3 = _top3_signature(prev)
        rows.append({
            "id": qid,
            "category": cur.get("category", ""),
            "query": cur.get("query", ""),
            "score_delta": cur.get("analysis", {}).get("score", 0) - prev.get("analysis", {}).get("score", 0),
            "flags_before": prev.get("analysis", {}).get("flags", []),
            "flags_after": cur.get("analysis", {}).get("flags", []),
            "answer_length_before": prev.get("answer_length", 0),
            "answer_length_after": cur.get("answer_length", 0),
            "answer_length_delta": cur.get("answer_length", 0) - prev.get("answer_length", 0),
            "time_seconds_before": prev.get("timing", {}).get("total_seconds", 0.0),
            "time_seconds_after": cur.get("timing", {}).get("total_seconds", 0.0),
            "time_seconds_delta": round(cur.get("timing", {}).get("total_seconds", 0.0) - prev.get("timing", {}).get("total_seconds", 0.0), 3),
            "top3_changed": cur_top3 != prev_top3,
            "top3_before": prev_top3,
            "top3_after": cur_top3,
            "source_files_added": sorted(cur_files - prev_files),
            "source_files_removed": sorted(prev_files - cur_files),
            "debug_keys_before": sorted((prev.get("debug") or {}).keys()) if isinstance(prev.get("debug"), dict) else [],
            "debug_keys_after": sorted((cur.get("debug") or {}).keys()) if isinstance(cur.get("debug"), dict) else [],
        })
    rows.sort(key=lambda x: (x.get("score_delta", 0), -abs(x.get("answer_length_delta", 0))))
    return rows


def choose_engine_for_pycharm() -> argparse.Namespace:
    print("Выберите движок для прогона:")
    print("  1. Текущий rag_engine.py")
    print("  2. Baseline rag_engine_baseline.py")
    while True:
        choice = input("Введите 1 или 2: ").strip()
        if choice in {"1", "2"}:
            break
        print("Нужно ввести только 1 или 2.")

    engine_path = "rag_engine" if choice == "1" else str(BASE_DIR / "rag_engine_baseline.py")
    engine_label = "main" if choice == "1" else "baseline"

    return argparse.Namespace(
        engine=engine_path,
        engine_class="LocalRAGEngine",
        engine_label=engine_label,
        questions=str(QUESTIONS_PATH),
        mode="full",
        dataset_path="",
        ollama_url="",
        ollama_model="",
        use_llm=None,
    )


def main() -> None:
    args = choose_engine_for_pycharm()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    questions_path = Path(args.questions)

    print(f"\nЧитаю вопросы из: {questions_path}")
    questions = load_questions_file(questions_path)

    print("Загружаю движок...")
    engine = build_engine(args)
    print("Готово.")

    results = run_questions(engine, questions, mode=args.mode)
    summary = build_summary(results)
    short_report = build_short_report(results)
    full_items = build_full_report(results)
    worst = build_worst(results, n=10)

    previous_summary = load_previous_json(LAST_SUMMARY_PATH)
    previous_full = load_previous_json(LAST_FULL_PATH)
    comparison = compare_summaries(summary, previous_summary)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    created_at = datetime.now().isoformat()
    engine_origin = getattr(engine, "_suite_engine_origin", args.engine)
    engine_label = args.engine_label

    summary_payload = {
        "created_at": created_at,
        "questions_file": str(questions_path),
        "engine": {
            "origin": str(engine_origin),
            "class_name": args.engine_class,
            "label": engine_label,
            "mode": args.mode,
        },
        "summary": summary,
        "worst": worst,
    }
    full_payload = {
        "created_at": created_at,
        "questions_file": str(questions_path),
        "engine": {
            "origin": str(engine_origin),
            "class_name": args.engine_class,
            "label": engine_label,
            "mode": args.mode,
        },
        "summary": summary,
        "items": full_items,
    }

    detailed_compare = compare_full_reports(full_payload, previous_full)

    label_suffix = f"_{engine_label}"
    summary_path = OUTPUT_DIR / f"suite_summary{label_suffix}_{stamp}.json"
    short_path = OUTPUT_DIR / f"suite_short{label_suffix}_{stamp}.json"
    full_path = OUTPUT_DIR / f"suite_full{label_suffix}_{stamp}.json"
    compare_path = OUTPUT_DIR / f"suite_compare{label_suffix}_{stamp}.json"
    compare_detailed_path = OUTPUT_DIR / f"suite_compare_full{label_suffix}_{stamp}.json"

    save_json(summary_path, summary_payload)
    save_json(short_path, short_report)
    save_json(full_path, full_payload)
    save_json(compare_path, comparison)
    save_json(compare_detailed_path, detailed_compare)
    save_json(LAST_SUMMARY_PATH, summary_payload)
    save_json(LAST_FULL_PATH, full_payload)

    print("\n=== ИТОГ ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if comparison:
        print("\n=== СРАВНЕНИЕ С ПРЕДЫДУЩИМ ПРОГОНОМ ===")
        print(json.dumps(comparison, ensure_ascii=False, indent=2))

    print("\nСохранено:")
    print(f"- {summary_path}")
    print(f"- {short_path}")
    print(f"- {full_path}")
    print(f"- {compare_path}")
    print(f"- {compare_detailed_path}")


if __name__ == "__main__":
    main()
