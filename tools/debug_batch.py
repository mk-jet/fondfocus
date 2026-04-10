from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from config import DATASET_PATH, OLLAMA_MODEL, OLLAMA_URL, USE_LLM
from rag_engine import LocalRAGEngine


BASE_DIR = Path("/Users/mk/PycharmProjects/VKR")
DEFAULT_OUTPUT_DIR = BASE_DIR / "debug_runs"


DEFAULT_QUESTIONS: List[str] = [
    "Какие существенные условия должны быть включены в правила доверительного управления закрытым паевым инвестиционным фондом?",
    "Какие требования предъявляются к раскрытию информации управляющей компанией закрытого паевого инвестиционного фонда?",
    "Какие ограничения следует учитывать управляющей компании при совершении сделок с имуществом фонда?",
    "Какие нормы необходимо учитывать при оценке имущества, входящего в состав активов фонда?",
    "Какие документы и требования следует учитывать при государственной регистрации прав на объект недвижимости, входящий в состав активов фонда?",
]


def load_questions_from_txt(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл с вопросами: {path}")

    questions: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        q = line.strip()
        if q:
            questions.append(q)

    return questions


def build_engine() -> LocalRAGEngine:
    return LocalRAGEngine(
        dataset_path=str(DATASET_PATH),
        ollama_url=OLLAMA_URL,
        ollama_model=OLLAMA_MODEL,
        use_llm=USE_LLM,
    )


def short_text(text: str, limit: int = 300) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def summarize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    sources = result.get("sources", []) or []
    suggestions = result.get("suggestions", []) or []

    top_sources = []
    for src in sources[:3]:
        top_sources.append(
            {
                "title": src.get("title", ""),
                "source": src.get("source", ""),
                "file": src.get("source_file", ""),
                "article_number": src.get("article_number", ""),
                "chunk_id": src.get("chunk_id", ""),
                "score": src.get("score", ""),
                "preview": src.get("preview", ""),
            }
        )

    top_suggestions = []
    for sug in suggestions[:3]:
        top_suggestions.append(
            {
                "title": sug.get("title", ""),
                "source": sug.get("source", ""),
                "file": sug.get("source_file", ""),
                "article_number": sug.get("article_number", ""),
                "chunk_id": sug.get("chunk_id", ""),
                "preview": sug.get("preview", ""),
            }
        )

    return {
        "query": result.get("query", ""),
        "mode": result.get("mode", ""),
        "answer": result.get("answer", ""),
        "top_sources": top_sources,
        "top_suggestions": top_suggestions,
        "source_count": len(sources),
        "suggestion_count": len(suggestions),
    }


def run_questions(engine: LocalRAGEngine, questions: List[str], mode: str) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    for idx, question in enumerate(questions, start=1):
        print(f"\n[{idx}/{len(questions)}] {question}")
        result = engine.ask(question, mode=mode)
        summary = summarize_result(result)
        results.append(summary)

        print("Ответ:")
        print(short_text(summary["answer"], 400))

        if summary["top_sources"]:
            print("Топ-источники:")
            for i, src in enumerate(summary["top_sources"], start=1):
                score = src.get("score", "")
                title = src.get("title", "") or src.get("source", "")
                print(f"  {i}. {title} | score={score}")
        else:
            print("Источники не найдены.")

    return results


def save_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_markdown_report(
    questions: List[str],
    results: List[Dict[str, Any]],
    mode: str,
    questions_file: str | None,
) -> str:
    lines: List[str] = []

    lines.append("# Отладочный прогон RAG")
    lines.append("")
    lines.append(f"- Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- Режим: {mode}")
    lines.append(f"- Вопросов: {len(questions)}")
    lines.append(f"- Источник вопросов: {questions_file or 'встроенный список'}")
    lines.append("")

    for idx, result in enumerate(results, start=1):
        lines.append(f"## Вопрос {idx}")
        lines.append("")
        lines.append("**Текст вопроса**")
        lines.append("")
        lines.append(result["query"])
        lines.append("")
        lines.append("**Ответ системы**")
        lines.append("")
        lines.append(result["answer"] or "Нет ответа.")
        lines.append("")

        lines.append("**Источники**")
        lines.append("")
        if result["top_sources"]:
            for i, src in enumerate(result["top_sources"], start=1):
                title = src.get("title", "") or src.get("source", "")
                file_name = src.get("file", "")
                chunk_id = src.get("chunk_id", "")
                score = src.get("score", "")
                article = src.get("article_number", "")
                preview = src.get("preview", "")

                lines.append(f"{i}. {title}")
                lines.append(f"   - файл: {file_name}")
                lines.append(f"   - статья: {article}")
                lines.append(f"   - чанк: {chunk_id}")
                lines.append(f"   - score: {score}")
                if preview:
                    lines.append(f"   - фрагмент: {preview}")
        else:
            lines.append("Источники не найдены.")
        lines.append("")

        lines.append("**Что еще стоит посмотреть**")
        lines.append("")
        if result["top_suggestions"]:
            for i, sug in enumerate(result["top_suggestions"], start=1):
                title = sug.get("title", "") or sug.get("source", "")
                file_name = sug.get("file", "")
                chunk_id = sug.get("chunk_id", "")
                article = sug.get("article_number", "")
                preview = sug.get("preview", "")

                lines.append(f"{i}. {title}")
                lines.append(f"   - файл: {file_name}")
                lines.append(f"   - статья: {article}")
                lines.append(f"   - чанк: {chunk_id}")
                if preview:
                    lines.append(f"   - фрагмент: {preview}")
        else:
            lines.append("Нет дополнительных рекомендаций.")
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Пакетный прогон вопросов через текущий LocalRAGEngine"
    )
    parser.add_argument(
        "--questions",
        type=str,
        default="",
        help="Путь к txt-файлу, где по одному вопросу на строку",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=["full", "quick"],
        help="Режим ответа",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Папка для сохранения результатов",
    )

    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    questions_file = args.questions.strip() or None
    if questions_file:
        questions = load_questions_from_txt(Path(questions_file))
    else:
        questions = DEFAULT_QUESTIONS

    if not questions:
        raise ValueError("Список вопросов пуст.")

    print("Загружаю LocalRAGEngine...")
    engine = build_engine()
    print("Готово.")

    results = run_questions(engine, questions, mode=args.mode)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = outdir / f"debug_run_{stamp}.json"
    md_path = outdir / f"debug_run_{stamp}.md"

    payload = {
        "created_at": datetime.now().isoformat(),
        "mode": args.mode,
        "questions_file": questions_file,
        "questions_count": len(questions),
        "results": results,
    }

    save_json(json_path, payload)

    md_report = build_markdown_report(
        questions=questions,
        results=results,
        mode=args.mode,
        questions_file=questions_file,
    )
    md_path.write_text(md_report, encoding="utf-8")

    print("\nГотово.")
    print(f"JSON: {json_path}")
    print(f"MD:   {md_path}")


if __name__ == "__main__":
    main()