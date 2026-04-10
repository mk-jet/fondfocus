from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, List, Tuple


BASE_DIR = Path("/Users/mk/PycharmProjects/VKR")

LAW_LABELS_PATH = BASE_DIR / "law_labels.py"
NEW_DOCS_DIR = BASE_DIR / "new_docs"
RAW_UTF8_DIR = BASE_DIR / "prepared_laws" / "raw_utf8"

DICT_NAME = "LAW_LABELS"
PLACEHOLDER_PREFIX = "TODO: заполнить описание"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def extract_dict_source(module_text: str, dict_name: str = DICT_NAME) -> Tuple[str, int, int]:
    pattern = re.compile(rf"^{dict_name}\s*=\s*\{{", re.MULTILINE)
    match = pattern.search(module_text)
    if not match:
        raise ValueError(f"В файле не найден словарь {dict_name}")

    start = match.start()
    brace_start = module_text.find("{", match.start())
    if brace_start == -1:
        raise ValueError(f"Не удалось найти начало словаря {dict_name}")

    depth = 0
    end = -1
    for i in range(brace_start, len(module_text)):
        ch = module_text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end == -1:
        raise ValueError(f"Не удалось корректно определить конец словаря {dict_name}")

    dict_source = module_text[brace_start:end]
    return dict_source, brace_start, end


def load_law_labels(path: Path) -> Tuple[Dict[str, str], str, int, int]:
    module_text = read_text(path)
    dict_source, dict_start, dict_end = extract_dict_source(module_text, DICT_NAME)

    try:
        parsed = ast.literal_eval(dict_source)
    except Exception as exc:
        raise ValueError(f"Не удалось распарсить словарь {DICT_NAME}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"{DICT_NAME} должен быть словарем")

    normalized: Dict[str, str] = {}
    for k, v in parsed.items():
        normalized[str(k)] = str(v)

    return normalized, module_text, dict_start, dict_end


def collect_txt_files(directories: List[Path]) -> List[str]:
    files = set()

    for directory in directories:
        if not directory.exists() or not directory.is_dir():
            continue

        for path in directory.glob("*.txt"):
            files.add(path.name)

    return sorted(files, key=lambda x: x.lower())


def make_placeholder(filename: str) -> str:
    stem = filename.removesuffix(".txt")
    return f"{PLACEHOLDER_PREFIX}: {stem}"


def render_law_labels(labels: Dict[str, str]) -> str:
    lines = [f"{DICT_NAME} = {{"]

    for key in sorted(labels.keys(), key=lambda x: x.lower()):
        value = labels[key]
        key_repr = repr(key)
        value_repr = repr(value)
        lines.append(f"    {key_repr}: {value_repr},")

    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def build_updated_module(module_text: str, dict_start: int, dict_end: int, new_dict_block: str) -> str:
    return module_text[:dict_start] + new_dict_block + module_text[dict_end:]


def main() -> None:
    if not LAW_LABELS_PATH.exists():
        raise FileNotFoundError(f"Не найден файл: {LAW_LABELS_PATH}")

    labels, module_text, dict_start, dict_end = load_law_labels(LAW_LABELS_PATH)

    found_files = collect_txt_files([NEW_DOCS_DIR, RAW_UTF8_DIR])

    if not found_files:
        print("TXT-файлы не найдены ни в new_docs, ни в prepared_laws/raw_utf8")
        return

    existing_keys = set(labels.keys())
    missing = [name for name in found_files if name not in existing_keys]

    if not missing:
        print("Новых файлов для добавления в LAW_LABELS нет.")
        return

    print("Будут добавлены новые ключи:")
    for name in missing:
        print(f"  + {name}")

    for name in missing:
        labels[name] = make_placeholder(name)

    new_dict_block = render_law_labels(labels)
    updated_module = build_updated_module(module_text, dict_start, dict_end, new_dict_block)
    write_text(LAW_LABELS_PATH, updated_module)

    print("\nГотово.")
    print(f"Обновлен файл: {LAW_LABELS_PATH}")
    print("\nДобавлены заглушки:")
    for name in missing:
        print(f"  {name} -> {labels[name]}")
    print("\nТеперь открой law_labels.py и замени TODO-описания вручную.")


if __name__ == "__main__":
    main()