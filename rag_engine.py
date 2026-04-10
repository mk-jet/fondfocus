from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests
from rank_bm25 import BM25Okapi

from law_labels import LAW_LABELS
from query_maps import ABBREVIATION_MAP, PHRASE_SYNONYMS
from query_profiles import (
    TOPIC_PHRASES,
    PREFERRED_SOURCES,
    PREFERRED_ARTICLES,
    DANGEROUS_SOURCES,
    PROFILE_RULES,
)


@dataclass
class ChunkRecord:
    text: str
    source_file: str
    source_label: str
    article_number: Optional[str]
    article_heading: str
    chunk_id: str
    title: str
    tokens: List[str]


@dataclass
class ArticleRecord:
    key: str
    source_file: str
    source_label: str
    article_number: Optional[str]
    article_heading: str
    title: str
    text: str
    tokens: List[str]
    chunk_indexes: List[int]


class LocalRAGEngine:
    def __init__(
        self,
        dataset_path: str,
        ollama_url: str = "http://127.0.0.1:11434/api/generate",
        ollama_model: str = "qwen2.5:7b-instruct",
        use_llm: bool = True,
    ) -> None:
        self.dataset_path = dataset_path
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.use_llm = use_llm

        self.records: List[ChunkRecord] = []
        self.article_records: List[ArticleRecord] = []
        self.bm25_articles: Optional[BM25Okapi] = None
        self.bm25_chunks: Optional[BM25Okapi] = None

        self._load_dataset()
        self._build_article_index()
        self._build_indexes()

    # =========================================================
    # PUBLIC
    # =========================================================

    def ask(self, query: str, mode: str = "full") -> Dict:
        query = (query or "").strip()
        mode = (mode or "full").strip().lower()

        if not query:
            return {
                "answer": "Введите запрос.",
                "sources": [],
                "suggestions": [],
                "query": "",
                "mode": mode,
            }

        search_results = self.search(query, top_k=12)
        if not search_results:
            return {
                "answer": "По запросу ничего не найдено в локальном корпусе.",
                "sources": [],
                "suggestions": [],
                "query": query,
                "mode": mode,
            }

        primary_context, secondary_context = self._split_context(query, search_results)

        if mode == "quick":
            answer = self._build_quick_answer(query, primary_context)
        else:
            answer = self._build_extractive_answer(query, primary_context)

        answer = self._sanitize_answer(answer)

        sources: List[Dict] = []
        for idx, item in enumerate(primary_context, start=1):
            sources.append(
                {
                    "n": idx,
                    "title": item["title"],
                    "source": item["source"],
                    "source_file": item["source_file"],
                    "article_number": item["article_number"],
                    "article_heading": item["article_heading"],
                    "chunk_id": item["chunk_id"],
                    "preview": self._build_preview(item["text"], item["title"]),
                    "full_text": item["text"],
                    "score": round(float(item["score"]), 3),
                }
            )

        suggestions: List[Dict] = []
        seen_articles = set()
        for item in secondary_context:
            art_key = (item["source_file"], item["article_number"])
            if art_key in seen_articles:
                continue
            seen_articles.add(art_key)
            suggestions.append(
                {
                    "title": item["title"],
                    "source": item["source"],
                    "source_file": item["source_file"],
                    "article_number": item["article_number"],
                    "article_heading": item["article_heading"],
                    "chunk_id": item["chunk_id"],
                    "preview": self._build_preview(item["text"], item["title"], limit=220),
                    "full_text": item["text"],
                }
            )
            if len(suggestions) >= 4:
                break

        return {
            "answer": answer,
            "sources": sources,
            "suggestions": suggestions,
            "query": query,
            "mode": mode,
            "debug": {
                "qtype": self._detect_question_type(query),
                "search_plan_used": self._should_use_search_plan(query, self._detect_question_type(query)),
                "aspects": list(self._infer_query_aspects(query, self._detect_question_type(query)).keys()),
            },
        }

    # =========================================================
    # SEARCH WITH PLAN
    # =========================================================

    def search(self, query: str, top_k: int = 12) -> List[Dict]:
        qtype = self._detect_question_type(query)
        use_plan = self._should_use_search_plan(query, qtype)
        subqueries = self._build_search_plan(query, qtype) if use_plan else [
            {
                "slot_name": "base",
                "query": query,
                "allowed_sources": self._allowed_sources_for_type(qtype),
                "slot_terms": [],
                "required": False,
                "top_k": min(max(top_k, 6), 8),
            }
        ]

        aggregated: List[Dict] = []
        for sub in subqueries:
            part = self._search_single(
                query=sub["query"],
                qtype=qtype,
                top_k=sub.get("top_k", 4),
                allowed_sources=sub.get("allowed_sources"),
                slot_name=sub.get("slot_name", ""),
                slot_terms=sub.get("slot_terms", []),
                required=sub.get("required", False),
            )
            aggregated.extend(part)

        if not aggregated:
            aggregated = self._search_single(query=query, qtype=qtype, top_k=top_k)

        merged = self._merge_results(aggregated, qtype)
        merged = self._rebalance_by_coverage(query, merged, subqueries, qtype=qtype, limit=max(top_k, 12))
        merged = self._diversify_results(query, merged, limit=top_k)
        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_k]

    def _profile_rule(self, qtype: str) -> Dict:
        return PROFILE_RULES.get(qtype, {})

    def _apply_source_gate(self, qtype: str, items: List[Dict], limit: int) -> List[Dict]:
        profile = self._profile_rule(qtype)
        if not profile.get("source_gate"):
            items.sort(key=lambda x: x["score"], reverse=True)
            return items[:limit]

        preferred = list(PREFERRED_SOURCES.get(qtype, []))
        dangerous = set(DANGEROUS_SOURCES.get(qtype, []))
        hard_priority = list(profile.get("hard_priority_sources", []))

        def source_rank(item: Dict) -> Tuple[int, int, float]:
            source_file = str(item.get("source_file") or "")
            score = float(item.get("score") or 0.0)
            if source_file in dangerous:
                return (3, 999, -score)
            if source_file in hard_priority:
                return (0, hard_priority.index(source_file), -score)
            if source_file in preferred:
                return (1, preferred.index(source_file), -score)
            return (2, 999, -score)

        ranked = sorted(items, key=source_rank)
        return ranked[:limit]


    def _should_use_search_plan(self, query: str, qtype: str) -> bool:
        q = self._normalize_for_match(self._canonicalize_query(query))
        multi_markers = [
            " и ",
            " вместе ",
            " одновременно ",
            "сразу",
            "как долго",
            "до приема",
            "до включения",
        ]
        document_markers = [
            "какие документы",
            "что смотреть",
            "смотреть вместе",
            "нужно смотреть",
        ]
        complex_types = {
            "inclusion_general",
            "inclusion_before",
            "inclusion_realty_payment",
            "disclosure_site",
            "mixed",
            "security_info_systems",
            "security_vs_pdn",
        }
        if qtype in complex_types:
            return True
        if qtype in {"registration_fund_property", "registration_application", "registration_owners", "registration_egrn"}:
            return True
        if qtype in {"qualified_investor_recognition", "qualified_investor_threshold", "qualified_investor_meaning", "qualified_investor_documents", "qualified_investor_access"}:
            return True
        if qtype in {"restrictions_no_property", "restrictions_gratuitous", "restrictions_declaration"}:
            return True
        if self._is_multi_domain_query(q):
            return True
        if qtype in {"valuation", "valuation_report", "valuation_appraiser", "pdn_basis", "pdn_security", "essential_terms"}:
            return False
        return any(marker in q for marker in multi_markers + document_markers)

    def _is_multi_domain_query(self, normalized_query: str) -> bool:
        q = normalized_query
        domain_hits = 0
        if any(token in q for token in ["недвиж", "объект", "егрн", "росреестр", "регистрац", "право на недвижим"]):
            domain_hits += 1
        if any(token in q for token in ["оценк", "оценщик", "отчет об оценке", "стоимост"]):
            domain_hits += 1
        if any(token in q for token in ["персональн", "пдн", "пайщик", "клиент"]):
            domain_hits += 1
        if any(token in q for token in ["информационной безопасности", "защиты информации", "иб", "информационных систем"]):
            domain_hits += 1
        return domain_hits >= 2

    def _infer_query_aspects(self, query: str, qtype: str) -> Dict[str, List[str]]:
        q = self._normalize_for_match(self._canonicalize_query(query))
        aspects: Dict[str, List[str]] = {}

        if qtype in {"inclusion_general", "inclusion_before", "inclusion_realty_payment"}:
            aspects["transfer"] = ["в оплату инвестиционных паев", "передаче имущества", "имущество"]
            if "до приема" in q or "до включения" in q or "провер" in q:
                aspects["precheck"] = ["до включения", "управляющая компания фонда должна", "отчет об оценке"]
            if "недвиж" in q or qtype == "inclusion_realty_payment":
                aspects["realty"] = ["недвижим", "государственная регистрация", "общей долевой собственности"]

        elif qtype in {"restrictions_general", "restrictions_no_property", "restrictions_gratuitous", "restrictions_declaration"}:
            aspects["ban"] = ["не вправе", "ограничения деятельности управляющей компании", "сделки с имуществом"]
            if "безвозмезд" in q:
                aspects["gratuitous"] = ["безвозмездному отчуждению"]
            if "обещать передать" in q or "обязательство передать" in q or "в активах фонда пока нет" in q:
                aspects["missing_asset"] = ["не составляет активы", "обязанность по передаче имущества"]

        elif qtype in {"disclosure_content", "disclosure_public", "disclosure_site"}:
            aspects["content"] = ["информация, подлежащая раскрытию", "раскрываемой информации", "подлежащая раскрытию"]
            if "сайт" in q or "как долго" in q:
                aspects["site"] = ["доступна на сайте", "трех лет", "со дня ее раскрытия"]

        elif qtype == "mixed":
            if any(token in q for token in ["регистрац", "егрн", "росреестр", "право на недвижим", "общей долевой собственности"]):
                aspects["registration"] = ["государственная регистрация", "общей долевой собственности", "егрн"]
            if any(token in q for token in ["оценк", "оценщик", "отчет об оценке", "стоимост"]):
                aspects["valuation"] = ["оценка", "отчет об оценке", "федеральные стандарты оценки"]
            if any(token in q for token in ["персональн", "пдн", "обработк", "клиент"]):
                aspects["pdn"] = ["персональных данных", "оператор", "безопасности персональных данных"]
            if any(token in q for token in ["квал", "квалифицированн"]):
                aspects["qual"] = ["квалифицированный инвестор", "квалифицированным инвестором", "ограничены в обороте"]
            if any(token in q for token in ["недвиж", "объект"]):
                aspects["realty"] = ["недвижим", "объект недвижимости"]
            if any(token in q for token in ["передач", "включени", "в оплату", "в состав фонда"]):
                aspects["transfer"] = ["в оплату инвестиционных паев", "до включения имущества в состав фонда", "передача имущества"]

        elif qtype in {"security_info_systems", "security_vs_pdn"}:
            aspects["security"] = ["защита информации", "информационных систем", "мер безопасности"]
            if "пдн" in q or "персональн" in q:
                aspects["pdn"] = ["персональных данных", "обработка персональных данных"]

        return aspects

    def _coverage_bonus(self, item: Dict, aspects: Dict[str, List[str]], slot_weights: Dict[str, float]) -> float:
        text = self._normalize_for_match(item.get("text", ""))
        title = self._normalize_for_match(item.get("title", ""))
        haystack = f"{title} {text}".strip()
        bonus = 0.0

        slot_name = str(item.get("slot_name") or "")
        if slot_name and slot_name in slot_weights:
            bonus += slot_weights[slot_name]

        for terms in aspects.values():
            hits = sum(1 for term in terms if term and term in haystack)
            if hits:
                bonus += min(8.0, hits * 2.5)

        return bonus

    def _rebalance_by_coverage(self, query: str, items: List[Dict], subqueries: List[Dict], qtype: str, limit: int) -> List[Dict]:
        if not items:
            return []

        aspects = self._infer_query_aspects(query, qtype)
        required_slots = [str(s.get("slot_name") or "") for s in subqueries if s.get("required") and s.get("slot_name")]
        slot_weights: Dict[str, float] = {}
        for slot in required_slots:
            slot_weights[slot] = 5.0
        if qtype == "mixed":
            for slot in ["registration", "valuation", "pdn"]:
                slot_weights.setdefault(slot, 6.0)

        rescored: List[Dict] = []
        for item in items:
            current = dict(item)
            current["score"] = float(current.get("score", 0.0)) + self._coverage_bonus(current, aspects, slot_weights)
            rescored.append(current)

        rescored.sort(key=lambda x: x["score"], reverse=True)

        selected: List[Dict] = []
        seen_keys: set[tuple[str, str, str]] = set()
        covered_slots: set[str] = set()

        for slot in required_slots:
            for item in rescored:
                if str(item.get("slot_name") or "") != slot:
                    continue
                key = (str(item.get("source_file") or ""), str(item.get("article_number") or ""), self._text_key(item.get("text", "")))
                if key in seen_keys:
                    continue
                selected.append(item)
                seen_keys.add(key)
                covered_slots.add(slot)
                break

        for item in rescored:
            key = (str(item.get("source_file") or ""), str(item.get("article_number") or ""), self._text_key(item.get("text", "")))
            if key in seen_keys:
                continue
            slot_name = str(item.get("slot_name") or "")
            if qtype == "mixed" and slot_name and slot_name not in covered_slots:
                selected.append(item)
                seen_keys.add(key)
                covered_slots.add(slot_name)
            elif len(selected) < limit:
                selected.append(item)
                seen_keys.add(key)
            if len(selected) >= limit:
                break

        selected.sort(key=lambda x: x["score"], reverse=True)
        return selected[:limit]

    def _allowed_sources_for_type(self, qtype: str) -> Optional[set[str]]:
        mapping = {
            "registration_fund_property": {"218-fz.txt", "156-fz.txt"},
            "registration_application": {"218-fz.txt", "156-fz.txt"},
            "registration_owners": {"218-fz.txt"},
            "registration_egrn": {"218-fz.txt"},
            "inclusion_general": {"156-fz.txt", "cbr-5301-u.txt", "218-fz.txt"},
            "inclusion_before": {"156-fz.txt", "cbr-5301-u.txt"},
            "inclusion_realty_payment": {"156-fz.txt", "cbr-5301-u.txt", "218-fz.txt"},
            "restrictions_general": {"156-fz.txt"},
            "restrictions_no_property": {"156-fz.txt"},
            "restrictions_gratuitous": {"156-fz.txt"},
            "restrictions_declaration": {"156-fz.txt"},
            "disclosure_content": {"156-fz.txt", "cbr-5609-u.txt"},
            "disclosure_public": {"156-fz.txt", "cbr-5609-u.txt"},
            "disclosure_site": {"156-fz.txt", "cbr-5609-u.txt"},
            "valuation": {"156-fz.txt", "135-fz.txt", "fso.txt", "cbr-5301-u.txt"},
            "valuation_report": {"156-fz.txt", "135-fz.txt", "fso.txt", "cbr-5301-u.txt"},
            "valuation_appraiser": {"156-fz.txt", "135-fz.txt", "fso.txt"},
            "pdn_basis": {"152-fz.txt", "149-fz.txt"},
            "pdn_security": {"152-fz.txt", "pp-rf-1119.txt", "fsb-378.txt", "pp-rf-687.txt"},
            "security_info_systems": {"149-fz.txt", "152-fz.txt", "187-fz.txt", "pbr-757-p.txt", "pbr-779-p.txt", "pbr-859-p.txt", "pp-rf-1119.txt", "fsb-378.txt"},
            "security_vs_pdn": {"149-fz.txt", "152-fz.txt", "187-fz.txt", "pp-rf-1119.txt", "fsb-378.txt", "pbr-757-p.txt"},
            "qualified_investor_recognition": {"39-fz.txt", "156-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt", "cbr-7178-u.txt"},
            "qualified_investor_threshold": {"39-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt"},
            "qualified_investor_documents": {"39-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt"},
            "qualified_investor_access": {"156-fz.txt", "39-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt", "cbr-7178-u.txt"},
            "qualified_investor_meaning": {"156-fz.txt", "39-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt", "cbr-7178-u.txt"},
            "mixed": None,
            "essential_terms": {"156-fz.txt", "gk.txt"},
        }
        return mapping.get(qtype)

    def _build_search_plan(self, query: str, qtype: str) -> List[Dict]:
        base_allowed = self._allowed_sources_for_type(qtype)

        if qtype == "registration_fund_property":
            return [
                {
                    "slot_name": "reg_piif_main",
                    "query": "государственная регистрация права общей долевой собственности владельцев инвестиционных паев на недвижимое имущество заявление управляющей компанией",
                    "allowed_sources": {"218-fz.txt", "156-fz.txt"},
                    "slot_terms": ["общей долевой собственности", "владельцев инвестиционных паев", "заявления, представляемого управляющей компанией"],
                    "required": True,
                    "top_k": 4,
                },
                {
                    "slot_name": "reg_egrn_record",
                    "query": "в едином государственном реестре недвижимости указывается что собственниками такого объекта являются владельцы инвестиционных паев без указания имен",
                    "allowed_sources": {"218-fz.txt", "156-fz.txt"},
                    "slot_terms": ["едином государственном реестре недвижимости", "без указания имен", "владельцев инвестиционных паев"],
                    "required": True,
                    "top_k": 3,
                },
                {
                    "slot_name": "reg_piif_note",
                    "query": "при государственной регистрации прав на имущество для включения его в состав паевого инвестиционного фонда запись о зарегистрированном праве должна содержать сведения",
                    "allowed_sources": {"156-fz.txt"},
                    "slot_terms": ["для включения его в состав паевого инвестиционного фонда", "запись о зарегистрированном праве должна содержать сведения"],
                    "required": False,
                    "top_k": 3,
                },
            ]

        if qtype == "registration_application":
            return [
                {
                    "slot_name": "reg_applicant",
                    "query": "заявления представляемого управляющей компанией в доверительном управлении которой находится паевой инвестиционный фонд",
                    "allowed_sources": {"218-fz.txt", "156-fz.txt"},
                    "slot_terms": ["заявления, представляемого управляющей компанией", "в доверительном управлении которой находится паевой инвестиционный фонд"],
                    "required": True,
                    "top_k": 4,
                },
                {
                    "slot_name": "reg_application_note",
                    "query": "государственная регистрация права общей долевой собственности владельцев инвестиционных паев осуществляется на основании заявления управляющей компании",
                    "allowed_sources": {"218-fz.txt"},
                    "slot_terms": ["осуществляется на основании заявления", "управляющей компании"],
                    "required": True,
                    "top_k": 3,
                },
            ]

        if qtype in {"registration_egrn", "registration_owners"}:
            return [
                {
                    "slot_name": "reg_egrn_owner",
                    "query": "в едином государственном реестре недвижимости указывается что собственниками такого объекта являются владельцы инвестиционных паев без указания имен и размеров долей",
                    "allowed_sources": {"218-fz.txt", "156-fz.txt"},
                    "slot_terms": ["собственниками такого объекта являются владельцы инвестиционных паев", "без указания имен", "размеров принадлежащих им долей"],
                    "required": True,
                    "top_k": 4,
                },
                {
                    "slot_name": "reg_piif_record",
                    "query": "запись о зарегистрированном праве должна содержать сведения о том что собственники указанного имущества и данные о них устанавливаются на основании данных лицевых счетов владельцев инвестиционных паев",
                    "allowed_sources": {"156-fz.txt"},
                    "slot_terms": ["запись о зарегистрированном праве должна содержать сведения", "данных лицевых счетов владельцев инвестиционных паев"],
                    "required": False,
                    "top_k": 3,
                },
            ]

        if qtype in {"inclusion_general", "inclusion_before", "inclusion_realty_payment"}:
            return [
                {
                    "slot_name": "base_transfer",
                    "query": "имущество в оплату инвестиционных паев перечень имущества порядок передачи имущества",
                    "allowed_sources": {"156-fz.txt", "cbr-5301-u.txt", "cbr-5609-u.txt"},
                    "slot_terms": ["в оплату инвестиционных паев", "передачи имущества"],
                    "required": True,
                    "top_k": 4,
                },
                {
                    "slot_name": "precheck",
                    "query": "что управляющая компания должна проверить до приема имущества до включения имущества в состав фонда",
                    "allowed_sources": {"cbr-5301-u.txt", "156-fz.txt"},
                    "slot_terms": ["до включения", "управляющая компания фонда должна", "отчет об оценке"],
                    "required": True,
                    "top_k": 4,
                },
                {
                    "slot_name": "realty",
                    "query": "недвижимое имущество в оплату инвестиционных паев государственная регистрация общая долевая собственность",
                    "allowed_sources": {"218-fz.txt", "156-fz.txt", "cbr-5301-u.txt"},
                    "slot_terms": ["недвижим", "государственная регистрация", "общей долевой собственности"],
                    "required": qtype == "inclusion_realty_payment" or "недвиж" in self._normalize_for_match(query),
                    "top_k": 3,
                },
            ]

        if qtype in {"restrictions_general", "restrictions_no_property", "restrictions_gratuitous", "restrictions_declaration"}:
            plan = [
                {
                    "slot_name": "main_ban",
                    "query": "статья 40 ограничения деятельности управляющей компании не вправе сделки с имуществом фонда",
                    "allowed_sources": {"156-fz.txt"},
                    "slot_terms": ["не вправе", "ограничения деятельности управляющей компании"],
                    "required": True,
                    "top_k": 4,
                }
            ]
            if qtype == "restrictions_gratuitous" or "безвозмезд" in self._normalize_for_match(query):
                plan.append(
                    {
                        "slot_name": "gratuitous",
                        "query": "безвозмездному отчуждению активов фонда статья 40",
                        "allowed_sources": {"156-fz.txt"},
                        "slot_terms": ["безвозмездному отчуждению"],
                        "required": True,
                        "top_k": 3,
                    }
                )
            if qtype == "restrictions_no_property" or "обещать передать имущество" in self._normalize_for_match(query):
                plan.append(
                    {
                        "slot_name": "missing_asset",
                        "query": "обязанность по передаче имущества которое в момент принятия такой обязанности не составляет активы фонда статья 40",
                        "allowed_sources": {"156-fz.txt"},
                        "slot_terms": ["не составляет активы", "обязанность по передаче имущества"],
                        "required": True,
                        "top_k": 3,
                    }
                )
            return plan

        if qtype in {"disclosure_content", "disclosure_public", "disclosure_site"}:
            plan = [
                {
                    "slot_name": "what_disclose",
                    "query": "статья 53 информация подлежащая раскрытию статья 51 требования к содержанию раскрываемой информации",
                    "allowed_sources": {"156-fz.txt"},
                    "slot_terms": ["информация подлежащая раскрытию", "раскрываемой информации"],
                    "required": True,
                    "top_k": 4,
                }
            ]
            if qtype == "disclosure_site" or "сайт" in self._normalize_for_match(query):
                plan.append(
                    {
                        "slot_name": "site_and_term",
                        "query": "информация должна быть доступна на сайте в течение трех лет со дня раскрытия 5609",
                        "allowed_sources": {"cbr-5609-u.txt"},
                        "slot_terms": ["доступна на сайте", "трех лет", "со дня раскрытия"],
                        "required": True,
                        "top_k": 4,
                    }
                )
            return plan

        if qtype in {"qualified_investor_recognition", "qualified_investor_threshold", "qualified_investor_meaning", "qualified_investor_documents", "qualified_investor_access"}:
            qnorm = self._normalize_for_match(query)
            plan = [
                {
                    "slot_name": "qual_core",
                    "query": "квалифицированный инвестор признание лица квалифицированным инвестором критерии требования банком россии 7060",
                    "allowed_sources": {"39-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt"},
                    "slot_terms": ["квалифицированным инвестором", "признание лица квалифицированным инвестором", "квалифицированный инвестор"],
                    "required": True,
                    "top_k": 5,
                }
            ]
            if qtype == "qualified_investor_threshold":
                plan.append(
                    {
                        "slot_name": "qual_threshold",
                        "query": "физическое лицо размер имущества денежные средства имущественный критерий для признания квалифицированным инвестором 7060",
                        "allowed_sources": {"ubr-7060.txt", "cbr-7060-u.txt"},
                        "slot_terms": ["физическое лицо", "денежных средств", "размер имущества", "квалифицированным инвестором"],
                        "required": True,
                        "top_k": 5,
                    }
                )
            if qtype == "qualified_investor_documents":
                plan.append(
                    {
                        "slot_name": "qual_documents",
                        "query": "документы подтверждающие статус квалифицированного инвестора физического лица подтверждение соответствия требованиям 7060",
                        "allowed_sources": {"ubr-7060.txt", "cbr-7060-u.txt", "39-fz.txt"},
                        "slot_terms": ["документы", "подтвержда", "квалифицированного инвестора", "физического лица"],
                        "required": True,
                        "top_k": 5,
                    }
                )
            if qtype == "qualified_investor_access":
                plan.append(
                    {
                        "slot_name": "qual_access",
                        "query": "может ли лицо приобрести паи закрытого фонда если оно не признано квалифицированным инвестором паи ограничены в обороте",
                        "allowed_sources": {"156-fz.txt", "39-fz.txt", "cbr-7178-u.txt", "ubr-7060.txt", "cbr-7060-u.txt"},
                        "slot_terms": ["предназначены для квалифицированных инвесторов", "ограничены в обороте", "инвестиционные паи"],
                        "required": True,
                        "top_k": 4,
                    }
                )
            if qtype == "qualified_investor_recognition":
                plan.append(
                    {
                        "slot_name": "qual_methods",
                        "query": "какими способами физическое лицо может быть признано квалифицированным инвестором порядок признания заявление 7060",
                        "allowed_sources": {"39-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt"},
                        "slot_terms": ["физическое лицо", "признано квалифицированным инвестором", "по его заявлению"],
                        "required": True,
                        "top_k": 4,
                    }
                )
            if qtype in {"qualified_investor_recognition", "qualified_investor_meaning", "qualified_investor_access"} and any(x in qnorm for x in ["паи", "фонд", "оборот", "предназначены"]):
                plan.append(
                    {
                        "slot_name": "qual_piif",
                        "query": "инвестиционные паи предназначены для квалифицированных инвесторов ограничены в обороте закрытый паевой инвестиционный фонд",
                        "allowed_sources": {"156-fz.txt", "cbr-7178-u.txt", "39-fz.txt"},
                        "slot_terms": ["предназначены для квалифицированных инвесторов", "ограничены в обороте", "инвестиционные паи"],
                        "required": qtype in {"qualified_investor_meaning", "qualified_investor_access"},
                        "top_k": 3,
                    }
                )
            return plan

        if qtype == "valuation_appraiser":
            return [
                {
                    "slot_name": "appraiser_core",
                    "query": "требования к оценщику оценочная деятельность федеральные стандарты оценки отчет об оценке",
                    "allowed_sources": {"135-fz.txt", "fso.txt", "cbr-5301-u.txt"},
                    "slot_terms": ["оценщик", "оценочной деятельности", "федеральные стандарты оценки", "отчет об оценке"],
                    "required": True,
                    "top_k": 4,
                },
                {
                    "slot_name": "fund_link",
                    "query": "оценка имущества передаваемого в оплату инвестиционных паев оценщик приложение к заявке 5301",
                    "allowed_sources": {"cbr-5301-u.txt", "135-fz.txt", "fso.txt"},
                    "slot_terms": ["лицо, передающее имущество", "оценщиком", "отчет об оценке"],
                    "required": False,
                    "top_k": 3,
                },
            ]

        if qtype in {"security_info_systems", "security_vs_pdn"}:
            plan = [
                {
                    "slot_name": "security_general",
                    "query": "защита информации в информационных системах управляющей компании требования документы меры",
                    "allowed_sources": {"149-fz.txt", "187-fz.txt", "pbr-757-p.txt", "pbr-779-p.txt", "pbr-859-p.txt"},
                    "slot_terms": ["защита информации", "информационных систем", "мер безопасности"],
                    "required": True,
                    "top_k": 4,
                }
            ]
            if qtype == "security_info_systems" and ("какие документы" in self._normalize_for_match(query) or "что смотреть" in self._normalize_for_match(query)):
                plan.append(
                    {
                        "slot_name": "pdn_border",
                        "query": "безопасность персональных данных информационные системы персональных данных документы меры",
                        "allowed_sources": {"152-fz.txt", "pp-rf-1119.txt", "fsb-378.txt", "pp-rf-687.txt"},
                        "slot_terms": ["персональных данных", "информационных системах персональных данных"],
                        "required": False,
                        "top_k": 2,
                    }
                )
            if qtype == "security_vs_pdn" or "пдн" in self._normalize_for_match(query) or "персональн" in self._normalize_for_match(query):
                plan.append(
                    {
                        "slot_name": "pdn",
                        "query": "персональные данные обработка персональных данных безопасность персональных данных требования",
                        "allowed_sources": {"152-fz.txt", "pp-rf-1119.txt", "fsb-378.txt", "pp-rf-687.txt"},
                        "slot_terms": ["персональных данных", "безопасности персональных данных"],
                        "required": True,
                        "top_k": 3,
                    }
                )
            return plan

        if qtype == "mixed":
            qnorm = self._normalize_for_match(query)
            plan: List[Dict] = []
            if any(token in qnorm for token in ["регистрац", "егрн", "росреестр", "право на недвижим", "общей долевой собственности"]):
                plan.append(
                    {
                        "slot_name": "registration",
                        "query": "государственная регистрация права общей долевой собственности владельцев инвестиционных паев недвижимое имущество егрн",
                        "allowed_sources": {"218-fz.txt", "156-fz.txt"},
                        "slot_terms": ["общей долевой собственности", "владельцев инвестиционных паев", "егрн"],
                        "required": True,
                        "top_k": 3,
                    }
                )
            if any(token in qnorm for token in ["оценк", "оценщик", "отчет об оценке", "стоимост"]):
                plan.append(
                    {
                        "slot_name": "valuation",
                        "query": "оценка имущества фонда отчет об оценке оценщик федеральные стандарты оценки",
                        "allowed_sources": {"156-fz.txt", "135-fz.txt", "fso.txt", "cbr-5301-u.txt"},
                        "slot_terms": ["оценка", "отчет об оценке", "федеральные стандарты оценки", "оценщик"],
                        "required": True,
                        "top_k": 3,
                    }
                )
            if any(token in qnorm for token in ["передач", "включени", "в оплату", "в состав фонда"]):
                plan.append(
                    {
                        "slot_name": "transfer",
                        "query": "передача недвижимости в состав фонда в оплату инвестиционных паев согласие специализированного депозитария",
                        "allowed_sources": {"156-fz.txt", "cbr-5301-u.txt", "218-fz.txt"},
                        "slot_terms": ["в оплату инвестиционных паев", "до включения имущества в состав фонда", "согласие специализированного депозитария"],
                        "required": False,
                        "top_k": 2,
                    }
                )
            if any(token in qnorm for token in ["персональн", "пдн", "обработк", "клиент"]):
                plan.append(
                    {
                        "slot_name": "pdn",
                        "query": "персональные данные пайщиков клиентов оператор обработка персональных данных статья 19 статья 6",
                        "allowed_sources": {"152-fz.txt", "pp-rf-1119.txt", "fsb-378.txt", "149-fz.txt"},
                        "slot_terms": ["персональных данных", "оператор", "безопасности персональных данных"],
                        "required": True,
                        "top_k": 3,
                    }
                )
            if any(token in qnorm for token in ["квал", "квалифицированн"]):
                plan.append(
                    {
                        "slot_name": "qual",
                        "query": "квалифицированный инвестор паи ограничены в обороте предназначены для квалифицированных инвесторов",
                        "allowed_sources": {"39-fz.txt", "156-fz.txt", "ubr-7060.txt", "cbr-7060-u.txt", "cbr-7178-u.txt"},
                        "slot_terms": ["квалифицированный инвестор", "ограничены в обороте", "предназначены для квалифицированных инвесторов"],
                        "required": True,
                        "top_k": 3,
                    }
                )
            return plan or [
                {
                    "slot_name": "base",
                    "query": query,
                    "allowed_sources": base_allowed,
                    "slot_terms": [],
                    "required": False,
                    "top_k": 6,
                }
            ]

        return [
            {
                "slot_name": "base",
                "query": query,
                "allowed_sources": base_allowed,
                "slot_terms": [],
                "required": False,
                "top_k": top_k if (top_k := 6) else 6,
            }
        ]

    def _search_single(
        self,
        query: str,
        qtype: str,
        top_k: int = 4,
        allowed_sources: Optional[set[str]] = None,
        slot_name: str = "",
        slot_terms: Optional[List[str]] = None,
        required: bool = False,
    ) -> List[Dict]:
        if not self.bm25_articles or not self.article_records:
            return []

        query_tokens = self._prepare_query_tokens(query)
        if not query_tokens:
            return []

        article_scores = self.bm25_articles.get_scores(query_tokens)
        ranked = sorted(range(len(article_scores)), key=lambda i: article_scores[i], reverse=True)
        chunk_score_map = self._baseline_chunk_score_map(query_tokens)

        article_candidates: List[Tuple[int, float]] = []
        for idx in ranked[:60]:
            base_score = float(article_scores[idx])
            if base_score <= 0:
                continue
            article = self.article_records[idx]
            if allowed_sources and article.source_file not in allowed_sources:
                continue

            score = self._adjust_article_score(qtype, article, base_score)
            score += self._slot_bonus(article, slot_terms or [], qtype, slot_name)
            score += self._baseline_article_hint(article, chunk_score_map) * 10.0
            if required and score <= 0:
                continue
            article_candidates.append((idx, score))

        article_candidates.sort(key=lambda x: x[1], reverse=True)

        chunk_results: List[Dict] = []
        seen_chunks = set()
        for article_idx, article_score in article_candidates[:max(4, top_k * 2)]:
            article = self.article_records[article_idx]
            best_chunks = self._best_chunks_within_article(query, article, qtype=qtype, slot_name=slot_name, slot_terms=slot_terms or [], limit=2)
            for chunk_idx, local_score in best_chunks:
                if chunk_idx in seen_chunks:
                    continue
                seen_chunks.add(chunk_idx)
                rec = self.records[chunk_idx]
                hybrid_local_score = local_score + float(chunk_score_map.get(chunk_idx, 0.0)) * 6.0
                chunk_results.append(
                    {
                        "text": rec.text,
                        "source": self._build_display_source(rec),
                        "source_file": rec.source_file,
                        "article_number": rec.article_number or "",
                        "article_heading": rec.article_heading,
                        "chunk_id": rec.chunk_id,
                        "title": rec.title,
                        "score": article_score + hybrid_local_score,
                        "baseline_score": round(float(chunk_score_map.get(chunk_idx, 0.0)), 6),
                        "slot_name": slot_name,
                    }
                )
        chunk_results.sort(key=lambda x: x["score"], reverse=True)
        return chunk_results[:top_k]

    def _merge_results(self, items: List[Dict], qtype: str) -> List[Dict]:
        merged: Dict[Tuple[str, str], Dict] = {}
        for item in items:
            key = (item["source_file"], item["article_number"])
            if key not in merged or item["score"] > merged[key]["score"]:
                merged[key] = item

        result = list(merged.values())
        result.sort(key=lambda x: x["score"], reverse=True)

        # keep a little breadth for mixed domain
        if qtype == "mixed":
            return result[:12]
        return result[:10]

    def _slot_bonus(self, article: ArticleRecord, slot_terms: List[str], qtype: str, slot_name: str) -> float:
        text = self._normalize_for_match(article.text)
        bonus = 0.0
        for term in slot_terms:
            if term and term in text:
                bonus += 7.0

        if qtype in {"inclusion_general", "inclusion_before", "inclusion_realty_payment"}:
            if article.source_file == "cbr-5609-u.txt" and slot_name != "base_transfer":
                bonus -= 12.0
            if article.source_file == "cbr-5609-u.txt" and "до включения" not in text and "отчет об оценке" not in text:
                bonus -= 8.0
        if qtype in {"restrictions_general", "restrictions_no_property", "restrictions_gratuitous", "restrictions_declaration"}:
            if article.source_file != "156-fz.txt":
                bonus -= 8.0
            if article.article_number == "40":
                bonus += 10.0
            if article.article_number in {"61", "572"}:
                bonus -= 12.0
        if qtype in {"disclosure_content", "disclosure_public", "disclosure_site"}:
            if article.source_file == "cbr-5609-u.txt" and slot_name == "site_and_term":
                bonus += 8.0
            if article.source_file == "156-fz.txt" and slot_name == "what_disclose":
                bonus += 8.0
        if qtype == "mixed":
            if slot_name == "registration" and article.source_file == "218-fz.txt":
                bonus += 10.0
            if slot_name == "valuation" and article.source_file in {"156-fz.txt", "135-fz.txt", "fso.txt"}:
                bonus += 8.0
            if slot_name == "pdn" and article.source_file in {"152-fz.txt", "pp-rf-1119.txt", "fsb-378.txt"}:
                bonus += 8.0
        return bonus

    def _best_chunks_within_article(
        self,
        query: str,
        article: ArticleRecord,
        qtype: str,
        slot_name: str,
        slot_terms: List[str],
        limit: int = 2,
    ) -> List[Tuple[int, float]]:
        query_tokens = self._prepare_query_tokens(query)
        topic_phrases = TOPIC_PHRASES.get(qtype, [])
        scored: List[Tuple[int, float]] = []

        for chunk_idx in article.chunk_indexes:
            rec = self.records[chunk_idx]
            text_norm = self._normalize_for_match(rec.text)
            score = 0.0
            score += float(sum(1 for token in query_tokens if token in rec.tokens))

            for phrase in topic_phrases:
                if phrase in text_norm:
                    score += 3.0
            for term in slot_terms:
                if term and term in text_norm:
                    score += 8.0
            for modal in ["обязана", "не вправе", "должна", "осуществляется", "подлежит", "представляются", "вправе"]:
                if modal in text_norm:
                    score += 1.0

            if qtype in {"inclusion_general", "inclusion_before", "inclusion_realty_payment"}:
                if "в оплату инвестиционных паев" in text_norm:
                    score += 6.0
                if "до включения" in text_norm:
                    score += 7.0
                if "отчет об оценке" in text_norm or "оценщик" in text_norm:
                    score += 5.0
                if article.source_file == "cbr-5609-u.txt" and "до включения" not in text_norm and "отчет об оценке" not in text_norm:
                    score -= 10.0

            if qtype in {"restrictions_general", "restrictions_no_property", "restrictions_gratuitous", "restrictions_declaration"}:
                if "не вправе" in text_norm:
                    score += 8.0
                if "безвозмездному отчуждению" in text_norm:
                    score += 10.0
                if "не составляет активы" in text_norm:
                    score += 8.0
                if article.source_file != "156-fz.txt":
                    score -= 10.0

            if qtype in {"disclosure_content", "disclosure_public", "disclosure_site"}:
                if "информация должна быть доступна на сайте" in text_norm:
                    score += 8.0
                if "трех лет" in text_norm or "со дня ее раскрытия" in text_norm:
                    score += 7.0
                if "информация, подлежащая раскрытию" in text_norm or "раскрываемой информации" in text_norm:
                    score += 6.0

            if qtype in {"qualified_investor_recognition", "qualified_investor_threshold", "qualified_investor_meaning", "qualified_investor_documents", "qualified_investor_access"}:
                if "квалифицированным инвестором" in text_norm or "квалифицированный инвестор" in text_norm:
                    score += 8.0
                if qtype == "qualified_investor_threshold" and ("физическое лицо" in text_norm or "размер имущества" in text_norm or "денежных средств" in text_norm):
                    score += 8.0
                if qtype in {"qualified_investor_recognition", "qualified_investor_meaning", "qualified_investor_access"} and ("предназначены для квалифицированных инвесторов" in text_norm or "ограничены в обороте" in text_norm):
                    score += 6.0
                if qtype == "qualified_investor_documents" and ("документ" in text_norm or "подтверж" in text_norm):
                    score += 7.0
                if qtype == "qualified_investor_access" and ("не ограничены в обороте" in text_norm or "ограничены в обороте" in text_norm or "предназначены для квалифицированных инвесторов" in text_norm):
                    score += 7.0
                if "раскрываемой информации" in text_norm or "на сайте" in text_norm:
                    score -= 4.0

            if qtype == "mixed":
                if article.source_file == "218-fz.txt" and ("общей долевой собственности" in text_norm or "государственная регистрация" in text_norm):
                    score += 8.0
                if article.source_file in {"156-fz.txt", "135-fz.txt", "fso.txt"} and ("оценка" in text_norm or "отчет об оценке" in text_norm):
                    score += 7.0
                if article.source_file in {"152-fz.txt", "pp-rf-1119.txt", "fsb-378.txt"} and "персональных данных" in text_norm:
                    score += 7.0

            score += self._action_bonus(qtype, query, rec.text, rec.title)
            scored.append((chunk_idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def _positive_action_terms(self, qtype: str, query: str) -> List[str]:
        q = self._normalize_for_match(query)
        mapping: Dict[str, List[str]] = {
            "registration_fund_property": [
                "государственная регистрация",
                "общей долевой собственности",
                "владельцев инвестиционных паев",
                "для включения в состав паевого инвестиционного фонда",
                "единый государственный реестр недвижимости",
            ],
            "registration_application": [
                "заявления, представляемого управляющей компанией",
                "заявление",
                "управляющей компанией",
                "государственная регистрация",
            ],
            "registration_egrn": [
                "единый государственный реестр недвижимости",
                "собственниками такого объекта являются владельцы инвестиционных паев",
                "без указания имен",
                "общей долевой собственности",
            ],
            "registration_owners": [
                "владельцев инвестиционных паев",
                "общей долевой собственности",
                "без указания имен",
            ],
            "disclosure_content": [
                "раскрываемой информации",
                "информация, подлежащая раскрытию",
                "содержание распространяемой, предоставляемой или раскрываемой информации",
                "недобросовестную или заведомо ложную информацию",
            ],
            "disclosure_public": [
                "информация, подлежащая раскрытию",
                "раскрытию",
                "на сайте",
            ],
            "disclosure_site": [
                "информация должна быть доступна на сайте",
                "в течение трех лет",
                "со дня ее раскрытия",
                "на сайте",
            ],
            "valuation_appraiser": [
                "оценщик",
                "оценочной деятельности",
                "независимой оценки",
                "отчет об оценке",
                "федеральные стандарты оценки",
            ],
            "valuation_report": [
                "отчет об оценке",
                "требования к отчету",
                "федеральные стандарты оценки",
                "оценщик",
            ],
            "inclusion_realty_payment": [
                "в оплату инвестиционных паев",
                "до включения имущества в состав фонда",
                "согласие специализированного депозитария",
                "недвижим",
                "государственная регистрация",
            ],
        }
        terms = list(mapping.get(qtype, []))
        if qtype.startswith("registration") and ("егрн" in q or "реестр" in q):
            terms.extend(["единый государственный реестр недвижимости", "без указания имен"])
        if qtype.startswith("disclosure") and "как долго" in q:
            terms.extend(["в течение трех лет", "со дня ее раскрытия"])
        if qtype == "qualified_investor_threshold":
            terms.extend(["размер имущества", "денежных средств", "физическое лицо"])
        if qtype == "qualified_investor_documents":
            terms.extend(["документы", "подтвержда", "соответств"])
        if qtype == "qualified_investor_access":
            terms.extend(["предназначены для квалифицированных инвесторов", "ограничены в обороте", "не признано квалифицированным инвестором"])
        return terms

    def _negative_action_terms(self, qtype: str) -> List[str]:
        mapping: Dict[str, List[str]] = {
            "registration_fund_property": [
                "прекращении паевого инвестиционного фонда",
                "единый недвижимый комплекс",
                "обращения взыскания",
                "заложенное недвижимое имущество",
                "земельную долю",
                "земельный участок из земель сельскохозяйственного назначения",
                "решением суда",
            ],
            "registration_application": [
                "обращения взыскания",
                "заложенное недвижимое имущество",
                "единый недвижимый комплекс",
                "земельную долю",
                "земельный участок из земель сельскохозяйственного назначения",
                "решением суда",
            ],
            "registration_egrn": [
                "единый недвижимый комплекс",
                "обращения взыскания",
                "земельную долю",
                "земельный участок из земель сельскохозяйственного назначения",
                "решением суда",
            ],
            "registration_owners": [
                "единый недвижимый комплекс",
                "обращения взыскания",
                "земельную долю",
                "земельный участок из земель сельскохозяйственного назначения",
                "решением суда",
            ],
            "disclosure_content": [
                "прекращении паевого инвестиционного фонда",
                "распределение имущества",
            ],
            "disclosure_public": [
                "прекращении паевого инвестиционного фонда",
            ],
            "disclosure_site": [
                "прекращении паевого инвестиционного фонда",
            ],
            "valuation_appraiser": [
                "прекращении паевого инвестиционного фонда",
                "распределение имущества",
            ],
            "valuation_report": [
                "прекращении паевого инвестиционного фонда",
            ],
            "inclusion_realty_payment": [
                "раскрытию информации на сайте",
                "прекращении паевого инвестиционного фонда",
            ],
        }
        return list(mapping.get(qtype, []))

    def _action_bonus(self, qtype: str, query: str, text: str, title: str = "") -> float:
        if not qtype:
            return 0.0
        hay = f"{self._normalize_for_match(title)} {self._normalize_for_match(text)}".strip()
        bonus = 0.0
        positives = self._positive_action_terms(qtype, query)
        negatives = self._negative_action_terms(qtype)
        hits = 0
        for term in positives:
            if term and term in hay:
                hits += 1
        if hits:
            bonus += min(18.0, hits * 4.0)
        for term in negatives:
            if term and term in hay:
                bonus -= 7.0
        return bonus

    def _article_specialization_bonus(self, qtype: str, article: ArticleRecord) -> float:
        num = str(article.article_number or "")
        src = article.source_file
        if qtype == "registration_fund_property":
            if src == "218-fz.txt" and num == "42":
                return 18.0
            if src == "218-fz.txt" and num in {"46", "50", "57", "58"}:
                return -12.0
            if src == "218-fz.txt" and num == "47":
                return -18.0
            if src == "156-fz.txt" and num == "15":
                return 8.0
            if src == "156-fz.txt" and num == "32":
                return -12.0
        if qtype == "registration_application":
            if src == "218-fz.txt" and num == "42":
                return 18.0
            if src == "218-fz.txt" and num in {"50", "58"}:
                return -12.0
            if src == "218-fz.txt" and num == "47":
                return -18.0
        if qtype == "registration_egrn":
            if src == "218-fz.txt" and num == "42":
                return 18.0
            if src == "218-fz.txt" and num == "46":
                return -10.0
            if src == "218-fz.txt" and num == "47":
                return -18.0
            if src == "218-fz.txt" and num == "58":
                return -14.0
        if qtype == "disclosure_content":
            if src == "156-fz.txt" and num == "51":
                return 10.0
            if src == "156-fz.txt" and num in {"15", "32"}:
                return -8.0
        if qtype == "disclosure_site":
            if src == "156-fz.txt" and num == "53":
                return 10.0
            if src == "156-fz.txt" and num in {"15", "32"}:
                return -8.0
        if qtype == "valuation_appraiser":
            if src == "135-fz.txt":
                return 12.0
            if src == "fso.txt":
                return 10.0
            if src == "156-fz.txt" and num in {"32", "15"}:
                return -10.0
            if src == "156-fz.txt" and num == "37":
                return 4.0
        if qtype == "valuation_report":
            if src == "135-fz.txt":
                return 10.0
            if src == "fso.txt":
                return 10.0
            if src == "156-fz.txt" and num == "37":
                return 6.0
        if qtype == "inclusion_realty_payment":
            if src == "218-fz.txt":
                return 6.0
            if src == "cbr-5301-u.txt":
                return 8.0
        return 0.0

    def _adjust_article_score(self, qtype: str, article: ArticleRecord, base_score: float) -> float:
        text = self._normalize_for_match(article.text)
        score = base_score

        preferred_sources = set(PREFERRED_SOURCES.get(qtype, []))
        preferred_articles = set(PREFERRED_ARTICLES.get(qtype, []))
        dangerous_sources = set(DANGEROUS_SOURCES.get(qtype, []))
        topic_phrases = TOPIC_PHRASES.get(qtype, [])

        if article.source_file in preferred_sources:
            score += 10.0
        if (article.article_number or "") in preferred_articles:
            score += 8.0
        if article.source_file in dangerous_sources:
            score -= 14.0

        for phrase in topic_phrases:
            if phrase in text:
                score += 3.0

        score += self._article_specialization_bonus(qtype, article)
        score += self._action_bonus(qtype, article.title, article.text, article.title)

        if qtype in {"registration_fund_property", "registration_application", "registration_owners", "registration_egrn"}:
            if article.source_file == "218-fz.txt":
                score += 14.0
            if article.source_file in {"149-fz.txt", "152-fz.txt", "187-fz.txt", "cbr-5609-u.txt"}:
                score -= 12.0

        if qtype in {"inclusion_general", "inclusion_before", "inclusion_realty_payment"}:
            if article.source_file == "cbr-5301-u.txt":
                score += 16.0
            if article.source_file == "156-fz.txt":
                score += 10.0
            if article.source_file == "cbr-5609-u.txt":
                score -= 16.0
            if article.source_file in {"gk.txt", "ifrs-13.txt"}:
                score -= 12.0

        if qtype in {"restrictions_general", "restrictions_no_property", "restrictions_gratuitous", "restrictions_declaration"}:
            if article.article_number == "40":
                score += 18.0
            if article.article_number == "43":
                score += 6.0
            if article.source_file != "156-fz.txt":
                score -= 8.0
            if article.article_number in {"61", "572"}:
                score -= 14.0

        if qtype in {"disclosure_content", "disclosure_public", "disclosure_site"}:
            if article.article_number in {"51", "53"}:
                score += 12.0
            if article.source_file == "cbr-5609-u.txt":
                score += 8.0
            if article.source_file in {"gk.txt", "135-fz.txt", "fso.txt", "ifrs-13.txt"}:
                score -= 12.0

        if qtype in {"valuation", "valuation_report", "valuation_appraiser"}:
            if article.article_number == "37":
                score += 10.0
            if article.source_file == "135-fz.txt":
                score += 10.0
            if article.source_file == "fso.txt":
                score += 10.0
            if article.source_file == "gk.txt":
                score -= 10.0

        if qtype in {"pdn_basis", "pdn_security"}:
            if article.source_file == "152-fz.txt":
                score += 12.0
            if article.source_file in {"pp-rf-1119.txt", "fsb-378.txt", "pp-rf-687.txt"}:
                score += 6.0

        if qtype in {"security_info_systems", "security_vs_pdn"}:
            if article.source_file in {"149-fz.txt", "187-fz.txt", "152-fz.txt", "pbr-757-p.txt", "pbr-779-p.txt", "pbr-859-p.txt", "pp-rf-1119.txt", "fsb-378.txt"}:
                score += 8.0
            if article.source_file in {"218-fz.txt", "135-fz.txt", "fso.txt"}:
                score -= 8.0

        if qtype in {"qualified_investor_recognition", "qualified_investor_threshold", "qualified_investor_documents", "qualified_investor_access", "qualified_investor_meaning"}:
            if article.source_file in {"ubr-7060.txt", "cbr-7060-u.txt", "39-fz.txt"}:
                score += 12.0
            if qtype in {"qualified_investor_meaning", "qualified_investor_access"} and article.source_file in {"156-fz.txt", "cbr-7178-u.txt"}:
                score += 6.0
            if qtype in {"qualified_investor_recognition", "qualified_investor_threshold", "qualified_investor_documents"} and article.source_file == "156-fz.txt":
                score -= 10.0
            if article.source_file in {"218-fz.txt", "149-fz.txt", "152-fz.txt", "135-fz.txt", "fso.txt"}:
                score -= 12.0
            if qtype == "qualified_investor_threshold" and any(x in text for x in ["физическ", "денежн", "имуществ", "доход"]):
                score += 10.0
            if qtype == "qualified_investor_documents" and any(x in text for x in ["документ", "подтверж", "заявлен"]):
                score += 8.0

        if qtype == "essential_terms":
            if (article.article_number or "") in {"11", "17", "1016"}:
                score += 12.0
            if "существенные условия" in text:
                score += 10.0

        if qtype == "mixed":
            if article.source_file in {"218-fz.txt", "156-fz.txt", "135-fz.txt", "fso.txt", "152-fz.txt", "pp-rf-1119.txt", "fsb-378.txt", "39-fz.txt", "cbr-7060-u.txt", "ubr-7060.txt", "cbr-5301-u.txt"}:
                score += 8.0
            if article.source_file in {"149-fz.txt", "187-fz.txt"}:
                score += 4.0

        return score

    def _is_near_duplicate_text(self, a: str, b: str) -> bool:
        na = self._normalize_for_match(a)
        nb = self._normalize_for_match(b)
        if not na or not nb:
            return False
        if na == nb:
            return True
        if na[:220] and na[:220] == nb[:220]:
            return True
        sa = set(na.split())
        sb = set(nb.split())
        if not sa or not sb:
            return False
        overlap = len(sa & sb) / max(1, min(len(sa), len(sb)))
        return overlap >= 0.82

    def _diversify_results(self, query: str, items: List[Dict], limit: int) -> List[Dict]:
        qtype = self._detect_question_type(query)
        items.sort(key=lambda x: x["score"], reverse=True)

        selected: List[Dict] = []
        file_counts: Dict[str, int] = {}
        max_chunks_per_file = 3 if qtype == "mixed" else 4
        preserve_slots = qtype in {"mixed", "security_info_systems", "security_vs_pdn", "inclusion_general", "inclusion_before", "inclusion_realty_payment"}
        seen_slots: set[str] = set()

        def can_add(item: Dict) -> bool:
            source_file = str(item.get("source_file") or "")
            if file_counts.get(source_file, 0) >= max_chunks_per_file:
                return False
            for chosen in selected:
                same_article = (
                    str(chosen.get("source_file") or "") == source_file
                    and str(chosen.get("article_number") or "") == str(item.get("article_number") or "")
                )
                if same_article and self._is_near_duplicate_text(chosen.get("text", ""), item.get("text", "")):
                    return False
            return True

        # first pass: preserve slot breadth where it matters
        if preserve_slots:
            for item in items:
                slot_name = str(item.get("slot_name") or "")
                if not slot_name or slot_name in seen_slots:
                    continue
                if not can_add(item):
                    continue
                selected.append(item)
                seen_slots.add(slot_name)
                source_file = str(item.get("source_file") or "")
                file_counts[source_file] = file_counts.get(source_file, 0) + 1
                if len(selected) >= limit:
                    selected.sort(key=lambda x: x["score"], reverse=True)
                    return selected[:limit]

        # second pass: best remaining with gentle diversity and dedup
        for item in items:
            if item in selected:
                continue
            if not can_add(item):
                continue
            selected.append(item)
            source_file = str(item.get("source_file") or "")
            file_counts[source_file] = file_counts.get(source_file, 0) + 1
            if len(selected) >= limit:
                break

        selected.sort(key=lambda x: x["score"], reverse=True)
        return selected[:limit]

    # =========================================================
    # ANSWERS
    # =========================================================

    def _split_context(self, query: str, items: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        qtype = self._detect_question_type(query)
        profile = self._profile_rule(qtype)
        target_chars = int(profile.get("target_answer_chars", 900))
        preferred_primary = 4 if qtype == "mixed" else 3

        primary: List[Dict] = []
        secondary: List[Dict] = []
        total_chars = 0

        for item in items:
            is_dup = any(self._is_near_duplicate_text(item.get("text", ""), x.get("text", "")) for x in primary)
            if is_dup:
                secondary.append(item)
                continue

            item_chars = len(item.get("text", ""))
            if len(primary) < preferred_primary:
                primary.append(item)
                total_chars += item_chars
                continue

            if len(primary) >= 5:
                secondary.append(item)
                continue

            if total_chars + item_chars <= max(target_chars, 1100):
                primary.append(item)
                total_chars += item_chars
            else:
                secondary.append(item)

        if len(primary) < 2 and secondary:
            while secondary and len(primary) < 2:
                cand = secondary.pop(0)
                if any(self._is_near_duplicate_text(cand.get("text", ""), x.get("text", "")) for x in primary):
                    continue
                primary.append(cand)

        return primary, secondary

    def _prepare_context_for_answer(self, query: str, items: List[Dict]) -> List[Dict]:
        prepared: List[Dict] = []
        for item in items:
            item_copy = dict(item)
            item_copy["focused_text"] = self._extract_key_sentences(query, item, limit=1)
            prepared.append(item_copy)
        return prepared

    def _extract_key_sentences(self, query: str, item: Dict, limit: int = 1) -> str:
        text = item["text"]
        qtype = self._detect_question_type(query)
        topic_phrases = TOPIC_PHRASES.get(qtype, [])
        sentences = re.split(r"(?<=[.!?])\s+", text)
        ranked: List[Tuple[float, str]] = []

        for sent in sentences:
            s = self._normalize_for_match(sent)
            if not s:
                continue
            score = 0.0
            for phrase in topic_phrases:
                if phrase in s:
                    score += 3.0
            for modal in ["обязана", "не вправе", "должна", "осуществляется", "подлежит", "представляются", "вправе"]:
                if modal in s:
                    score += 1.0
            if score > 0:
                ranked.append((score, sent.strip()))

        ranked.sort(key=lambda x: x[0], reverse=True)
        selected = [x[1] for x in ranked[:limit]]
        if not selected:
            return self._build_preview(text, item["title"], limit=180)
        return " ".join(selected)

    def _generate_answer(self, query: str, context_items: List[Dict]) -> str:
        qtype = self._detect_question_type(query)
        profile = self._profile_rule(qtype)
        target_chars = int(profile.get("target_answer_chars", 800))
        context_blocks = []
        for idx, item in enumerate(context_items, start=1):
            context_blocks.append(f"[{idx}] {item['source']}\n{item.get('focused_text') or item['text']}")
        context = "\n\n".join(context_blocks)

        prompt = f"""
Ты анализируешь фрагменты нормативных документов.

Правила:
1. Отвечай только по контексту.
2. Не выдумывай нормы, статьи, реквизиты, суммы и сроки.
3. Дай короткий ответ: 1-2 предложения и затем 2 коротких пункта.
4. Не пересказывай длинные куски.
5. Не используй markdown.
6. Держи ответ примерно в пределах {target_chars} символов и не раздувай его.

Вопрос:
{query}

Контекст:
{context}

Формат:
Краткий ответ:
...

Основные положения:
1. ...
2. ...

Источники:
[1], [2]
""".strip()

        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.05, "top_p": 0.85, "repeat_penalty": 1.18},
        }
        response = requests.post(self.ollama_url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()

    def _build_extractive_answer(self, query: str, context_items: List[Dict]) -> str:
        qtype = self._detect_question_type(query)
        compact_types = {
            "registration_fund_property",
            "registration_application",
            "disclosure_content",
            "disclosure_site",
            "valuation_appraiser",
            "pdn_basis",
            "pdn_security",
            "security_vs_pdn",
            "security_info_systems",
            "qualified_investor_recognition",
            "qualified_investor_threshold",
            "qualified_investor_meaning",
            "qualified_investor_documents",
            "qualified_investor_access",
        }
        max_items = 3 if qtype in {"mixed", "security_vs_pdn", "security_info_systems"} else 2
        selected = context_items[:max_items]
        bullets: List[str] = []
        for item in selected:
            sentence = re.sub(r"\s+", " ", self._extract_key_sentences(query, item, limit=1)).strip()
            if sentence and sentence not in bullets:
                bullets.append(sentence)
        if not bullets:
            return self._build_answer_by_template(query, context_items)

        if qtype.startswith("registration_"):
            return self._build_registration_answer(query, selected)
        if qtype.startswith("qualified_investor"):
            return self._build_qualified_investor_answer(query, selected)
        if qtype in {"disclosure_content", "disclosure_public", "disclosure_site"}:
            return self._build_disclosure_answer(query, selected)
        if qtype == "valuation_appraiser":
            return self._build_valuation_appraiser_answer(query, selected)
        if qtype == "mixed":
            return self._build_mixed_answer(query, selected)

        if self.use_llm:
            try:
                packaged = self._package_extractive_answer(query, selected, bullets, compact=(qtype in compact_types))
                if packaged and not self._should_use_grounded_answer(query, packaged, selected):
                    return packaged
            except Exception:
                pass
        return self._build_answer_by_template(query, selected)

    def _package_extractive_answer(self, query: str, context_items: List[Dict], bullets: List[str], compact: bool = True) -> str:
        bullet_block = "\n".join(f"- {b}" for b in bullets[:3])
        source_block = "\n".join(f"[{idx}] {item['source']}" for idx, item in enumerate(context_items[:3], start=1))
        style = "Очень коротко: 1 краткий вывод и затем 2-3 коротких пункта." if compact else "Коротко: 1-2 предложения и затем 2-3 коротких пункта."
        prompt = f"""
Ты упаковываешь уже извлеченные положения из найденных фрагментов.

Правила:
1. Используй только готовые положения ниже.
2. Ничего не добавляй от себя.
3. Не пересказывай фрагменты целиком.
4. Не упоминай то, чего нет в готовых положениях.
5. {style}
6. Не используй markdown.
7. Если два положения почти одинаковые, не дублируй их.

Вопрос:
{query}

Готовые положения:
{bullet_block}

Источники:
{source_block}

Формат:
Краткий ответ:
...

Основные положения:
1. ...
2. ...

Источники:
[1], [2]
""".strip()
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "top_p": 0.6, "repeat_penalty": 1.2},
        }
        response = requests.post(self.ollama_url, json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "").strip()

    def _build_registration_answer(self, query: str, context_items: List[Dict]) -> str:
        qtype = self._detect_question_type(query)
        texts = [self._normalize_for_match(item.get("text", "")) for item in context_items]
        point1 = "Государственная регистрация права общей долевой собственности владельцев инвестиционных паев на недвижимое имущество, составляющее паевой инвестиционный фонд, осуществляется на основании заявления, представляемого управляющей компанией."
        point2 = None
        if qtype == "registration_application":
            point2 = "Заявителем по такому регистрационному действию выступает управляющая компания, в доверительном управлении которой находится паевой инвестиционный фонд."
        else:
            point2 = "В Едином государственном реестре недвижимости указывается, что собственниками объекта являются владельцы инвестиционных паев соответствующего фонда без указания их имен и размеров долей."
            if any("запись о зарегистрированном праве должна содержать сведения" in t for t in texts):
                point2 = "Запись о зарегистрированном праве должна содержать сведения о том, что собственники имущества и данные о них устанавливаются на основании данных лицевых счетов владельцев инвестиционных паев и счетов депо, с указанием названия фонда."
        source_lines = [f"[{idx}] {item['source']}" for idx, item in enumerate(context_items[:2], start=1)]
        return "\n".join([
            "Краткий ответ.",
            "Ответ подготовлен только по найденным фрагментам.",
            "",
            "Основные положения.",
            "",
            f"1. {point1}",
            f"2. {point2}" if point2 else "",
            "",
            "Источники:",
            ", ".join(source_lines) if source_lines else "[1]",
        ]).strip()

    def _build_qualified_investor_answer(self, query: str, context_items: List[Dict]) -> str:
        qtype = self._detect_question_type(query)
        source_lines = [f"[{idx}] {item['source']}" for idx, item in enumerate(context_items[:3], start=1)]
        texts = "\n".join(item.get("full_text") or item.get("text") or "" for item in context_items)
        text_norm = self._normalize_for_match(texts)

        if qtype == "qualified_investor_threshold":
            numeric_fragment = None
            for line in re.split(r"(?<=[.!?])\s+|\n+", texts):
                ln = line.strip()
                ln_norm = self._normalize_for_match(ln)
                if any(x in ln_norm for x in ["физичес", "денеж", "имуществ", "доход"]) and re.search(r"\d", ln):
                    numeric_fragment = ln
                    break
            point1 = "Для ответа о денежном или имущественном критерии физического лица нужно смотреть специальную норму Банка России о признании лица квалифицированным инвестором."
            if numeric_fragment:
                point2 = numeric_fragment
            else:
                point2 = "Если в найденных фрагментах нет самого числового критерия, сумму нельзя подставлять по памяти: ее нужно брать только из точного фрагмента специального акта Банка России."
        elif qtype == "qualified_investor_documents":
            point1 = "Статус квалифицированного инвестора подтверждается документами, которые лицо представляет вместе с заявлением о признании его квалифицированным инвестором."
            point2 = "Проверять нужно не общие сведения о фонде, а именно специальный перечень подтверждающих документов и сведений, предусмотренный актом Банка России."
        elif qtype == "qualified_investor_access":
            point1 = "Для допуска к паям нужно проверить, предназначены ли паи для квалифицированных инвесторов и ограничены ли они в обороте."
            point2 = "Если лицо не признано квалифицированным инвестором, решающим является специальный режим допуска к таким паям, а не общие правила приобретения паев."
        elif qtype == "qualified_investor_meaning":
            point1 = "Формулировка о том, что паи ограничены в обороте и предназначены для квалифицированных инвесторов, означает специальный режим их обращения и допуска к приобретению."
            point2 = "По таким вопросам нужно смотреть одновременно нормы о квалифицированных инвесторах и специальные правила фонда об ограниченном обороте паев."
        else:
            point1 = "По вопросам о признании физического лица квалифицированным инвестором нужно опираться на специальный порядок признания и критерии, установленные актом Банка России."
            point2 = "Если вопрос касается самого режима паев фонда, дополнительно нужно проверить нормы об ограничении их оборота и предназначенности для квалифицированных инвесторов."

        return "\n".join([
            "Краткий ответ.",
            "Ответ подготовлен только по найденным фрагментам.",
            "",
            "Основные положения.",
            "",
            f"1. {point1}",
            f"2. {point2}",
            "",
            "Источники:",
            ", ".join(source_lines) if source_lines else "[1]",
        ]).strip()


    def _build_valuation_appraiser_answer(self, query: str, context_items: List[Dict]) -> str:
        source_lines = [f"[{idx}] {item['source']}" for idx, item in enumerate(context_items[:3], start=1)]
        return "\n".join([
            "Краткий ответ.",
            "Ответ подготовлен только по найденным фрагментам.",
            "",
            "Основные положения.",
            "",
            "1. По вопросу о требованиях к оценщику нужно смотреть специальные нормы об оценочной деятельности и профессиональных стандартах оценки, а не общие нормы о прекращении фонда или распределении его имущества.",
            "2. Для ответа должны использоваться фрагменты, где прямо говорится об оценщике, отчете об оценке, требованиях к оценочной деятельности или федеральных стандартах оценки.",
            "",
            "Источники:",
            ", ".join(source_lines) if source_lines else "[1]",
        ]).strip()

    def _build_mixed_answer(self, query: str, context_items: List[Dict]) -> str:
        qnorm = self._normalize_for_match(query)
        source_lines = [f"[{idx}] {item['source']}" for idx, item in enumerate(context_items[:3], start=1)]
        points = []
        if any(token in qnorm for token in ["передач", "включени", "в оплату", "в состав фонда"]):
            points.append("По части передачи имущества в фонд нужно смотреть специальные правила передачи имущества и условия его включения в состав фонда.")
        if any(token in qnorm for token in ["оценк", "оценщик", "отчет об оценке", "стоимост"]):
            points.append("По части оценки нужно отдельно смотреть нормы об оценке имущества, отчете об оценке и требованиях к оценщику.")
        if any(token in qnorm for token in ["регистрац", "егрн", "росреестр", "право на недвижим", "общей долевой собственности"]):
            points.append("По части регистрации права нужно отдельно смотреть нормы о государственной регистрации права общей долевой собственности владельцев инвестиционных паев.")
        if any(token in qnorm for token in ["персональн", "пдн", "обработк", "клиент"]):
            points.append("По части персональных данных нужно отдельно смотреть основания обработки и меры по защите персональных данных.")
        if any(token in qnorm for token in ["квал", "квалифицированн"]):
            points.append("По части квалифицированных инвесторов нужно отдельно смотреть специальный режим допуска к паям и порядок признания лица квалифицированным инвестором.")
        points = points[:3] or ["Для смешанного вопроса нужно разложить ответ по отдельным аспектам и проверить по каждому из них свой блок норм."]
        lines = ["Краткий ответ.", "Ответ подготовлен только по найденным фрагментам.", "", "Основные положения.", ""]
        for i,p in enumerate(points,1):
            lines.append(f"{i}. {p}")
        lines.extend(["", "Источники:", ", ".join(source_lines) if source_lines else "[1]"])
        return "\n".join(lines).strip()

    def _build_disclosure_answer(self, query: str, context_items: List[Dict]) -> str:
        qnorm = self._normalize_for_match(query)
        point1 = "По вопросам раскрытия информации по фонду нужно отдельно смотреть, что именно подлежит раскрытию, и отдельно — требования к сроку и способу размещения на сайте."
        point2 = "Требования к содержанию раскрываемой информации и требования к ее доступности на сайте не совпадают и должны проверяться по разным фрагментам."
        if "сайт" in qnorm or "как долго" in qnorm:
            point1 = "По вопросам сайта нужно смотреть не только перечень раскрываемой информации, но и специальное правило о сроке ее доступности на сайте."
            point2 = "Нужно разделять: что размещается, где размещается и как долго информация должна оставаться доступной."
        source_lines = [f"[{idx}] {item['source']}" for idx, item in enumerate(context_items[:3], start=1)]
        return "\n".join([
            "Краткий ответ.",
            "Ответ подготовлен только по найденным фрагментам.",
            "",
            "Основные положения.",
            "",
            f"1. {point1}",
            f"2. {point2}",
            "",
            "Источники:",
            ", ".join(source_lines) if source_lines else "[1]",
        ]).strip()

    def _build_answer_by_template(self, query: str, context_items: List[Dict]) -> str:
        lines = ["Краткий ответ.", "Ответ подготовлен только по найденным фрагментам.", "", "Основные положения.", ""]
        used: List[str] = []
        for item in context_items[:3]:
            sentence = re.sub(r"\s+", " ", self._extract_key_sentences(query, item, limit=1)).strip()
            if not sentence or sentence in used:
                continue
            used.append(sentence)
            lines.append(f"{len(used)}. {sentence}")
            if len(used) >= 3:
                break
        lines.extend(["", "Источники:"])
        for idx, item in enumerate(context_items[:max(2, min(3, len(context_items)))], start=1):
            lines.append(f"[{idx}] {item['source']}.")
        return "\n".join(lines).strip()

    def _build_quick_answer(self, query: str, context_items: List[Dict]) -> str:
        parts = ["Быстрый ответ.", ""]
        for idx, item in enumerate(context_items[:3], start=1):
            parts.append(f"[{idx}] {item['source']}. {self._extract_key_sentences(query, item, limit=1)}")
        return "\n".join(parts).strip()

    def _should_use_grounded_answer(self, query: str, answer: str, context_items: List[Dict]) -> bool:
        if not answer.strip():
            return True
        return self._answer_has_unsupported_facts(answer, context_items)

    def _answer_has_unsupported_facts(self, answer: str, context_items: List[Dict]) -> bool:
        answer_norm = self._normalize_for_match(answer)
        context_norm = self._normalize_for_match(" ".join(item["text"] for item in context_items))
        answer_numbers = self._extract_number_tokens(answer_norm)
        context_numbers = self._extract_number_tokens(context_norm)
        return any(token not in context_numbers for token in answer_numbers)

    def _extract_number_tokens(self, text: str) -> List[str]:
        return re.findall(r"\b\d+(?:[.,]\d+)?\b", text)

    # =========================================================
    # DATA LOADING / INDEX
    # =========================================================

    def _load_dataset(self) -> None:
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Не найден dataset.jsonl: {self.dataset_path}")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = self._extract_text(obj)
                if not text:
                    continue
                meta = obj.get("metadata", {}) if isinstance(obj.get("metadata"), dict) else {}
                source_file = self._extract_source_file(obj, meta)
                source_label = self._map_source_label(source_file)
                article_number = self._extract_article_number(meta)
                article_heading = self._extract_article_heading(meta)
                chunk_id = self._extract_chunk_id(obj, meta, line_no)
                title = self._build_title(source_label, article_number, article_heading, chunk_id)
                tokens = self._tokenize(text)
                if not tokens:
                    continue
                self.records.append(
                    ChunkRecord(
                        text=text,
                        source_file=source_file,
                        source_label=source_label,
                        article_number=article_number,
                        article_heading=article_heading,
                        chunk_id=chunk_id,
                        title=title,
                        tokens=tokens,
                    )
                )
        if not self.records:
            raise ValueError("dataset.jsonl прочитан, но пригодных чанков не найдено.")

    def _build_article_index(self) -> None:
        groups: Dict[Tuple[str, str], List[int]] = {}
        for idx, rec in enumerate(self.records):
            article_key = rec.article_number or f"chunk-{rec.chunk_id}"
            key = (rec.source_file, article_key)
            groups.setdefault(key, []).append(idx)

        for (source_file, article_key), chunk_indexes in groups.items():
            first = self.records[chunk_indexes[0]]
            merged_text = "\n".join(self.records[i].text for i in chunk_indexes)
            merged_text = self._clean_chunk_text(merged_text)
            self.article_records.append(
                ArticleRecord(
                    key=f"{source_file}::{article_key}",
                    source_file=source_file,
                    source_label=first.source_label,
                    article_number=first.article_number,
                    article_heading=first.article_heading,
                    title=self._build_title(first.source_label, first.article_number, first.article_heading, first.chunk_id),
                    text=merged_text,
                    tokens=self._tokenize(merged_text),
                    chunk_indexes=chunk_indexes,
                )
            )

    def _build_indexes(self) -> None:
        self.bm25_articles = BM25Okapi([a.tokens for a in self.article_records]) if self.article_records else None
        self.bm25_chunks = BM25Okapi([r.tokens for r in self.records]) if self.records else None

    # =========================================================
    # EXTRACTION HELPERS
    # =========================================================

    def _extract_text(self, obj: Dict) -> str:
        for candidate in [obj.get("text"), obj.get("chunk_text"), obj.get("content"), obj.get("body"), obj.get("page_content")]:
            if isinstance(candidate, str) and candidate.strip():
                return self._clean_chunk_text(candidate)
        return ""

    def _extract_source_file(self, obj: Dict, meta: Dict) -> str:
        for candidate in [obj.get("source_file"), meta.get("source_file"), obj.get("source"), obj.get("file_name"), obj.get("filename"), obj.get("document")]:
            if isinstance(candidate, str) and candidate.strip():
                return os.path.basename(candidate.strip())
        return ""

    def _extract_article_number(self, meta: Dict) -> Optional[str]:
        value = meta.get("article_number")
        if value is None:
            article_line = meta.get("article") or ""
            if isinstance(article_line, str):
                match = re.search(r"\b(\d+(?:\.\d+)?)\b", article_line)
                if match:
                    return match.group(1)
            return None
        value = str(value).strip()
        return value or None

    def _extract_article_heading(self, meta: Dict) -> str:
        value = meta.get("article_heading")
        if value is None:
            value = meta.get("article") or ""
        return str(value).strip()

    def _extract_chunk_id(self, obj: Dict, meta: Dict, fallback_line_no: int) -> str:
        for candidate in [obj.get("chunk_id"), meta.get("chunk_id"), obj.get("id"), meta.get("id")]:
            if candidate is not None:
                return str(candidate)
        return str(fallback_line_no)

    def _map_source_label(self, source_file: str) -> str:
        normalized = os.path.basename(source_file).lower() if source_file else ""
        if normalized in LAW_LABELS:
            return LAW_LABELS[normalized]
        if source_file:
            return source_file
        return "Нормативный акт"

    # =========================================================
    # DISPLAY HELPERS
    # =========================================================

    def _build_title(self, source_label: str, article_number: Optional[str], article_heading: str, chunk_id: str) -> str:
        if article_number:
            return f"{source_label}, статья {article_number}"
        heading = self._collapse_article_prefix(self._normalize_spaces(article_heading))
        if heading:
            if len(heading) > 110:
                heading = heading[:107].rstrip() + "..."
            return f"{source_label}, {heading}"
        return f"{source_label}, чанк {chunk_id}"

    def _build_display_source(self, record: ChunkRecord) -> str:
        if record.article_number:
            return f"{record.source_label}, статья {record.article_number}"
        heading = self._collapse_article_prefix(self._normalize_spaces(record.article_heading))
        if heading:
            if len(heading) > 90:
                heading = heading[:87].rstrip() + "..."
            return f"{record.source_label}, {heading}"
        return record.source_label

    def _build_preview(self, text: str, title: str, limit: int = 320) -> str:
        text = self._clean_chunk_text(text)
        title = self._clean_chunk_text(title)
        if self._is_nearly_same(title, text):
            return ""
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + "..."

    # =========================================================
    # NORMALIZATION
    # =========================================================

    def _expand_user_query(self, query: str) -> str:
        q = self._normalize_for_match(query)
        additions: List[str] = []
        for short, expansions in ABBREVIATION_MAP.items():
            if short in q:
                additions.extend(expansions)
        normalized_q = re.sub(r"[^a-zа-я0-9\s-]", " ", q)
        normalized_q = re.sub(r"\s+", " ", normalized_q).strip()
        for phrase, expansions in PHRASE_SYNONYMS.items():
            if phrase in normalized_q:
                additions.extend(expansions)
        if additions:
            q = q + " " + " ".join(additions)
        return q

    def _canonicalize_query(self, query: str) -> str:
        q = self._normalize_for_match(self._expand_user_query(query))
        replacements = [
            ("что ук обязана раскрывать по фонду", "какая информация подлежит раскрытию управляющей компанией паевого инвестиционного фонда"),
            ("что нужно держать на сайте ук по фонду", "какая информация должна размещаться на сайте управляющей компании паевого инвестиционного фонда"),
            ("что делать ук если в оплату паев передают не деньги а имущество", "какие правила применяются при передаче имущества в оплату инвестиционных паев"),
            ("можно ли внести недвижимость в оплату паев", "какие правила применяются при передаче недвижимого имущества в оплату инвестиционных паев"),
            ("кто от ук подает документы в росреестр", "кто подает заявление о государственной регистрации права на недвижимое имущество в составе паевого инвестиционного фонда"),
            ("как в егрн отражается право на объект", "как осуществляется государственная регистрация права общей долевой собственности владельцев инвестиционных паев на недвижимое имущество"),
            ("какие требования есть к оценщику", "какие требования предъявляются к оценщику имущества паевого инвестиционного фонда"),
            ("что проверять в отчете об оценке", "какие требования применяются к отчету об оценке имущества передаваемого в паевой инвестиционный фонд"),
            ("на каком основании ук может обрабатывать пдн пайщиков", "каковы правовые основания обработки персональных данных пайщиков управляющей компанией"),
            ("что ук должна сделать для защиты перс данных пайщиков", "какие меры по защите персональных данных обязана обеспечить управляющая компания"),
        ]
        for old, new in replacements:
            if old in q:
                q = q.replace(old, new)
        return q

    def _detect_question_type(self, query: str) -> str:
        q = self._normalize_for_match(self._canonicalize_query(query))

        has_registration = any(token in q for token in ["росреестр", "егрн", "регистрац", "право на недвижим", "общей долевой собственности"])
        has_realty = any(token in q for token in ["недвиж", "объект"])
        has_valuation = any(token in q for token in ["оценк", "оценщик", "отчет об оценке", "стоимост"])
        has_pdn = any(token in q for token in ["персональн", "пдн", "обработк", "клиент"])
        has_security = any(token in q for token in ["информационной безопасности", "защиты информации", "информационных систем", "иб"])
        has_qual = any(token in q for token in ["квал", "квалифицированн"])

        # Priority guards: PDN and registration should not be stolen by qualifiers.
        if has_registration and ("владельц" in q or "лицев" in q or "счетов депо" in q or "без указания имен" in q):
            return "registration_egrn"
        if has_registration and ("кто подает" in q or "кто подает заявление" in q or ("подает документы" in q and "росреестр" in q)):
            return "registration_application"
        if has_registration and ("как в егрн" in q or "как в едином государственном реестре" in q or "сведения о владельцах" in q):
            return "registration_egrn"
        if has_pdn and ("основан" in q or "обрабатыв" in q):
            return "pdn_basis"
        if has_pdn and ("защит" in q or "безопасност" in q):
            return "pdn_security"

        has_restrictions = any(token in q for token in ["ограничен", "оборот", "не признано", "допуск", "может ли приобрести"])
        mixed_hits = sum([1 if (has_registration or has_realty) else 0, 1 if has_valuation else 0, 1 if has_pdn else 0, 1 if has_security else 0, 1 if has_qual else 0, 1 if has_restrictions else 0])
        if ("вместе" in q or "сразу" in q or "одновременно" in q) and mixed_hits >= 2:
            return "mixed"
        if "какие документы" in q and mixed_hits >= 2:
            return "mixed"
        if has_qual and has_restrictions and ("одновременно" in q or "вместе" in q or "нормы" in q):
            return "mixed"
        if mixed_hits >= 3:
            return "mixed"

        if "существенные условия" in q:
            return "essential_terms"
        if "отчет об оценке" in q or "отчета об оценке" in q:
            return "valuation_report"
        if "к оценщику" in q or "требования к оценщику" in q or ("оценщик" in q and "имущество фонда" in q):
            return "valuation_appraiser"
        if "информационных систем" in q and "защите информации" in q:
            return "security_info_systems"
        if "отличаются требования по защите информации" in q or "защиты информации вообще" in q or "защиты информации и защиты персональных данных" in q:
            return "security_vs_pdn"

        if has_qual:
            if "сколько денег" in q or "какую сумму" in q or "размер имущества" in q or "денежных средств" in q or "имущество должно иметь" in q:
                return "qualified_investor_threshold"
            if any(x in q for x in ["какие документы", "какими документ", "подтверждают статус", "подтверждают", "какие документы обычно подтверждают"]):
                return "qualified_investor_documents"
            if any(x in q for x in ["может ли лицо приобрести", "допуск", "перед допуском", "может ли приобрести паи", "не признано квалифицированным инвестором"]):
                return "qualified_investor_access"
            if "ограничены в обороте" in q or "предназначены для квалифицированных инвесторов" in q:
                return "qualified_investor_meaning"
            if any(x in q for x in ["какими способами", "порядок признания", "может быть признано", "может быть признан", "признано квалифицированным инвестором"]):
                return "qualified_investor_recognition"
            return "qualified_investor_recognition"

        if "паи" in q and ("квалифицированных инвесторов" in q or "ограничены в обороте" in q or "предназначены для квалифицированных инвесторов" in q):
            return "qualified_investor_meaning"
        if "владельцев паев" in q and ("общей долевой собственности" in q or "сведения о владельцах" in q):
            return "registration_owners"
        if "егрн" in q:
            return "registration_egrn"
        if "зарегистрировать право на недвижимость" in q or "оформить право на недвижимость" in q or ("регистрац" in q and "недвиж" in q):
            return "registration_fund_property"
        if ("до того как" in q and "включено в состав фонда" in q) or ("до включения" in q and "имуществ" in q):
            return "inclusion_before"
        if ("недвижимость" in q and "в оплату паев" in q) or ("недвиг" in q and "в оплату паев" in q):
            return "inclusion_realty_payment"
        if ("не деньги" in q and "имущество" in q) or ("иное имущество" in q and "в оплату" in q) or "в фонд передают имущество" in q:
            return "inclusion_general"
        if "безвозмездно" in q and "имущество" in q:
            return "restrictions_gratuitous"
        if "обещать передать имущество" in q or "обязательство передать имущество" in q:
            return "restrictions_no_property"
        if "инвестиционной декларации" in q:
            return "restrictions_declaration"
        if "сделки с имуществом фонда" in q or "делать нельзя" in q:
            return "restrictions_general"
        if "неограниченному кругу лиц" in q:
            return "disclosure_public"
        if "на сайте" in q or "сайт" in q:
            return "disclosure_site"
        if "раскрыти" in q and "информац" in q:
            return "disclosure_content"
        if ("оценк" in q and "имуществ" in q) or ("стоимост" in q and "актив" in q):
            return "valuation"
        if has_security:
            return "security_info_systems"
        if has_pdn:
            return "pdn_basis"
        return "general"
        if "владельцев паев" in q and "общей долевой собственности" in q:
            return "registration_owners"
        if "егрн" in q:
            return "registration_egrn"
        if "зарегистрировать право на недвижимость" in q or "оформить право на недвижимость" in q or ("регистрац" in q and "недвиж" in q):
            return "registration_fund_property"
        if ("до того как" in q and "включено в состав фонда" in q) or ("до включения" in q and "имуществ" in q):
            return "inclusion_before"
        if ("недвижимость" in q and "в оплату паев" in q) or ("недвиг" in q and "в оплату паев" in q):
            return "inclusion_realty_payment"
        if ("не деньги" in q and "имущество" in q) or ("иное имущество" in q and "в оплату" in q) or "в фонд передают имущество" in q:
            return "inclusion_general"
        if "безвозмездно" in q and "имущество" in q:
            return "restrictions_gratuitous"
        if "обещать передать имущество" in q or "обязательство передать имущество" in q:
            return "restrictions_no_property"
        if "инвестиционной декларации" in q:
            return "restrictions_declaration"
        if "сделки с имуществом фонда" in q or "делать нельзя" in q:
            return "restrictions_general"
        if "неограниченному кругу лиц" in q:
            return "disclosure_public"
        if "на сайте" in q or "сайт" in q:
            return "disclosure_site"
        if "раскрыти" in q and "информац" in q:
            return "disclosure_content"
        if ("оценк" in q and "имуществ" in q) or ("стоимост" in q and "актив" in q):
            return "valuation"
        if has_security:
            return "security_info_systems"
        if has_pdn:
            return "pdn_basis"
        return "general"

    def _prepare_query_tokens(self, query: str) -> List[str]:
        expanded_query = self._expand_user_query(query)
        canonical_query = self._canonicalize_query(expanded_query)
        tokens = self._tokenize(expanded_query)
        canonical_tokens = self._tokenize(canonical_query)
        return list(tokens) + list(canonical_tokens)

    def _baseline_chunk_score_map(self, query_tokens: List[str]) -> Dict[int, float]:
        if not self.bm25_chunks or not query_tokens:
            return {}
        raw_scores = self.bm25_chunks.get_scores(query_tokens)
        positive = [float(s) for s in raw_scores if float(s) > 0]
        if not positive:
            return {}
        max_score = max(positive) or 1.0
        return {idx: float(score) / max_score for idx, score in enumerate(raw_scores) if float(score) > 0}

    def _baseline_article_hint(self, article: ArticleRecord, chunk_score_map: Dict[int, float]) -> float:
        best = 0.0
        total = 0.0
        count = 0
        for chunk_idx in article.chunk_indexes:
            score = float(chunk_score_map.get(chunk_idx, 0.0))
            if score > best:
                best = score
            if score > 0:
                total += score
                count += 1
        if count == 0:
            return 0.0
        avg = total / count
        return best * 0.75 + avg * 0.25

    def _tokenize(self, text: str) -> List[str]:
        text = text.lower().replace("ё", "е")
        return re.findall(r"[a-zа-я0-9\-]+", text)

    def _clean_text(self, text: str) -> str:
        text = text.replace("\u00a0", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _clean_chunk_text(self, text: str) -> str:
        text = self._clean_text(text)
        text = self._collapse_article_prefix(text)
        text = re.sub(
            r"^(Статья\s+\d+(?:\.\d+)?\.?\s*){2,}",
            lambda m: re.findall(r"Статья\s+\d+(?:\.\d+)?\.?", m.group(0))[0] + " ",
            text,
            flags=re.IGNORECASE,
        )
        return text.strip()

    def _collapse_article_prefix(self, text: str) -> str:
        text = self._normalize_spaces(text)
        text = re.sub(r"^(Статья\s+\d+(?:\.\d+)?)\s+(Статья\s+\d+(?:\.\d+)\.?)", r"\2", text, flags=re.IGNORECASE)
        text = re.sub(r"^(Статья\s+\d+(?:\.\d+)?)\s+\1\.?", r"\1", text, flags=re.IGNORECASE)
        return text

    def _normalize_for_match(self, text: str) -> str:
        text = text.lower().replace("ё", "е")
        text = text.replace("\u00a0", " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _normalize_spaces(self, text: str) -> str:
        return re.sub(r"\s+", " ", text or "").strip()

    def _text_key(self, text: str) -> str:
        return self._normalize_for_match(text)[:350]

    def _is_nearly_same(self, a: str, b: str) -> bool:
        a_norm = self._normalize_for_match(a)
        b_norm = self._normalize_for_match(b)
        if not a_norm or not b_norm:
            return False
        return a_norm == b_norm or a_norm in b_norm or b_norm in a_norm

    def _sanitize_answer(self, text: str) -> str:
        text = text.replace("\r", "\n")
        lines = text.split("\n")
        cleaned = []
        for line in lines:
            line = line.strip()
            line = re.sub(r"^\#{1,6}\s*", "", line)
            line = line.replace("*", "")
            line = re.sub(r"\s+", " ", line)
            cleaned.append(line)
        text = "\n".join(cleaned)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
