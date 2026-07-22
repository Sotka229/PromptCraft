"""
Тесты ядра StructureRAG (knowledge/structure_rag.py).

ChromaDB и embedding-функция подменяются заглушками из conftest
(фикстура `patched_structure_rag`), поэтому ни сети, ни 470-МБ модели не нужно.
"""

import json

import pytest


def _write_index(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


_RECORDS = [
    {"id": "a", "user_id": "u", "prompt": "medieval castle with stone towers", "nbt_file": "a.nbt"},
    {"id": "b", "user_id": "u", "prompt": "small cozy wooden house", "nbt_file": "b.nbt"},
    {"id": "c", "user_id": "u", "prompt": "   ", "nbt_file": "c.nbt"},          # пустой промт → пропуск
    {"id": "d", "user_id": "u", "prompt": "modern glass skyscraper", "nbt_file": "d.nbt"},
    {"id": "a", "user_id": "u", "prompt": "duplicate id, must be skipped", "nbt_file": "a2.nbt"},  # дубль id
]


def _build(srag, tmp_path, records=_RECORDS):
    p = tmp_path / "_index.jsonl"
    _write_index(p, records)
    rag = srag.StructureRAG(index_path=str(p))
    rag.ensure_ready()
    return rag, p


def test_ingest_skips_empty_and_duplicates(patched_structure_rag, tmp_path):
    rag, _ = _build(patched_structure_rag, tmp_path)
    # 3 валидных уникальных промта (c пустой, второй "a" — дубль)
    assert rag.count() == 3


def test_search_returns_expected_fields(patched_structure_rag, tmp_path):
    rag, _ = _build(patched_structure_rag, tmp_path)
    results = rag.search("castle", n=5)
    assert results, "ожидался хотя бы один результат"
    top = results[0]
    assert set(top.keys()) >= {"id", "nbt_file", "prompt", "distance"}
    # лучший кандидат для 'castle' — запись a
    assert top["id"] == "a"
    assert top["nbt_file"] == "a.nbt"
    assert top["prompt"].startswith("medieval castle")


def test_search_respects_n(patched_structure_rag, tmp_path):
    rag, _ = _build(patched_structure_rag, tmp_path)
    assert len(rag.search("house", n=1)) == 1
    assert len(rag.search("anything", n=10)) == 3  # всего 3 документа


def test_missing_index_means_not_indexed(patched_structure_rag, tmp_path):
    rag = patched_structure_rag.StructureRAG(index_path=str(tmp_path / "nope.jsonl"))
    rag.ensure_ready()
    assert rag.is_ready
    assert rag.count() == 0
    assert rag.search("castle") == []


def test_loads_from_cache_without_rebuild(patched_structure_rag, tmp_path):
    """Второй экземпляр с тем же кэшем и тем же индексом НЕ должен пересобирать."""
    rag1, p = _build(patched_structure_rag, tmp_path)
    assert rag1._rebuilt is True

    rag2 = patched_structure_rag.StructureRAG(index_path=str(p))
    rag2.ensure_ready()
    assert rag2._rebuilt is False         # взято из кэша
    assert rag2.count() == 3


def test_stale_index_triggers_rebuild(patched_structure_rag, tmp_path):
    """Если число валидных строк изменилось — индекс пересобирается."""
    rag1, p = _build(patched_structure_rag, tmp_path)
    assert rag1.count() == 3

    # добавляем ещё одну валидную запись
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": "e", "prompt": "desert pyramid", "nbt_file": "e.nbt"}) + "\n")

    rag2 = patched_structure_rag.StructureRAG(index_path=str(p))
    rag2.ensure_ready()
    assert rag2._rebuilt is True
    assert rag2.count() == 4


def test_ingest_limit(patched_structure_rag, tmp_path):
    p = tmp_path / "_index.jsonl"
    _write_index(p, _RECORDS)
    rag = patched_structure_rag.StructureRAG(index_path=str(p))
    rag.ingest(limit=1)
    assert rag.count() == 1


def test_chroma_dir_is_outside_onedrive(monkeypatch):
    """Кэш индекса по умолчанию — вне OneDrive (в LOCALAPPDATA), иначе синхронизация
    OneDrive портит hnsw-файлы и индекс пересобирается каждый запуск.
    Переопределяется переменной STRUCTURE_CHROMA_DIR."""
    import knowledge.structure_rag as srag

    monkeypatch.setenv("STRUCTURE_CHROMA_DIR", "D:/custom_cache")
    p = srag._resolve_chroma_dir()
    assert p.name == "chroma_structures"
    assert "custom_cache" in str(p)

    monkeypatch.delenv("STRUCTURE_CHROMA_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", "C:/Users/x/AppData/Local")
    p2 = srag._resolve_chroma_dir()
    assert p2.name == "chroma_structures"
    assert "AppData" in str(p2)
    assert "OneDrive" not in str(p2)


def test_module_disables_tf_branch():
    """structure_rag должен выставить USE_TF=0 при импорте (иначе transformers падает
    на Keras 3 в окружениях с TensorFlow)."""
    import os
    import knowledge.structure_rag  # noqa: F401  (импорт ради сайд-эффекта)
    assert os.environ.get("USE_TF") == "0"


def test_e5_prefixes(patched_structure_rag):
    """Для моделей семейства e5 к запросу/документу добавляются префиксы."""
    rag = patched_structure_rag.StructureRAG(index_path="ignored")
    rag._is_e5 = True
    assert rag._query_text("castle") == "query: castle"
    assert rag._doc_text("castle") == "passage: castle"

    rag._is_e5 = False
    assert rag._query_text("castle") == "castle"
    assert rag._doc_text("castle") == "castle"
