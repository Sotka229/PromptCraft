"""
Интеграционный тест на РЕАЛЬНЫХ данных датасета (opt-in).

Пропускается, если не заданы OSU_INDEX_PATH / OSU_DATASET_DIR — поэтому обычный
`pytest tests/` остаётся герметичным. Когда переменные заданы, тест прогоняет
настоящий конвейер: парсинг _index.jsonl → ингест в ChromaDB → поиск → загрузка
реального .nbt верхнего кандидата.

Чтобы не качать 470-МБ многоязычную модель и не засорять рабочий кэш, используется
лёгкий встроенный DefaultEmbeddingFunction и временный путь ChromaDB. Это проверяет
ровно ту же обвязку (ingest/search/load), что и в продакшене; в проде отличается
лишь сама модель эмбеддингов (многоязычная).
"""

import os
from pathlib import Path

import pytest

INDEX = os.environ.get("OSU_INDEX_PATH", "")
DATADIR = os.environ.get("OSU_DATASET_DIR", "")

pytestmark = pytest.mark.skipif(
    not (INDEX and Path(INDEX).exists() and DATADIR and Path(DATADIR).exists()),
    reason="OSU_INDEX_PATH/OSU_DATASET_DIR не заданы — интеграционный тест пропущен",
)


def test_real_ingest_search_and_load(tmp_path, monkeypatch):
    import knowledge.structure_rag as srag
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    from knowledge.structure_nbt import load_structure_nbt

    monkeypatch.setattr(srag, "CHROMA_DB_PATH", tmp_path / "chroma")
    monkeypatch.setattr(
        srag.StructureRAG, "_make_embedding_function",
        lambda self: DefaultEmbeddingFunction(),
    )

    rag = srag.StructureRAG(index_path=INDEX)
    n = rag.ingest(limit=200)
    assert n == 200
    assert rag.count() == 200

    results = rag.search("house", n=5)
    assert results
    for r in results:
        assert {"id", "nbt_file", "prompt", "distance"} <= set(r)

    # верхний кандидат должен реально загружаться из датасета
    top = results[0]
    blocks = load_structure_nbt(Path(DATADIR) / top["nbt_file"])
    assert len(blocks) > 0
    assert all(name.startswith("minecraft:") for *_xyz, name in blocks[:50])
