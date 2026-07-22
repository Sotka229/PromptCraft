"""
Общая инфраструктура тестов.

1. Добавляет корень пакета (promptcraft/promptcraft) в sys.path — так тесты импортируют
   `config`, `knowledge`, `validator` и т.д. так же, как это делает main.py.
2. Предоставляет лёгкие заглушки ChromaDB и embedding-функции, чтобы тесты
   StructureRAG не качали 470-МБ модель и не ходили в сеть. Заглушка эмулирует
   ровно тот кусок API ChromaDB, который использует код (list_collections /
   get_collection / create_collection / delete_collection + count/add/query).
"""

import sys
from pathlib import Path

import pytest

# --- sys.path: корень пакета на один уровень выше каталога tests/ ---
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))


# ---------------------------------------------------------------------------
# Заглушки ChromaDB
# ---------------------------------------------------------------------------
class FakeCollection:
    """Минимальная коллекция: хранит документы и ранжирует их по лексическому
    пересечению с запросом (чем больше общих слов — тем меньше distance).

    Этого достаточно, чтобы детерминированно проверить порядок и поля поиска
    без настоящих эмбеддингов.
    """

    def __init__(self, name, embedding_function=None, metadata=None):
        self.name = name
        self.embedding_function = embedding_function
        self.metadata = metadata or {}
        self._ids: list[str] = []
        self._docs: list[str] = []
        self._metas: list[dict] = []

    def count(self) -> int:
        return len(self._ids)

    def add(self, ids, documents, metadatas):
        self._ids.extend(ids)
        self._docs.extend(documents)
        self._metas.extend(metadatas)

    def query(self, query_texts, n_results, include=None):
        query = (query_texts[0] if query_texts else "").lower()
        qwords = set(query.split())
        scored = []
        for i, doc in enumerate(self._docs):
            dwords = set(doc.lower().split())
            overlap = len(qwords & dwords)
            distance = 1.0 - (overlap / (len(qwords) or 1))
            scored.append((distance, i))
        # по возрастанию distance, при равенстве — по порядку вставки
        scored.sort(key=lambda t: (t[0], t[1]))
        scored = scored[: max(0, n_results)]
        return {
            "ids": [[self._ids[i] for _, i in scored]],
            "documents": [[self._docs[i] for _, i in scored]],
            "metadatas": [[self._metas[i] for _, i in scored]],
            "distances": [[d for d, _ in scored]],
        }


class FakeChromaClient:
    """In-memory клиент: эмулирует PersistentClient(path=...).

    Коллекции хранятся в реестре по пути — два клиента с одним path видят одни и
    те же коллекции (как настоящий PersistentClient на диске). Это позволяет
    тестировать ветки «загрузка из кэша» и «пересборка протухшего индекса».
    """

    _REGISTRY: dict[str, dict[str, "FakeCollection"]] = {}

    def __init__(self, path=None):
        self.path = str(path)
        self._collections = FakeChromaClient._REGISTRY.setdefault(self.path, {})

    def list_collections(self):
        return list(self._collections.values())

    def get_collection(self, name, embedding_function=None):
        if name not in self._collections:
            raise ValueError(f"Collection {name} does not exist")
        col = self._collections[name]
        if embedding_function is not None:
            col.embedding_function = embedding_function
        return col

    def create_collection(self, name, embedding_function=None, metadata=None):
        col = FakeCollection(name, embedding_function, metadata)
        self._collections[name] = col
        return col

    def delete_collection(self, name):
        self._collections.pop(name, None)


@pytest.fixture
def patched_structure_rag(monkeypatch):
    """Подменяет в structure_rag настоящий ChromaDB на FakeChromaClient и
    embedding-функцию на лёгкий объект-заглушку. Возвращает модуль structure_rag
    и сбрасывает его синглтон, чтобы тесты не влияли друг на друга.
    """
    import knowledge.structure_rag as srag

    FakeChromaClient._REGISTRY.clear()  # изоляция между тестами
    monkeypatch.setattr(srag.chromadb, "PersistentClient", FakeChromaClient)
    # не создаём настоящую SentenceTransformer-модель
    monkeypatch.setattr(
        srag.StructureRAG, "_make_embedding_function", lambda self: object()
    )
    monkeypatch.setattr(srag, "_instance", None, raising=False)
    return srag
