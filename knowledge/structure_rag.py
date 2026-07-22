"""
StructureRAG — семантический поиск по корпусу реальных структур osu.ai
(~16 500 ванильных Structure NBT). Зеркалит паттерн BlockDatabase (block_db.py):
PersistentClient ChromaDB, синглтон, батчи по 100, hnsw:space=cosine, защита от
протухшего индекса.

Ключевое отличие от block_db: эмбеддер МНОГОЯЗЫЧНЫЙ
(paraphrase-multilingual-MiniLM-L12-v2 по умолчанию). Датасет двуязычный
(97% EN, 3% RU), а запросы пользователь пишет по-русски — англоцентричная
DefaultEmbeddingFunction тут не годится. Многоязычная модель снимает
необходимость переводить датасет.

Ингест идёт ПРЯМО из _index.jsonl (отдельный prepare-скрипт не нужен): индексируются
только промты (document=prompt), сами .nbt при ингесте НЕ читаются — иначе 16k
файлов сделали бы ингест очень медленным. .nbt читается позже, при размещении.

Запуск ингеста один раз перед использованием:
    python -m knowledge.structure_rag --ingest --index <путь к _index.jsonl>
    # (или задайте OSU_INDEX_PATH; первый search() построит индекс автоматически)
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Iterator

# sentence-transformers тянет transformers, который при импорте автодетектит
# TensorFlow. Если в окружении стоит Keras 3 (как на этой машине — от других задач),
# импорт transformers падает. Отключаем TF-ветку ТОЛЬКО для нашего процесса —
# чужой TF/Keras не трогаем. setdefault: не перетираем явный выбор пользователя.
os.environ.setdefault("USE_TF", "0")

from config import config, enable_hf_offline_if_cached

# Если модель уже в кэше — отключаем онлайн-проверки обновлений HF ДО импорта
# chromadb/huggingface_hub (иначе при плохой сети старт висит на HEAD-ретраях).
enable_hf_offline_if_cached(config.dataset.embed_model)

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).parent


def _resolve_chroma_dir() -> Path:
    """Каталог кэша ChromaDB для индекса структур.

    По умолчанию — ВНЕ OneDrive (%LOCALAPPDATA%\\promptcraft). OneDrive синхронизирует и
    блокирует бинарные файлы hnsw-сегментов ChromaDB, из-за чего индекс портится
    («Error loading hnsw index») и пересобирается на каждом запуске — для 16k
    структур это минуты. Переопределяется переменной окружения STRUCTURE_CHROMA_DIR.
    """
    override = os.environ.get("STRUCTURE_CHROMA_DIR")
    if override:
        return Path(override) / "chroma_structures"
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
    if base:
        return Path(base) / "promptcraft" / "chroma_structures"
    return _THIS_DIR / ".cache" / "chroma_structures"


CHROMA_DB_PATH = _resolve_chroma_dir()

# Синглтон
_instance: Optional["StructureRAG"] = None


def get_structure_rag() -> "StructureRAG":
    """Получить синглтон RAG по датасету структур."""
    global _instance
    if _instance is None:
        _instance = StructureRAG()
        _instance.ensure_ready()
    return _instance


class StructureRAG:
    """
    Векторный поиск структур по текстовому описанию (промту автора).

    Хранит ~16 500 промтов из _index.jsonl. По запросу возвращает кандидатов
    с метаданными (id, nbt_file, prompt, distance); сам .nbt подгружается отдельно.
    """

    COLLECTION_NAME = "osu_structures"
    BATCH_SIZE = 100

    def __init__(self, index_path: Optional[str] = None):
        # путь к _index.jsonl: приоритет у явного аргумента, иначе из config/ENV
        raw = index_path if index_path is not None else config.dataset.index_path
        self._index_path: Optional[Path] = Path(raw) if raw else None

        self._model_name = config.dataset.embed_model
        # модели семейства e5 требуют префиксов query:/passage:
        self._is_e5 = "e5" in self._model_name.lower()

        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._ef = None
        self._ready = False
        self._rebuilt = False  # для тестов/диагностики: пересобирался ли индекс

    # ------------------------------------------------------------------ setup
    def _make_embedding_function(self):
        """Создать многоязычный sentence-transformers эмбеддер.

        Вынесено в отдельный метод, чтобы тесты подменяли его заглушкой и не
        качали модель. Одна и та же ef используется и при создании, и при чтении
        коллекции — иначе ChromaDB падает/мусорит.
        """
        return SentenceTransformerEmbeddingFunction(model_name=self._model_name)

    def ensure_ready(self):
        """Инициализировать RAG если ещё не готов (строит индекс при необходимости)."""
        if self._ready:
            return

        if self._index_path is None or not self._index_path.exists():
            logger.warning(
                "StructureRAG: индекс датасета не найден (OSU_INDEX_PATH не задан "
                "или файл отсутствует) — поиск по датасету недоступен"
            )
            self._ready = True  # работаем без БД, search() вернёт []
            return

        CHROMA_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._ef = self._make_embedding_function()
        self._client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

        # Защита от протухшего индекса (как в block_db): если число
        # проиндексированных != числу валидных строк в _index.jsonl — пересобрать.
        expected = self._count_valid()
        existing = [c.name for c in self._client.list_collections()]
        needs_rebuild = self.COLLECTION_NAME not in existing

        if not needs_rebuild:
            try:
                self._collection = self._client.get_collection(
                    name=self.COLLECTION_NAME,
                    embedding_function=self._ef,
                )
                indexed = self._collection.count()
                if indexed != expected:
                    logger.info(
                        f"StructureRAG: индекс устарел "
                        f"({indexed} проиндексировано, в источнике {expected}) — пересобираем"
                    )
                    needs_rebuild = True
                else:
                    logger.info(f"StructureRAG: загружена из кэша ({indexed} структур)")
            except Exception as e:
                logger.warning(f"StructureRAG: индекс повреждён ({e}), пересобираем...")
                needs_rebuild = True

        if needs_rebuild:
            logger.info(f"StructureRAG: строим индекс из {self._index_path} ...")
            self._rebuild_collection()
            logger.info(f"StructureRAG: проиндексировано {self._collection.count()} структур")

        self._ready = True

    def ingest(self, limit: Optional[int] = None) -> int:
        """Принудительно (пере)собрать индекс. Возвращает число проиндексированных.

        limit — индексировать только первые N валидных записей (быстрая отладка).
        """
        if self._index_path is None or not self._index_path.exists():
            raise FileNotFoundError(
                f"_index.jsonl не найден: {self._index_path}. "
                f"Задайте OSU_INDEX_PATH или передайте index_path."
            )
        CHROMA_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        if self._ef is None:
            self._ef = self._make_embedding_function()
        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
        self._rebuild_collection(limit=limit)
        self._ready = True
        return self._collection.count()

    # ----------------------------------------------------------------- ingest
    def _rebuild_collection(self, limit: Optional[int] = None):
        """Удалить коллекцию (если есть) и собрать индекс заново."""
        try:
            self._client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass  # коллекции могло и не быть — это нормально
        self._collection = self._client.create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._index_records(limit=limit)
        self._rebuilt = True

    def _iter_valid_records(self, limit: Optional[int] = None) -> Iterator[dict]:
        """Итерировать валидные записи _index.jsonl.

        Пропускаются: битый JSON, пустые/из одних пробелов промты, записи без
        id/nbt_file, повторяющиеся id (берётся первый). Единственный источник
        правды и для подсчёта (_count_valid), и для ингеста — поэтому count
        всегда совпадает с числом фактически добавленных.
        """
        seen: set[str] = set()
        n = 0
        with open(self._index_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rid = rec.get("id")
                nbt_file = rec.get("nbt_file")
                prompt = (rec.get("prompt") or "").strip()
                if not rid or not nbt_file or not prompt:
                    continue
                if rid in seen:
                    continue
                seen.add(rid)
                yield {"id": rid, "nbt_file": nbt_file, "prompt": prompt}
                n += 1
                if limit is not None and n >= limit:
                    return

    def _count_valid(self, limit: Optional[int] = None) -> int:
        return sum(1 for _ in self._iter_valid_records(limit=limit))

    def _index_records(self, limit: Optional[int] = None):
        """Проиндексировать промты батчами по 100."""
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []
        total = 0

        def _flush():
            if ids:
                self._collection.add(ids=ids, documents=documents, metadatas=metadatas)
                ids.clear()
                documents.clear()
                metadatas.clear()

        for rec in self._iter_valid_records(limit=limit):
            ids.append(rec["id"])
            documents.append(self._doc_text(rec["prompt"]))
            metadatas.append({
                "id": rec["id"],
                "nbt_file": rec["nbt_file"],
                "prompt": rec["prompt"],
            })
            total += 1
            if len(ids) >= self.BATCH_SIZE:
                _flush()
                if total % 1000 == 0:
                    logger.info(f"StructureRAG: проиндексировано {total} структур...")
        _flush()

    # ----------------------------------------------------------- text helpers
    def _doc_text(self, prompt: str) -> str:
        """Текст документа для эмбеддинга (с префиксом passage: для e5)."""
        return f"passage: {prompt}" if self._is_e5 else prompt

    def _query_text(self, query: str) -> str:
        """Текст запроса для эмбеддинга (с префиксом query: для e5)."""
        return f"query: {query}" if self._is_e5 else query

    # ----------------------------------------------------------------- search
    def search(self, query: str, n: int = 5) -> list[dict]:
        """Семантический поиск структур.

        Returns:
            [{"id", "nbt_file", "prompt", "distance"}, ...] — пусто, если индекса нет.
        """
        if not self._ready or self._collection is None:
            return []
        count = self._collection.count()
        if count == 0:
            return []
        try:
            results = self._collection.query(
                query_texts=[self._query_text(query)],
                n_results=min(n, count),
                include=["metadatas", "distances"],
            )
        except Exception as e:
            logger.warning(f"StructureRAG.search error: {e}")
            return []

        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        out = []
        for meta, dist in zip(metadatas, distances):
            out.append({
                "id": meta.get("id", ""),
                "nbt_file": meta.get("nbt_file", ""),
                "prompt": meta.get("prompt", ""),
                "distance": dist,
            })
        return out

    # ------------------------------------------------------------------ props
    @property
    def is_ready(self) -> bool:
        return self._ready

    def count(self) -> int:
        if self._collection is None:
            return 0
        return self._collection.count()


# ---------------------------------------------------------------------------
# CLI: однократный ингест
#   python -m knowledge.structure_rag --ingest --index <путь к _index.jsonl> [--limit N]
# ---------------------------------------------------------------------------
def _main():
    import sys
    import argparse

    # Windows-консоль часто в cp1251 — промты структур содержат символы вне неё
    # (эмодзи/CJK). Печатаем в utf-8 с заменой, чтобы вывод не падал на UnicodeEncodeError.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ингест корпуса структур osu.ai в ChromaDB")
    parser.add_argument("--ingest", action="store_true", help="(пере)собрать индекс")
    parser.add_argument("--index", default="", help="путь к _index.jsonl (иначе из OSU_INDEX_PATH)")
    parser.add_argument("--limit", type=int, default=None, help="индексировать только первые N (отладка)")
    parser.add_argument("--query", default="", help="тестовый поиск после ингеста")
    args = parser.parse_args()

    rag = StructureRAG(index_path=args.index or None)

    if args.ingest:
        n = rag.ingest(limit=args.limit)
        print(f"Готово: проиндексировано {n} структур.")
    else:
        rag.ensure_ready()
        print(f"Индекс готов: {rag.count()} структур.")

    if args.query:
        for i, r in enumerate(rag.search(args.query, n=5), 1):
            print(f"  {i}. [{r['distance']:.3f}] {r['id']} — {r['prompt'][:70]}")


if __name__ == "__main__":
    _main()
