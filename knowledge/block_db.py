"""
BlockDatabase - векторная база данных блоков Minecraft 1.21.

Источник данных: PrismarineJS/minecraft-data (MIT License)
  https://github.com/PrismarineJS/minecraft-data/blob/master/data/pc/1.21/blocks.json

При первом запуске:
  1. Скачивает blocks.json (~150KB) с GitHub
  2. Загружает ONNX модель для embeddings (~23MB, однократно)
  3. Строит ChromaDB индекс (~800 блоков)
  Всё кэшируется локально, повторные запуски мгновенны.

Использование:
    db = get_block_db()
    blocks = db.search("shiny metallic block", n=8)
    all_names = db.get_all_names()
"""

import os

# sentence-transformers тянет transformers, который при импорте автодетектит
# TensorFlow; при Keras 3 в окружении (от других задач) импорт падает. Отключаем
# TF-ветку только для нашего процесса. setdefault — не перетираем явный выбор.
# (Тот же приём в structure_rag.py.)
os.environ.setdefault("USE_TF", "0")

from config import config, enable_hf_offline_if_cached

# Если многоязычная модель уже в кэше — отключаем онлайн-проверки обновлений HF
# ДО импорта chromadb/huggingface_hub. Иначе при плохой сети старт висит на
# HEAD-ретраях к huggingface.co (ReadTimeoutError ... Retrying [Retry 1/5]),
# хотя модель уже скачана. Первую загрузку (модели ещё нет) не ломает.
enable_hf_offline_if_cached(config.dataset.embed_model)

import json
import logging
from pathlib import Path
from typing import Optional

import httpx
import chromadb
from chromadb.utils.embedding_functions import (
    DefaultEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)

logger = logging.getLogger(__name__)

# URL blocks.json от PrismarineJS для Minecraft 1.21
BLOCKS_JSON_URL = (
    "https://raw.githubusercontent.com/PrismarineJS/minecraft-data"
    "/master/data/pc/1.21.1/blocks.json"
)

# Локальный кэш — рядом с этим файлом
_THIS_DIR = Path(__file__).parent
CACHE_DIR = _THIS_DIR / ".cache"
BLOCKS_CACHE_PATH = CACHE_DIR / "blocks_1.21.json"


def _resolve_blocks_chroma_dir() -> Path:
    """Каталог кэша ChromaDB для индекса блоков.

    По умолчанию — ВНЕ OneDrive (%LOCALAPPDATA%\\promptcraft). OneDrive
    синхронизирует и блокирует бинарные hnsw-сегменты ChromaDB, из-за чего индекс
    портится («Error loading hnsw index») и пересобирается при каждом запуске.
    Тот же приём уже применён в structure_rag.py. Переопределяется переменной
    окружения BLOCKS_CHROMA_DIR.
    """
    override = os.environ.get("BLOCKS_CHROMA_DIR")
    if override:
        return Path(override) / "chroma_blocks"
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
    if base:
        return Path(base) / "promptcraft" / "chroma_blocks"
    return CACHE_DIR / "chroma_blocks"


CHROMA_DB_PATH = _resolve_blocks_chroma_dir()

# Синглтон
_instance: Optional["BlockDatabase"] = None


def get_block_db() -> "BlockDatabase":
    """Получить синглтон базы данных блоков."""
    global _instance
    if _instance is None:
        _instance = BlockDatabase()
        _instance.ensure_ready()
    return _instance


class BlockDatabase:
    """
    Векторная база данных блоков Minecraft.
    
    Хранит все ~800 блоков из PrismarineJS/minecraft-data с метаданными.
    Позволяет делать семантический поиск для RAG в LLM промптах.
    """

    COLLECTION_NAME = "minecraft_blocks_1_21"

    def __init__(self):
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._all_names: Optional[set[str]] = None
        self._ready = False
        self._ef = None
        self._ef_sig: str = ""

    def _make_embedding_function(self):
        """Многоязычный эмбеддер (paraphrase-multilingual-MiniLM-L12-v2), чтобы
        русские запросы находили правильные блоки. Англоязычная
        DefaultEmbeddingFunction (all-MiniLM-L6-v2) на кириллице выдаёт мусор
        (вода→terracotta, золото→concrete). При недоступности модели (офлайн / не
        скачана) — откат на DefaultEmbeddingFunction, чтобы приложение работало
        (для русского качество хуже, но не падаем).

        Возвращает (ef, signature). signature пишется в метаданные коллекции —
        при смене эмбеддера индекс пересобирается (старые векторы несовместимы).
        """
        model_name = config.dataset.embed_model
        try:
            ef = SentenceTransformerEmbeddingFunction(model_name=model_name)
            return ef, f"st:{model_name}"
        except Exception as e:
            logger.warning(
                f"BlockDatabase: многоязычный эмбеддер '{model_name}' недоступен ({e}); "
                f"откат на DefaultEmbeddingFunction (английская — для русских запросов хуже)"
            )
            return DefaultEmbeddingFunction(), "default"

    def ensure_ready(self):
        """Инициализировать БД если ещё не готова."""
        if self._ready:
            return

        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Скачать blocks.json если нет кэша
        blocks_data = self._load_blocks_json()
        if not blocks_data:
            logger.warning("BlockDatabase: не удалось загрузить данные блоков")
            self._ready = True  # работаем без БД
            return

        # 2. Эмбеддер (многоязычный) + ChromaDB
        self._ef, self._ef_sig = self._make_embedding_function()
        CHROMA_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

        # 3. Получить или создать коллекцию.
        #    Пересобираем, если: коллекции нет / индекс повреждён /
        #    размер индекса не совпадает с числом блоков в источнике /
        #    сменился эмбеддер (старые векторы несовместимы с новой моделью).
        expected = self._count_valid_blocks(blocks_data)
        existing = [c.name for c in self._client.list_collections()]
        needs_rebuild = self.COLLECTION_NAME not in existing

        if not needs_rebuild:
            try:
                self._collection = self._client.get_collection(
                    name=self.COLLECTION_NAME,
                    embedding_function=self._ef,
                )
                indexed = self._collection.count()
                stored_sig = (self._collection.metadata or {}).get("embed_sig", "")
                if indexed != expected:
                    logger.info(
                        f"BlockDatabase: индекс устарел "
                        f"({indexed} проиндексировано, в источнике {expected}) — пересобираем"
                    )
                    needs_rebuild = True
                elif stored_sig != self._ef_sig:
                    logger.info(
                        f"BlockDatabase: сменился эмбеддер ({stored_sig!r} -> "
                        f"{self._ef_sig!r}) — пересобираем индекс"
                    )
                    needs_rebuild = True
                else:
                    logger.info(f"BlockDatabase: загружена из кэша ({indexed} блоков)")
            except Exception as e:
                logger.warning(f"BlockDatabase: индекс повреждён ({e}), пересобираем...")
                needs_rebuild = True

        if needs_rebuild:
            logger.info("BlockDatabase: строим индекс...")
            self._rebuild_collection(blocks_data)
            logger.info(f"BlockDatabase: проиндексировано {self._collection.count()} блоков")

        # Кэшируем все имена
        self._all_names = self._build_names_set(blocks_data)
        self._ready = True

    @staticmethod
    def _count_valid_blocks(blocks_data: list[dict]) -> int:
        """Сколько блоков реально попадёт в индекс (с непустым именем)."""
        return sum(1 for b in blocks_data if b.get("name"))

    def _rebuild_collection(self, blocks_data: list[dict]):
        """Удалить коллекцию (если есть) и собрать индекс заново со всеми блоками."""
        try:
            self._client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass  # коллекции могло и не быть — это нормально
        self._collection = self._client.create_collection(
            name=self.COLLECTION_NAME,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine", "embed_sig": self._ef_sig},
        )
        self._index_blocks(blocks_data)

    def _load_blocks_json(self) -> Optional[list[dict]]:
        """Загрузить blocks.json из кэша или скачать с GitHub."""
        if BLOCKS_CACHE_PATH.exists():
            try:
                with open(BLOCKS_CACHE_PATH, encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Не удалось прочитать кэш: {e}")

        # Скачиваем
        try:
            logger.info(f"Скачиваем blocks.json с {BLOCKS_JSON_URL}")
            response = httpx.get(BLOCKS_JSON_URL, timeout=30.0, follow_redirects=True)
            response.raise_for_status()
            data = response.json()

            # Кэшируем
            with open(BLOCKS_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)

            logger.info(f"blocks.json скачан и сохранён: {len(data)} блоков")
            return data

        except Exception as e:
            logger.error(f"Не удалось скачать blocks.json: {e}")
            return None

    def _block_to_document(self, block: dict) -> str:
        """
        Конвертировать блок в текстовый документ для эмбеддинга.
        
        Текст специально написан так, чтобы эмбеддинг хорошо отражал
        семантику блока: материал, прозрачность, светимость, прочность.
        """
        name = block.get("name", "")
        display = block.get("displayName", name)
        material = block.get("material", "")
        hardness = block.get("hardness", 0)
        transparent = block.get("transparent", False)
        emit_light = block.get("emitLight", 0)
        diggable = block.get("diggable", True)

        parts = [f"Block: minecraft:{name}", f"Name: {display}"]

        if material:
            parts.append(f"Material: {material}")

        if hardness is not None:
            if hardness == 0:
                parts.append("Hardness: instant break")
            elif hardness < 1:
                parts.append("Hardness: very soft")
            elif hardness < 3:
                parts.append("Hardness: soft")
            elif hardness < 10:
                parts.append("Hardness: hard")
            else:
                parts.append("Hardness: very hard")

        if transparent:
            parts.append("transparent")
        if emit_light > 0:
            parts.append(f"emits light level {emit_light}")
        if not diggable:
            parts.append("unbreakable")

        # Добавляем человекочитаемые ключевые слова по имени
        words = name.replace("_", " ").split()
        parts.append(f"Keywords: {' '.join(words)}")

        return ". ".join(parts)

    def _index_blocks(self, blocks_data: list[dict]):
        """Проиндексировать все блоки в ChromaDB."""
        ids = []
        documents = []
        metadatas = []

        for block in blocks_data:
            name = block.get("name")
            if not name:
                continue

            full_name = f"minecraft:{name}"
            ids.append(full_name)
            documents.append(self._block_to_document(block))
            metadatas.append({
                "name": full_name,
                "display_name": block.get("displayName", name),
                "material": block.get("material", ""),
                "hardness": float(block.get("hardness") or 0),
                "transparent": str(block.get("transparent", False)),
                "emit_light": int(block.get("emitLight", 0)),
                "diggable": str(block.get("diggable", True)),
            })

        # Батчами по 100 (ChromaDB рекомендует)
        batch_size = 100
        for i in range(0, len(ids), batch_size):
            self._collection.add(
                ids=ids[i:i + batch_size],
                documents=documents[i:i + batch_size],
                metadatas=metadatas[i:i + batch_size],
            )

    @staticmethod
    def _build_names_set(blocks_data: list[dict]) -> set[str]:
        """Построить множество всех имён блоков."""
        names = set()
        for block in blocks_data:
            name = block.get("name")
            if name:
                names.add(f"minecraft:{name}")
        return names

    def search(self, query: str, n: int = 8) -> list[str]:
        """
        Семантический поиск блоков по описанию.
        
        Args:
            query: Запрос на естественном языке ("shiny metallic block")
            n: Количество результатов
        
        Returns:
            Список имён блоков (["minecraft:gold_block", ...])
        """
        if not self._ready or self._collection is None:
            return []

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=min(n, self._collection.count()),
            )
            ids = results.get("ids", [[]])[0]
            return ids
        except Exception as e:
            logger.warning(f"BlockDatabase.search error: {e}")
            return []

    def search_with_metadata(self, query: str, n: int = 8) -> list[dict]:
        """
        Поиск с возвратом метаданных.
        
        Returns:
            [{"name": "minecraft:gold_block", "display_name": "Gold Block", ...}]
        """
        if not self._ready or self._collection is None:
            return []

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=min(n, self._collection.count()),
                include=["metadatas", "distances"],
            )
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            return [
                {**meta, "distance": dist}
                for meta, dist in zip(metadatas, distances)
            ]
        except Exception as e:
            logger.warning(f"BlockDatabase.search_with_metadata error: {e}")
            return []

    def get_all_names(self) -> set[str]:
        """Получить множество всех имён блоков для валидации."""
        if self._all_names is not None:
            return self._all_names
        return set()

    def is_valid_block(self, block_name: str) -> bool:
        """Проверить, существует ли блок."""
        if not block_name.startswith("minecraft:"):
            block_name = f"minecraft:{block_name}"
        return block_name in self.get_all_names()

    @property
    def is_ready(self) -> bool:
        return self._ready

    def count(self) -> int:
        if self._collection is None:
            return 0
        return self._collection.count()
