"""
Knowledge - базы знаний и RAG для PromptCraft.

- block_db:      векторная база блоков Minecraft (многоязычный эмбеддер).
- structure_rag: многоязычный RAG по корпусу реальных структур osu.ai (Phase 2).
- structure_nbt: загрузчик ванильных Structure NBT (.nbt).

Phase 2 API (StructureRAG/get_structure_rag/load_structure_nbt/structure_size)
импортируется ЛЕНИВО через module __getattr__: так `import knowledge` не тянет
structure_rag без надобности, и `python -m knowledge.structure_rag` не ругается
на двойной импорт.
"""

from knowledge.block_db import BlockDatabase, get_block_db

__all__ = [
    "BlockDatabase",
    "get_block_db",
    "StructureRAG",
    "get_structure_rag",
    "load_structure_nbt",
    "structure_size",
]


def __getattr__(name):
    if name in ("StructureRAG", "get_structure_rag"):
        from knowledge import structure_rag as _m
        return getattr(_m, name)
    if name in ("load_structure_nbt", "structure_size"):
        from knowledge import structure_nbt as _m
        return getattr(_m, name)
    raise AttributeError(f"module 'knowledge' has no attribute {name!r}")
