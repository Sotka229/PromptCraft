"""Пакет knowledge должен экспортировать Phase 2 API наравне с block_db."""


def test_knowledge_exports_structure_api():
    import knowledge

    assert hasattr(knowledge, "get_structure_rag")
    assert hasattr(knowledge, "StructureRAG")
    assert hasattr(knowledge, "load_structure_nbt")
    assert hasattr(knowledge, "structure_size")
    # block_db API не сломан
    assert hasattr(knowledge, "get_block_db")


def test_from_knowledge_import_works():
    from knowledge import get_structure_rag, load_structure_nbt  # noqa: F401
