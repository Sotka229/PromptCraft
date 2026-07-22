"""
Тесты целевого состояния рефактора Phase 2:
- удалены style_db и schematic_library (place_schematic);
- отдельная UI-панель «Поиск по датасету» убрана, но ядро place_dataset осталось;
- из сигнатур генерации убран style_context;
- place_dataset проходит сквозь схему и исполняется (с моками).
"""

import importlib
import inspect

import pytest


# --- удалённые модули ---
def test_style_db_module_removed():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("knowledge.style_db")


def test_schematic_library_module_removed():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("knowledge.schematic_library")


# --- place_schematic вычищен из схемы ---
def test_place_schematic_op_removed_from_schemas():
    import validator.schemas as s
    assert not hasattr(s, "PlaceSchematicOp")


def test_place_schematic_command_rejected():
    from validator.schemas import JobCommand
    with pytest.raises(Exception):
        JobCommand.model_validate({
            "world": {"dimension": "overworld"},
            "operations": [{"op": "place_schematic", "schematic_id": "medieval_house"}],
        })


def test_four_operations_still_accepted():
    from validator.schemas import JobCommand
    ops = [
        {"op": "replace_blocks", "from": ["minecraft:stone"], "to": {"name": "minecraft:gold_block"}},
        {"op": "fill", "block": {"name": "minecraft:stone"}, "area": {"type": "box", "min": [0, 0, 0], "max": [1, 1, 1]}},
        {"op": "place_structure", "structure_type": "house", "origin": [0, 64, 0]},
        {"op": "place_dataset", "query": "castle", "origin": [0, 64, 0]},
    ]
    for op in ops:
        cmd = JobCommand.model_validate({"world": {"dimension": "overworld"}, "operations": [op]})
        assert len(cmd.operations) == 1


# --- UI-панель убрана, ядро осталось ---
def test_dataset_panel_handlers_removed():
    import ui.gradio_app as g
    assert not hasattr(g, "dataset_search_and_place")
    assert not hasattr(g, "check_structure_rag_status")
    assert not hasattr(g, "_format_dataset_result")


def test_place_dataset_core_kept():
    import ui.gradio_app as g
    assert hasattr(g, "place_dataset_blocks")
    assert hasattr(g, "_resolve_origin")


# --- style_context убран из сигнатур ---
def test_style_context_removed_from_signatures():
    from llm.provider import _build_system_prompt, OllamaProvider, DeepSeekProvider
    from llm.generation import run_generation
    assert "style_context" not in inspect.signature(_build_system_prompt).parameters
    assert "style_context" not in inspect.signature(run_generation).parameters
    assert "style_context" not in inspect.signature(OllamaProvider.generate_command).parameters
    assert "style_context" not in inspect.signature(DeepSeekProvider.generate_command).parameters


# --- сквозной сценарий place_dataset (с моками) ---
def test_place_dataset_flows_schema_to_execution():
    from validator.schemas import JobCommand, PlaceDatasetOp
    from ui.gradio_app import place_dataset_blocks

    cmd = JobCommand.model_validate({
        "world": {"dimension": "overworld"},
        "operations": [{"op": "place_dataset", "query": "medieval castle", "origin": [10, 64, 20]}],
    })
    op = cmd.operations[0]
    assert isinstance(op, PlaceDatasetOp)

    captured = {}

    def place_fn(region_path, blocks, create_backup):
        captured["blocks"] = list(blocks)
        return {"placed": len(blocks), "skipped": 0, "errors": []}

    res = place_dataset_blocks(
        op.query, op.origin, region_path="R", max_blocks=1000,
        search_fn=lambda q, n: [{"id": "a", "nbt_file": "a.nbt", "prompt": "medieval castle", "distance": 0.0}],
        load_fn=lambda p: [(0, 0, 0, "minecraft:stone")],
        place_fn=place_fn,
        dataset_dir="/d",
    )
    assert res["chosen"]["id"] == "a"
    assert res["placed"] == 1
    assert (10, 64, 20, "minecraft:stone") in captured["blocks"]


def test_generation_emits_valid_place_dataset_with_mock_llm():
    """Сквозной (с моками LLM): один запрос → run_generation → валидный place_dataset."""
    import asyncio
    from llm.provider import LLMResponse
    from llm.generation import run_generation
    from validator.validator import CommandValidator

    class FakeProvider:
        async def generate_command(self, prompt, relevant_blocks=None, feedback=None):
            return LLMResponse(
                content='{"world": {"dimension": "overworld"}, "operations": '
                        '[{"op": "place_dataset", "query": "medieval castle", "origin": [100, 64, 200]}]}',
                model="fake",
                tokens_used=7,
            )

    validator = CommandValidator(allowed_blocks={"minecraft:stone"})
    ok, detail, json_str, used, tokens = asyncio.run(
        run_generation(FakeProvider(), "построй средневековый замок на 100 64 200",
                       "overworld", attempts=1, validator=validator)
    )
    assert ok is True, detail
    assert "place_dataset" in json_str
    assert "medieval castle" in json_str
