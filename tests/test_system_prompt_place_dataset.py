"""Системный промпт описывает меню из 4 операций с правилом выбора place_dataset;
упоминаний схематик нет."""

from llm.provider import _build_system_prompt, COMMAND_JSON_SCHEMA


def test_system_prompt_describes_four_operations():
    prompt = _build_system_prompt().lower()
    for op in ("replace_blocks", "fill", "place_structure", "place_dataset"):
        assert op in prompt, f"в системном промпте нет упоминания {op}"


def test_system_prompt_has_place_dataset_rule_with_query():
    prompt = _build_system_prompt()
    assert "place_dataset" in prompt
    assert "query" in prompt  # есть пример/описание с query


def test_system_prompt_has_no_schematic_mentions():
    prompt = _build_system_prompt().lower()
    assert "schematic" not in prompt
    assert "{schematic_catalog_placeholder}" not in prompt


def test_schema_op_enum_is_exactly_four_ops():
    op_enum = (
        COMMAND_JSON_SCHEMA["properties"]["operations"]["items"]["properties"]["op"]["enum"]
    )
    assert set(op_enum) == {"replace_blocks", "fill", "place_structure", "place_dataset"}


def test_schema_has_query_and_no_schematic_id():
    props = COMMAND_JSON_SCHEMA["properties"]["operations"]["items"]["properties"]
    assert "query" in props
    assert "schematic_id" not in props
