"""
Тесты валидатора для PlaceDatasetOp.

Размер найденной структуры неизвестен до загрузки .nbt, поэтому валидатор
ограничивается проверкой схемы, а реальная проверка лимита блоков выполняется
в исполнении (выбор кандидата под limits.max_blocks). Значит place_dataset
должен проходить валидацию даже при крошечном max_blocks.

allowed_blocks передаём явно, чтобы не инициализировать настоящую BlockDatabase.
"""

import pytest

from validator.validator import CommandValidator, ValidationError, estimate_affected_blocks
from validator.schemas import PlaceDatasetOp


def _cmd(query="castle", limits=None):
    data = {
        "world": {"dimension": "overworld"},
        "operations": [{"op": "place_dataset", "query": query}],
    }
    if limits is not None:
        data["limits"] = limits
    return data


def test_place_dataset_passes_schema_validation():
    v = CommandValidator(allowed_blocks={"minecraft:stone"})
    cmd = v.validate(_cmd())
    assert isinstance(cmd.operations[0], PlaceDatasetOp)


def test_place_dataset_not_rejected_by_small_limit():
    # размер проверяется в исполнении, поэтому даже max_blocks=10 не валит валидацию
    v = CommandValidator(allowed_blocks={"minecraft:stone"})
    cmd = v.validate(_cmd(limits={"max_blocks": 10}))
    assert isinstance(cmd.operations[0], PlaceDatasetOp)


def test_estimate_blocks_is_zero_for_place_dataset():
    op = PlaceDatasetOp(query="castle")
    # 0 => не участвует в бюджете блоков на этапе валидации
    assert estimate_affected_blocks(op) == 0
