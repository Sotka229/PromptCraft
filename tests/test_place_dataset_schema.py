"""Тесты схемы PlaceDatasetOp и её включения в Operation-union / JobCommand."""

import pytest
from pydantic import ValidationError

from validator.schemas import PlaceDatasetOp, JobCommand


def test_place_dataset_minimal():
    op = PlaceDatasetOp(query="средневековый замок")
    assert op.op == "place_dataset"
    assert op.query == "средневековый замок"
    assert op.origin == (0, 64, 0)  # дефолт


def test_place_dataset_custom_origin():
    op = PlaceDatasetOp(query="house", origin=(100, 70, -200))
    assert op.origin == (100, 70, -200)


def test_empty_query_rejected():
    with pytest.raises(ValidationError):
        PlaceDatasetOp(query="")


def test_place_dataset_in_job_command():
    data = {
        "world": {"dimension": "overworld"},
        "operations": [
            {"op": "place_dataset", "query": "castle", "origin": [10, 64, 20]}
        ],
    }
    cmd = JobCommand.model_validate(data)
    assert len(cmd.operations) == 1
    op = cmd.operations[0]
    assert isinstance(op, PlaceDatasetOp)
    assert op.query == "castle"
    assert op.origin == (10, 64, 20)


def test_discriminator_routes_to_place_dataset():
    """Дискриминатор по полю op должен выбрать именно PlaceDatasetOp."""
    cmd = JobCommand.model_validate({
        "world": {"dimension": "overworld"},
        "operations": [{"op": "place_dataset", "query": "tower"}],
    })
    assert cmd.operations[0].__class__.__name__ == "PlaceDatasetOp"
