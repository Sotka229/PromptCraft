"""
Тесты проводки place_dataset: общий помощник place_dataset_blocks из ui/gradio_app.

Зависимости (поиск/загрузка/размещение) инжектируются заглушками — без Gradio-логики,
без ChromaDB, без датасета. Проверяем главное: гигантский кандидат пропускается,
кандидат под лимитом размещается, origin применяется, неизвестные блоки санируются.
"""

from pathlib import Path

import pytest

from ui.gradio_app import place_dataset_blocks, _resolve_origin


def _placer(captured):
    def place_fn(region_path, blocks, create_backup):
        captured["region_path"] = region_path
        captured["blocks"] = list(blocks)
        captured["create_backup"] = create_backup
        return {"placed": len(blocks), "skipped": 0, "errors": []}
    return place_fn


def test_picks_first_candidate_under_limit_and_shifts_origin():
    cands = [
        {"id": "big", "nbt_file": "big.nbt", "prompt": "huge castle", "distance": 0.1},
        {"id": "small", "nbt_file": "small.nbt", "prompt": "small hut", "distance": 0.2},
    ]
    sizes = {
        "big.nbt": [(0, 0, i, "minecraft:stone") for i in range(100)],
        "small.nbt": [(0, 0, 0, "minecraft:stone"), (0, 1, 0, "minecraft:oak_planks")],
    }
    captured = {}
    res = place_dataset_blocks(
        "castle", (10, 64, 20), region_path="REGION",
        create_backup=True, max_blocks=50, n=5,
        search_fn=lambda q, k: cands,
        load_fn=lambda p: sizes[Path(p).name],
        place_fn=_placer(captured),
        dataset_dir="/data",
    )

    assert res["chosen"]["id"] == "small"
    assert res["chosen"]["block_count"] == 2
    assert res["placed"] == 2
    assert {"id": "big", "block_count": 100} in res["skipped"]
    assert res["candidates"] == cands

    # origin применён к относительным координатам
    assert (10, 64, 20, "minecraft:stone") in captured["blocks"]
    assert (10, 65, 20, "minecraft:oak_planks") in captured["blocks"]
    assert captured["region_path"] == "REGION"
    assert captured["create_backup"] is True


def test_all_candidates_over_limit_places_nothing():
    cands = [{"id": "big", "nbt_file": "big.nbt", "prompt": "p", "distance": 0.1}]
    captured = {}
    res = place_dataset_blocks(
        "castle", (0, 64, 0), region_path="R",
        max_blocks=1, n=5,
        search_fn=lambda q, k: cands,
        load_fn=lambda p: [(0, 0, i, "minecraft:stone") for i in range(10)],
        place_fn=_placer(captured),
        dataset_dir="/d",
    )
    assert res["chosen"] is None
    assert res["placed"] == 0
    assert "blocks" not in captured  # place_fn не вызывался
    assert any("лимит" in e.lower() or "limit" in e.lower() for e in res["errors"])


def test_no_candidates_reports_error():
    res = place_dataset_blocks(
        "nothing", (0, 64, 0), region_path="R",
        search_fn=lambda q, k: [],
        load_fn=lambda p: [],
        place_fn=lambda **kw: {"placed": 0, "skipped": 0, "errors": []},
        dataset_dir="/d",
    )
    assert res["chosen"] is None
    assert res["placed"] == 0
    assert res["errors"]


def test_unknown_blocks_sanitized_to_stone():
    cands = [{"id": "u", "nbt_file": "u.nbt", "prompt": "p", "distance": 0.0}]
    sizes = [(0, 0, 0, "minecraft:weird_unknown"), (0, 0, 1, "minecraft:stone")]
    captured = {}
    res = place_dataset_blocks(
        "q", (0, 64, 0), region_path="R",
        max_blocks=1000, n=5,
        search_fn=lambda q, k: cands,
        load_fn=lambda p: sizes,
        place_fn=_placer(captured),
        dataset_dir="/d",
        valid_names={"minecraft:stone"},
    )
    assert res["replaced_unknown"] == 1
    placed_names = {b[3] for b in captured["blocks"]}
    assert "minecraft:weird_unknown" not in placed_names
    assert "minecraft:stone" in placed_names
    assert res["placed"] == 2


def test_load_error_falls_through_to_next_candidate():
    cands = [
        {"id": "broken", "nbt_file": "broken.nbt", "prompt": "p", "distance": 0.0},
        {"id": "ok", "nbt_file": "ok.nbt", "prompt": "p2", "distance": 0.1},
    ]

    def load_fn(p):
        if Path(p).name == "broken.nbt":
            raise ValueError("corrupt nbt")
        return [(0, 0, 0, "minecraft:stone")]

    captured = {}
    res = place_dataset_blocks(
        "q", (0, 64, 0), region_path="R",
        max_blocks=1000, n=5,
        search_fn=lambda q, k: cands,
        load_fn=load_fn,
        place_fn=_placer(captured),
        dataset_dir="/d",
    )
    assert res["chosen"]["id"] == "ok"
    assert res["placed"] == 1
    assert any("broken" in e for e in res["errors"])  # ошибка загрузки записана


def test_resolve_origin_parses_prompt_when_default():
    # дефолтный origin (0,64,0) → берём 3 числа из промта (как для place_schematic)
    assert _resolve_origin((0, 64, 0), "построй замок на 100 70 -200") == (100, 70, -200)


def test_resolve_origin_keeps_explicit_origin():
    # явный origin не перетирается промтом
    assert _resolve_origin((5, 5, 5), "построй на 100 70 200") == (5, 5, 5)


def test_resolve_origin_no_coords_keeps_default():
    assert _resolve_origin((0, 64, 0), "просто замок без координат") == (0, 64, 0)


def test_resolve_origin_two_numbers_keeps_default():
    # нужно ровно >=3 числа, иначе оставляем дефолт
    assert _resolve_origin((0, 64, 0), "координаты 10 20") == (0, 64, 0)
