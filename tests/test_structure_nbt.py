"""
Тесты загрузчика ванильных Structure NBT (knowledge/structure_nbt.py).

Синтетический .nbt собирается nbtlib'ом в tmp — без зависимости от датасета.
"""

import nbtlib
from nbtlib import File, Compound, List, Int, String
import pytest

from knowledge.structure_nbt import load_structure_nbt, structure_size


def _make_structure(path):
    """Собрать крошечную структуру 2x1x2 с тремя блоками (один из них air)."""
    root = File(Compound({
        "size": List[Int]([Int(2), Int(1), Int(2)]),
        "palette": List[Compound]([
            Compound({"Name": String("minecraft:stone")}),   # state 0
            Compound({"Name": String("oak_planks")}),         # state 1 — без namespace
            Compound({"Name": String("minecraft:air")}),      # state 2 — воздух
        ]),
        "blocks": List[Compound]([
            Compound({"pos": List[Int]([Int(0), Int(0), Int(0)]), "state": Int(0)}),
            Compound({"pos": List[Int]([Int(1), Int(0), Int(1)]), "state": Int(1)}),
            Compound({"pos": List[Int]([Int(0), Int(0), Int(1)]), "state": Int(2)}),  # air
        ]),
        "DataVersion": Int(3218),
    }))
    root.save(str(path), gzipped=True)


def test_load_returns_correct_coords_and_names(tmp_path):
    p = tmp_path / "s.nbt"
    _make_structure(p)
    blocks = load_structure_nbt(p, skip_air=True)

    # air пропущен → остаётся 2 блока
    assert len(blocks) == 2
    by_pos = {(x, y, z): name for x, y, z, name in blocks}
    assert by_pos[(0, 0, 0)] == "minecraft:stone"
    # namespace добавлен загрузчиком
    assert by_pos[(1, 0, 1)] == "minecraft:oak_planks"
    # air-блок отсутствует
    assert (0, 0, 1) not in by_pos


def test_skip_air_false_keeps_air(tmp_path):
    p = tmp_path / "s.nbt"
    _make_structure(p)
    blocks = load_structure_nbt(p, skip_air=False)
    assert len(blocks) == 3
    names = {name for *_xyz, name in blocks}
    assert "minecraft:air" in names


def test_returns_tuples_of_four(tmp_path):
    p = tmp_path / "s.nbt"
    _make_structure(p)
    for item in load_structure_nbt(p):
        assert len(item) == 4
        x, y, z, name = item
        assert isinstance(x, int) and isinstance(y, int) and isinstance(z, int)
        assert isinstance(name, str) and name.startswith("minecraft:")


def test_structure_size(tmp_path):
    p = tmp_path / "s.nbt"
    _make_structure(p)
    assert structure_size(p) == (2, 1, 2)


def test_out_of_range_state_skipped(tmp_path):
    """Блок со state вне диапазона палитры не должен попадать в результат."""
    root = File(Compound({
        "size": List[Int]([Int(1), Int(1), Int(1)]),
        "palette": List[Compound]([Compound({"Name": String("minecraft:stone")})]),
        "blocks": List[Compound]([
            Compound({"pos": List[Int]([Int(0), Int(0), Int(0)]), "state": Int(0)}),
            Compound({"pos": List[Int]([Int(0), Int(0), Int(0)]), "state": Int(99)}),  # битый
        ]),
        "DataVersion": Int(3218),
    }))
    p = tmp_path / "bad.nbt"
    root.save(str(p), gzipped=True)
    blocks = load_structure_nbt(p)
    assert len(blocks) == 1
    assert blocks[0][3] == "minecraft:stone"
