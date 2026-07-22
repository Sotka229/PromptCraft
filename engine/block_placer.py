"""
BlockPlacer - размещение блоков на конкретных мировых координатах.

В отличие от palette_ops (заменяет ВСЕ блоки типа X на Y),
BlockPlacer ставит конкретный блок на конкретную позицию (x, y, z).

Используется для построения структур (дома, башни, стены).

Формат координат:
    Мировые: wx, wy, wz  (например: wx=100, wy=64, wz=-200)
    Регион: rx = wx >> 9, rz = wz >> 9  (каждый регион = 512x512 блоков)
    Чанк: cx = wx >> 4, cz = wz >> 4   (каждый чанк = 16x16 блоков)
    Секция: sy = wy >> 4                 (каждая секция = 16 блоков по Y)
    Локальные: lx = wx & 15, ly = wy & 15, lz = wz & 15

Битовая упаковка blockstates (формат 1.16+, DataVersion >= 2529):
    bits = max(4, ceil(log2(palette_size)))
    values_per_long = 64 // bits  (NO cross-long entries)
    block_index = (ly * 16 + lz) * 16 + lx
"""

import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Optional

import nbtlib
from nbtlib import String, Compound, List, LongArray, IntArray

from engine.region_io import RegionFile


def _bits_per_block(palette_size: int) -> int:
    """Количество бит на блок в упакованном массиве."""
    return max(4, math.ceil(math.log2(palette_size))) if palette_size > 1 else 4


def _decode_block_index(data: list[int], block_idx: int, bits: int) -> int:
    """Получить индекс палитры для блока по его позиции в секции."""
    values_per_long = 64 // bits
    long_idx = block_idx // values_per_long
    bit_start = (block_idx % values_per_long) * bits
    mask = (1 << bits) - 1

    # Трактуем как unsigned 64-bit
    long_val = int(data[long_idx]) & 0xFFFFFFFFFFFFFFFF
    return (long_val >> bit_start) & mask


def _encode_block_states(palette_indices: list[int], palette_size: int) -> LongArray:
    """
    Упаковать список индексов палитры в LongArray (формат 1.16+).
    
    Args:
        palette_indices: 4096 индексов (по одному на каждый блок в секции)
        palette_size: Размер палитры (определяет bits per block)
    
    Returns:
        LongArray для записи в NBT
    """
    bits = _bits_per_block(palette_size)
    values_per_long = 64 // bits
    total_longs = math.ceil(4096 / values_per_long)
    mask = (1 << bits) - 1

    longs = [0] * total_longs
    for block_idx, palette_idx in enumerate(palette_indices):
        long_idx = block_idx // values_per_long
        bit_start = (block_idx % values_per_long) * bits
        longs[long_idx] |= (palette_idx & mask) << bit_start

    # Конвертируем в signed int64 для nbtlib
    result = []
    for v in longs:
        if v >= (1 << 63):
            v -= (1 << 64)
        result.append(v)

    return LongArray(result)


def _decode_block_states(data, palette_size: int) -> list[int]:
    """
    Распаковать LongArray в список из 4096 индексов палитры.
    
    Args:
        data: LongArray из NBT
        palette_size: Размер палитры (определяет bits per block)
    
    Returns:
        Список из 4096 индексов
    """
    bits = _bits_per_block(palette_size)
    values_per_long = 64 // bits
    mask = (1 << bits) - 1

    indices = [0] * 4096
    raw_longs = [int(v) & 0xFFFFFFFFFFFFFFFF for v in data]

    for block_idx in range(4096):
        long_idx = block_idx // values_per_long
        bit_start = (block_idx % values_per_long) * bits
        if long_idx < len(raw_longs):
            indices[block_idx] = (raw_longs[long_idx] >> bit_start) & mask

    return indices


def _get_or_add_palette_entry(palette: List, block_name: str) -> int:
    """
    Найти или добавить блок в палитру секции.
    
    Returns:
        Индекс блока в палитре
    """
    for i, entry in enumerate(palette):
        if str(entry.get("Name", "")) == block_name:
            return i

    # Добавляем новую запись
    palette.append(Compound({"Name": String(block_name)}))
    return len(palette) - 1


def _ensure_section_data(section: Compound) -> list[int]:
    """
    Убедиться что block_states.data существует и вернуть decoded indices.
    Если data отсутствует — секция заполнена воздухом, возвращаем [0]*4096.
    """
    block_states = section.get("block_states", Compound())
    palette = block_states.get("palette", List())
    data = block_states.get("data")

    if data is None or len(data) == 0:
        return [0] * 4096

    return _decode_block_states(data, len(palette))


def place_blocks_bulk(
    region_path: Path,
    blocks: list[tuple[int, int, int, str]],
    create_backup: bool = True,
) -> dict:
    """
    Разместить список блоков в мире.
    
    Алгоритм:
        1. Группируем блоки по region файлам
        2. Каждый region файл открываем ровно один раз
        3. Внутри — группируем по чанкам, изменяем палитру + blockstates
        4. Сохраняем
    
    Args:
        region_path: Путь к папке region мира
        blocks: [(world_x, world_y, world_z, "minecraft:block_name"), ...]
        create_backup: Создавать .bak перед изменением
    
    Returns:
        {"placed": int, "skipped": int, "errors": list[str]}
    """
    result = {"placed": 0, "skipped": 0, "errors": []}

    if not blocks:
        return result

    # --- Группируем по region файлам ---
    # region_key -> [(wx, wy, wz, block_name), ...]
    by_region: dict[tuple[int, int], list] = defaultdict(list)

    for wx, wy, wz, block_name in blocks:
        # Y-диапазон Overworld: -64 ... 319 (секции -4 ... 19)
        if not (-64 <= wy <= 319):
            result["skipped"] += 1
            continue

        cx = wx >> 4   # chunk X
        cz = wz >> 4   # chunk Z
        rx = cx >> 5   # region X
        rz = cz >> 5   # region Z

        by_region[(rx, rz)].append((wx, wy, wz, block_name))

    # --- Обрабатываем каждый region ---
    for (rx, rz), region_blocks in by_region.items():
        region_file = region_path / f"r.{rx}.{rz}.mca"

        if not region_file.exists():
            for item in region_blocks:
                result["errors"].append(
                    f"Region r.{rx}.{rz}.mca не существует — блок на ({item[0]},{item[1]},{item[2]}) пропущен"
                )
            result["skipped"] += len(region_blocks)
            continue

        # Бэкап
        if create_backup:
            bak = region_file.with_suffix(region_file.suffix + ".bak")
            if not bak.exists():
                shutil.copy2(region_file, bak)

        try:
            with RegionFile(region_file) as region:
                # Группируем по чанкам внутри региона
                by_chunk: dict[tuple[int, int], list] = defaultdict(list)
                for wx, wy, wz, block_name in region_blocks:
                    cx = wx >> 4
                    cz = wz >> 4
                    local_cx = cx & 31  # 0-31 внутри региона
                    local_cz = cz & 31
                    by_chunk[(local_cx, local_cz)].append((wx, wy, wz, block_name))

                for (local_cx, local_cz), chunk_blocks in by_chunk.items():
                    chunk = region.get_chunk(local_cx, local_cz)
                    if chunk is None:
                        for item in chunk_blocks:
                            result["errors"].append(
                                f"Чанк ({local_cx},{local_cz}) не существует — "
                                f"блок на ({item[0]},{item[1]},{item[2]}) пропущен"
                            )
                        result["skipped"] += len(chunk_blocks)
                        continue

                    modified = _place_blocks_in_chunk(
                        chunk.nbt, chunk_blocks, result
                    )
                    if modified:
                        region.mark_modified(chunk)

        except Exception as e:
            result["errors"].append(f"r.{rx}.{rz}.mca: {e}")

    return result


def _make_empty_section(sy: int) -> Compound:
    """
    Создать пустую секцию заполненную воздухом с заданным Y-индексом.
    Нужна для суперплоских миров и высоких Y где секции отсутствуют.
    """
    return Compound({
        "Y": nbtlib.Byte(sy),
        "block_states": Compound({
            "palette": List([
                Compound({"Name": String("minecraft:air")})
            ])
            # "data" отсутствует намеренно — однородная секция не нуждается в массиве
        }),
        "biomes": Compound({
            "palette": List([String("minecraft:plains")])
        }),
        "BlockLight": nbtlib.ByteArray([0] * 2048),
        "SkyLight": nbtlib.ByteArray([0xFF] * 2048),  # максимальный свет для надземных секций
    })


def _place_blocks_in_chunk(
    nbt_data,
    chunk_blocks: list[tuple[int, int, int, str]],
    result: dict,
) -> bool:
    """
    Разместить блоки в конкретном чанке.

    Если нужная секция отсутствует (суперплоский мир, высокие координаты) —
    создаём её на лету вместо того чтобы пропускать блоки.

    Returns:
        True если чанк был изменён
    """
    if "sections" not in nbt_data:
        nbt_data["sections"] = List()
    sections = nbt_data["sections"]

    # Группируем по секциям (Y / 16)
    by_section: dict[int, list] = defaultdict(list)
    for wx, wy, wz, block_name in chunk_blocks:
        sy = wy >> 4  # section Y index (-4..19 для overworld)
        lx = wx & 15
        ly = wy & 15
        lz = wz & 15
        by_section[sy].append((lx, ly, lz, block_name))

    # Индекс существующих секций по Y — строим один раз
    existing: dict[int, Compound] = {int(s.get("Y", 0)): s for s in sections}

    modified = False

    for sy, blocks_in_section in by_section.items():
        # Создаём секцию если её нет
        if sy not in existing:
            new_section = _make_empty_section(sy)
            sections.append(new_section)
            existing[sy] = new_section

        section = existing[sy]

        if "block_states" not in section:
            section["block_states"] = Compound()
        block_states = section["block_states"]

        if "palette" not in block_states:
            block_states["palette"] = List([
                Compound({"Name": String("minecraft:air")})
            ])

        palette = block_states["palette"]
        indices = _ensure_section_data(section)

        for lx, ly, lz, block_name in blocks_in_section:
            block_idx = (ly * 16 + lz) * 16 + lx
            palette_idx = _get_or_add_palette_entry(palette, block_name)
            indices[block_idx] = palette_idx
            result["placed"] += 1

        block_states["data"] = _encode_block_states(indices, len(palette))

        # Обновляем SkyLight чтобы блоки не были тёмными.
        # 0xFF = оба нибла = уровень света 15 (максимум).
        # Minecraft пересчитает свет при следующей загрузке чанка.
        section["SkyLight"] = nbtlib.ByteArray([0xFF] * 2048)

        modified = True

    return modified
