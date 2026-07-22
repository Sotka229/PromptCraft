"""
SchematicExporter - экспорт структур в формат .schem (Sponge Schematic v2).

Формат .schem совместим с WorldEdit и поддерживается большинством
Minecraft-лаунчеров и сайтов обмена схематиками (Planet Minecraft и др.).

Спецификация: https://github.com/SpongePowered/Schematic-Specification

Алгоритм:
    1. Принимает список блоков [(dx, dy, dz, block_name), ...]
       где координаты относительны origin (0,0,0)
    2. Строит палитру уникальных блоков
    3. Упаковывает индексы в варлинт-массив (Varint encoding)
    4. Записывает NBT в файл .schem
"""

import math
from pathlib import Path
from collections import defaultdict

import nbtlib
from nbtlib import Compound, List, String, IntArray


def _encode_varint(value: int) -> bytes:
    """Закодировать целое число в формат Varint (как в Sponge Schematic)."""
    result = []
    while True:
        bits = value & 0x7F
        value >>= 7
        if value != 0:
            bits |= 0x80
        result.append(bits)
        if value == 0:
            break
    return bytes(result)


def export_schematic(
    blocks: list[tuple[int, int, int, str]],
    output_path: Path,
    name: str = "mcgen_structure",
) -> Path:
    """
    Экспортировать набор блоков в файл .schem (Sponge Schematic v2).

    Args:
        blocks: [(dx, dy, dz, "minecraft:block_name"), ...]
                Координаты относительны точки вставки (0,0,0)
        output_path: Путь к выходному файлу (.schem)
        name: Название схематики (метаданные)

    Returns:
        Путь к созданному файлу
    """
    if not blocks:
        raise ValueError("Нет блоков для экспорта")

    output_path = Path(output_path)
    if not output_path.suffix:
        output_path = output_path.with_suffix(".schem")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Нормализуем координаты (origin в 0,0,0) ---
    min_x = min(b[0] for b in blocks)
    min_y = min(b[1] for b in blocks)
    min_z = min(b[2] for b in blocks)

    normalized = [
        (dx - min_x, dy - min_y, dz - min_z, name_)
        for dx, dy, dz, name_ in blocks
    ]

    width  = max(b[0] for b in normalized) + 1   # X
    height = max(b[1] for b in normalized) + 1   # Y
    length = max(b[2] for b in normalized) + 1   # Z

    # --- Строим палитру ---
    palette: dict[str, int] = {"minecraft:air": 0}
    for _, _, _, block_name in normalized:
        if block_name not in palette:
            palette[block_name] = len(palette)

    # --- Заполняем массив блоков (YZX порядок по спецификации Sponge) ---
    total = width * height * length
    block_array = [0] * total  # по умолчанию воздух

    for dx, dy, dz, block_name in normalized:
        idx = (dy * length + dz) * width + dx
        block_array[idx] = palette[block_name]

    # --- Varint-кодируем массив ---
    varint_data = bytearray()
    for v in block_array:
        varint_data.extend(_encode_varint(v))

    # --- Строим NBT структуру ---
    # Палитра в NBT: {"minecraft:stone": 1, ...} как Compound с Int значениями
    palette_nbt = Compound({
        name: nbtlib.Int(idx)
        for name, idx in palette.items()
    })

    schematic = Compound({
        "Version": nbtlib.Int(2),
        "DataVersion": nbtlib.Int(3700),  # Minecraft 1.21
        "Metadata": Compound({
            "Name": String(name),
            "Author": String("mcgen"),
            "Date": nbtlib.Long(0),
            "RequiredMods": List(),
        }),
        "Width":  nbtlib.Short(width),
        "Height": nbtlib.Short(height),
        "Length": nbtlib.Short(length),
        "Offset": nbtlib.IntArray([0, 0, 0]),
        "PaletteMax": nbtlib.Int(len(palette)),
        "Palette": palette_nbt,
        "BlockData": nbtlib.ByteArray(list(varint_data)),
        "BlockEntities": List(),
    })

    nbt_file = nbtlib.File({"Schematic": schematic})
    nbt_file.save(str(output_path), gzipped=True)

    return output_path


def structure_to_relative(
    blocks_world: list[tuple[int, int, int, str]],
    origin: tuple[int, int, int],
) -> list[tuple[int, int, int, str]]:
    """
    Конвертировать мировые координаты в относительные от origin.

    Args:
        blocks_world: Блоки в мировых координатах от structure_gen
        origin: (ox, oy, oz) — точка вставки структуры

    Returns:
        Блоки с координатами относительно (0,0,0)
    """
    ox, oy, oz = origin
    return [
        (wx - ox, wy - oy, wz - oz, name)
        for wx, wy, wz, name in blocks_world
    ]
