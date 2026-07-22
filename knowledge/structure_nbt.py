"""
structure_nbt.py — загрузчик ванильных Minecraft Structure NBT (.nbt).

Формат: root.size [x,y,z]; root.palette [{Name, Properties?}]; root.blocks [{pos,state,nbt?}].
ВНИМАНИЕ: Properties (ориентация лестниц/дверей и т.п.) ОТБРАСЫВАЮТСЯ — для MVP кладём
только Name. Ориентация блоков теряется (это осознанное ограничение, упомянуть в отчёте).
"""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_AIR = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}


def load_structure_nbt(path, skip_air: bool = True) -> list[tuple[int, int, int, str]]:
    """Загрузить структуру. Возвращает [(dx, dy, dz, 'minecraft:block'), ...] относительно (0,0,0)."""
    import nbtlib
    root = nbtlib.load(str(path))
    palette = root["palette"]
    blocks = root["blocks"]

    names = []
    for entry in palette:
        name = str(entry["Name"])
        if not name.startswith("minecraft:"):
            name = f"minecraft:{name}"
        names.append(name)

    out = []
    for b in blocks:
        state = int(b["state"])
        if state < 0 or state >= len(names):
            continue
        name = names[state]
        if skip_air and name in _AIR:
            continue
        pos = b["pos"]
        out.append((int(pos[0]), int(pos[1]), int(pos[2]), name))
    return out


def structure_size(path) -> tuple[int, int, int]:
    import nbtlib
    s = nbtlib.load(str(path))["size"]
    return int(s[0]), int(s[1]), int(s[2])
