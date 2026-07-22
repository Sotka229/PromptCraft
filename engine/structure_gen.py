"""
StructureGen - алгоритмическая генерация структур.

Принцип: LLM генерирует PlaceStructureOp с параметрами (тип, размер, материал),
Python вычисляет точную геометрию без участия модели.

Все функции возвращают список (world_x, world_y, world_z, block_name).
Дубликаты (один блок размещён дважды) обрабатываются корректно —
последний вызов побеждает, что нормально.
"""

import math
from typing import Literal


# Типы структур, которые может запросить LLM
StructureType = Literal["house", "tower", "wall", "pyramid", "dome"]

BlockList = list[tuple[int, int, int, str]]


def generate_structure(
    structure_type: StructureType,
    origin_x: int,
    origin_y: int,
    origin_z: int,
    size: int = 9,
    height: int = 5,
    wall_block: str = "minecraft:oak_planks",
    roof_block: str = "minecraft:oak_log",
    floor_block: str = "minecraft:oak_planks",
    accent_block: str = "minecraft:glass",
) -> BlockList:
    """
    Единая точка входа для генерации структур.
    
    Args:
        structure_type: Тип структуры
        origin_x/y/z: Угол структуры (нижний-левый-передний)
        size: Размер основания (ширина и глубина для дома, радиус для башни)
        height: Высота стен (без учёта крыши/пола)
        wall_block: Основной блок стен
        roof_block: Блок крыши
        floor_block: Блок пола
        accent_block: Акцентный блок (окна, детали)
    
    Returns:
        [(wx, wy, wz, block_name), ...]
    """
    generators = {
        "house": generate_house,
        "tower": generate_tower,
        "wall": generate_wall,
        "pyramid": generate_pyramid,
        "dome": generate_dome,
    }

    gen_func = generators.get(structure_type)
    if gen_func is None:
        raise ValueError(f"Unknown structure type: {structure_type}")

    if structure_type == "house":
        return generate_house(
            origin_x, origin_y, origin_z,
            width=size, depth=size, height=height,
            wall_block=wall_block, roof_block=roof_block,
            floor_block=floor_block, window_block=accent_block,
        )
    elif structure_type == "tower":
        return generate_tower(
            origin_x, origin_y, origin_z,
            radius=size // 2, height=height,
            wall_block=wall_block, floor_block=floor_block,
        )
    elif structure_type == "wall":
        # Стена длиной size блоков
        return generate_wall(
            origin_x, origin_y, origin_z,
            origin_x + size - 1, origin_z,
            height=height, block=wall_block,
        )
    elif structure_type == "pyramid":
        return generate_pyramid(
            origin_x, origin_y, origin_z,
            base_size=size, block=wall_block,
        )
    elif structure_type == "dome":
        return generate_dome(
            origin_x, origin_y, origin_z,
            radius=size // 2, block=wall_block,
            glass_block=accent_block,
        )

    return []


def generate_house(
    ox: int, oy: int, oz: int,
    width: int = 9,
    depth: int = 9,
    height: int = 4,
    wall_block: str = "minecraft:oak_planks",
    roof_block: str = "minecraft:oak_log",
    floor_block: str = "minecraft:oak_planks",
    window_block: str = "minecraft:glass",
) -> BlockList:
    """
    Прямоугольный дом с плоской крышей, дверным проёмом и окнами.
    
    Схема (вид сверху):
        ████████
        █      █
        █      █
        ██  ████  <- дверной проём по центру южной стены
    
    Args:
        ox, oy, oz: нижний-северо-западный угол
        width: ширина по X (минимум 5)
        depth: глубина по Z (минимум 5)
        height: высота стен в блоках (минимум 3)
    """
    width = max(5, width)
    depth = max(5, depth)
    height = max(3, height)

    blocks: BlockList = []

    # --- Пол ---
    for x in range(width):
        for z in range(depth):
            blocks.append((ox + x, oy, oz + z, floor_block))

    # --- Стены (полые) ---
    for y in range(1, height + 1):
        for x in range(width):
            for z in range(depth):
                is_wall = (x == 0 or x == width - 1 or z == 0 or z == depth - 1)
                if not is_wall:
                    continue

                block = wall_block

                # Окна: на высоте y=2 (от пола), по центру северной/южной/восточной/западной стен
                mid_x = width // 2
                mid_z = depth // 2

                if y == 2:
                    # Окно на восточной стене (x==width-1)
                    if x == width - 1 and z == mid_z:
                        block = window_block
                    # Окно на западной стене (x==0)
                    elif x == 0 and z == mid_z:
                        block = window_block
                    # Окно на северной стене (z==0)
                    elif z == 0 and x == mid_x:
                        block = window_block

                # Дверной проём: южная стена (z==depth-1), центр, высота 1-2
                door_x = mid_x
                if z == depth - 1 and x == door_x and y in (1, 2):
                    block = "minecraft:air"

                blocks.append((ox + x, oy + y, oz + z, block))

    # --- Крыша ---
    for x in range(width):
        for z in range(depth):
            blocks.append((ox + x, oy + height + 1, oz + z, roof_block))

    return blocks


def generate_tower(
    ox: int, oy: int, oz: int,
    radius: int = 4,
    height: int = 12,
    wall_block: str = "minecraft:stone_bricks",
    floor_block: str = "minecraft:oak_planks",
    floor_interval: int = 5,
) -> BlockList:
    """
    Полая круглая башня с этажами через каждые floor_interval блоков.
    
    Args:
        ox, oy, oz: Центр основания башни
        radius: Внешний радиус (минимум 3)
        height: Высота башни
        floor_interval: Через сколько блоков делать этаж
    """
    radius = max(3, radius)
    blocks: BlockList = []

    for y in range(height):
        is_floor_level = (y % floor_interval == 0)

        for x in range(-radius - 1, radius + 2):
            for z in range(-radius - 1, radius + 2):
                dist = math.sqrt(x * x + z * z)

                # Стены: кольцо от (radius-1) до radius
                is_wall = (radius - 1) <= dist <= radius

                if is_wall:
                    blocks.append((ox + x, oy + y, oz + z, wall_block))
                elif dist < radius - 1 and is_floor_level:
                    # Внутренний пол на каждом N-м уровне
                    blocks.append((ox + x, oy + y, oz + z, floor_block))

    # Зубцы (мерлоны) на вершине
    for x in range(-radius - 1, radius + 2):
        for z in range(-radius - 1, radius + 2):
            dist = math.sqrt(x * x + z * z)
            if (radius - 1) <= dist <= radius:
                # Зубец через каждые 2 блока по периметру
                angle = math.atan2(z, x)
                segment = int((angle + math.pi) / (math.pi / 8)) % 2
                if segment == 0:
                    blocks.append((ox + x, oy + height, oz + z, wall_block))

    return blocks


def generate_wall(
    x1: int, y: int, z1: int,
    x2: int, z2: int,
    height: int = 4,
    block: str = "minecraft:stone_bricks",
    add_battlement: bool = True,
) -> BlockList:
    """
    Прямая стена от точки (x1,z1) до (x2,z2).
    
    Args:
        x1,y,z1: Начальная точка (нижний угол)
        x2,z2: Конечная точка
        height: Высота стены
        add_battlement: Добавлять зубцы сверху
    """
    blocks: BlockList = []

    dx = x2 - x1
    dz = z2 - z1
    length = max(1, int(math.sqrt(dx * dx + dz * dz)))

    # Алгоритм Брезенхема для прямой линии
    points = _bresenham_line(x1, z1, x2, z2)

    for i, (px, pz) in enumerate(points):
        for h in range(height):
            blocks.append((px, y + h, pz, block))

        # Зубцы: через один блок
        if add_battlement and i % 2 == 0:
            blocks.append((px, y + height, pz, block))

    return blocks


def generate_pyramid(
    ox: int, oy: int, oz: int,
    base_size: int = 9,
    block: str = "minecraft:sandstone",
) -> BlockList:
    """
    Сплошная пирамида с квадратным основанием.
    
    Args:
        ox, oy, oz: Нижний-северо-западный угол
        base_size: Размер основания (должен быть нечётным для симметрии)
    """
    base_size = max(3, base_size)
    if base_size % 2 == 0:
        base_size += 1  # Делаем нечётным

    blocks: BlockList = []
    levels = (base_size + 1) // 2

    for level in range(levels):
        current_size = base_size - level * 2
        offset = level
        for x in range(current_size):
            for z in range(current_size):
                blocks.append((ox + offset + x, oy + level, oz + offset + z, block))

    return blocks


def generate_dome(
    ox: int, oy: int, oz: int,
    radius: int = 5,
    block: str = "minecraft:stone",
    glass_block: str = "minecraft:glass",
) -> BlockList:
    """
    Купол (верхняя полусфера) с центром на (ox, oy, oz).
    
    Нижнее кольцо — каменное, верх — стеклянный.
    """
    radius = max(3, radius)
    blocks: BlockList = []

    for y in range(radius + 1):
        for x in range(-radius - 1, radius + 2):
            for z in range(-radius - 1, radius + 2):
                dist = math.sqrt(x * x + y * y + z * z)

                # Поверхность сферы: только блоки на расстоянии radius±0.5
                if (radius - 0.5) <= dist <= (radius + 0.5):
                    # Нижняя часть купола — основной материал, верх — стекло
                    b = glass_block if y > radius * 0.6 else block
                    blocks.append((ox + x, oy + y, oz + z, b))

    return blocks


def _bresenham_line(x1: int, z1: int, x2: int, z2: int) -> list[tuple[int, int]]:
    """Алгоритм Брезенхема: точки прямой линии на 2D сетке."""
    points = []
    dx = abs(x2 - x1)
    dz = abs(z2 - z1)
    sx = 1 if x1 < x2 else -1
    sz = 1 if z1 < z2 else -1
    err = dx - dz

    x, z = x1, z1
    while True:
        points.append((x, z))
        if x == x2 and z == z2:
            break
        e2 = 2 * err
        if e2 > -dz:
            err -= dz
            x += sx
        if e2 < dx:
            err += dx
            z += sz

    return points


def estimate_block_count(structure_type: StructureType, size: int, height: int) -> int:
    """Оценить количество блоков для структуры (для валидации)."""
    if structure_type == "house":
        perimeter = 2 * (size + size)
        return perimeter * height + size * size * 2  # стены + пол + крыша
    elif structure_type == "tower":
        radius = size // 2
        circumference = int(2 * math.pi * radius)
        floors = height // 5
        floor_area = int(math.pi * radius * radius)
        return circumference * height + floors * floor_area
    elif structure_type == "wall":
        return size * height
    elif structure_type == "pyramid":
        total = 0
        for i in range((size + 1) // 2):
            s = size - i * 2
            total += s * s
        return total
    elif structure_type == "dome":
        radius = size // 2
        return int(4 * math.pi * radius * radius / 2)
    return size * size * height
