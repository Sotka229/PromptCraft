"""
Palette Operations - манипуляции с палитрой блоков в секциях чанка.

Метод работы: вместо изменения каждого блока в массиве BlockStates
(сложно из-за битовой упаковки), меняем название блока в палитре секции.
Это автоматически заменяет ВСЕ блоки этого типа в секции.
"""

from dataclasses import dataclass, field
from typing import Optional

import nbtlib
from nbtlib import String, Compound


@dataclass
class BlockState:
    """Состояние блока с опциональными свойствами."""
    name: str
    properties: dict[str, str] = field(default_factory=dict)
    
    def to_nbt(self) -> Compound:
        """Конвертация в NBT Compound."""
        result = Compound({"Name": String(self.name)})
        if self.properties:
            result["Properties"] = Compound({
                k: String(v) for k, v in self.properties.items()
            })
        return result
    
    @classmethod
    def from_nbt(cls, compound: Compound) -> "BlockState":
        """Создание из NBT Compound."""
        name = str(compound.get("Name", "minecraft:air"))
        properties = {}
        if "Properties" in compound:
            properties = {k: str(v) for k, v in compound["Properties"].items()}
        return cls(name=name, properties=properties)
    
    def __str__(self) -> str:
        if self.properties:
            props = ",".join(f"{k}={v}" for k, v in sorted(self.properties.items()))
            return f"{self.name}[{props}]"
        return self.name


@dataclass
class BlockReplacement:
    """Правило замены блока."""
    from_block: str                          # Исходный блок (например, "minecraft:stone")
    to_block: BlockState                     # Целевой блок
    
    @classmethod
    def simple(cls, from_name: str, to_name: str) -> "BlockReplacement":
        """Создать простую замену без свойств."""
        return cls(from_block=from_name, to_block=BlockState(name=to_name))


@dataclass
class SectionFilter:
    """Фильтр для обработки секций."""
    y_min: Optional[int] = None              # Минимальная высота (например, -64)
    y_max: Optional[int] = None              # Максимальная высота (например, 0)
    skip_if_contains: set[str] = field(default_factory=set)  # Пропустить если содержит
    
    def should_process_section(self, section_y: int, palette_blocks: set[str]) -> bool:
        """
        Проверить, нужно ли обрабатывать секцию.
        
        Args:
            section_y: Y-индекс секции (не координата блока!)
            palette_blocks: Множество блоков в палитре секции
        
        Returns:
            True если секцию нужно обработать
        """
        # Секция охватывает 16 блоков по Y
        section_y_min = section_y * 16
        section_y_max = section_y * 16 + 15
        
        # Проверка диапазона высоты
        if self.y_min is not None and section_y_max < self.y_min:
            return False
        if self.y_max is not None and section_y_min > self.y_max:
            return False
        
        # Проверка наличия "запрещённых" блоков
        if self.skip_if_contains and (palette_blocks & self.skip_if_contains):
            return False
        
        return True


def get_palette_blocks(palette: nbtlib.List) -> set[str]:
    """Получить множество имён блоков из палитры."""
    blocks = set()
    for entry in palette:
        if "Name" in entry:
            blocks.add(str(entry["Name"]))
    return blocks


def apply_replacements(
    palette: nbtlib.List,
    replacements: list[BlockReplacement]
) -> int:
    """
    Применить замены к палитре секции.
    
    Args:
        palette: Палитра секции (список NBT Compound)
        replacements: Список правил замены
    
    Returns:
        Количество произведённых замен
    """
    # Создаём словарь замен для быстрого поиска
    replace_map = {r.from_block: r.to_block for r in replacements}
    
    count = 0
    for entry in palette:
        if "Name" not in entry:
            continue
        
        block_name = str(entry["Name"])
        
        if block_name in replace_map:
            new_block = replace_map[block_name]
            entry["Name"] = String(new_block.name)
            
            if new_block.properties:
                entry["Properties"] = Compound({
                    k: String(v) for k, v in new_block.properties.items()
                })
            elif "Properties" in entry:
                # Удаляем старые свойства если новый блок без свойств
                del entry["Properties"]
            
            count += 1
    
    return count


def process_chunk_sections(
    nbt_data: nbtlib.File,
    replacements: list[BlockReplacement],
    section_filter: Optional[SectionFilter] = None,
    min_data_version: int = 2825
) -> int:
    """
    Обработка всех секций чанка с применением замен.
    
    Args:
        nbt_data: NBT данные чанка
        replacements: Список правил замены
        section_filter: Опциональный фильтр секций
        min_data_version: Минимальная версия данных
    
    Returns:
        Общее количество замен в палитрах
    """
    # Проверка версии
    data_version = int(nbt_data.get("DataVersion", 0))
    if data_version < min_data_version:
        return 0
    
    sections = nbt_data.get("sections", [])
    total_replacements = 0
    
    for section in sections:
        if "block_states" not in section:
            continue
        
        block_states = section["block_states"]
        if "palette" not in block_states:
            continue
        
        palette = block_states["palette"]
        section_y = int(section.get("Y", 0))
        
        # Применяем фильтр если задан
        if section_filter:
            palette_blocks = get_palette_blocks(palette)
            if not section_filter.should_process_section(section_y, palette_blocks):
                continue
        
        # Применяем замены
        replacements_count = apply_replacements(palette, replacements)
        total_replacements += replacements_count
    
    return total_replacements


# Предустановленные фильтры для типичных сценариев
FILTER_UNDERGROUND = SectionFilter(y_min=-64, y_max=0)
FILTER_SURFACE = SectionFilter(y_min=0, y_max=128)
FILTER_SKY = SectionFilter(y_min=128, y_max=320)

# Блоки, которые обычно нужно исключать (контейнеры)
CONTAINER_BLOCKS = {
    "minecraft:chest",
    "minecraft:trapped_chest",
    "minecraft:barrel",
    "minecraft:shulker_box",
    "minecraft:white_shulker_box",
    "minecraft:orange_shulker_box",
    "minecraft:magenta_shulker_box",
    "minecraft:light_blue_shulker_box",
    "minecraft:yellow_shulker_box",
    "minecraft:lime_shulker_box",
    "minecraft:pink_shulker_box",
    "minecraft:gray_shulker_box",
    "minecraft:light_gray_shulker_box",
    "minecraft:cyan_shulker_box",
    "minecraft:purple_shulker_box",
    "minecraft:blue_shulker_box",
    "minecraft:brown_shulker_box",
    "minecraft:green_shulker_box",
    "minecraft:red_shulker_box",
    "minecraft:black_shulker_box",
    "minecraft:hopper",
    "minecraft:dropper",
    "minecraft:dispenser",
    "minecraft:furnace",
    "minecraft:blast_furnace",
    "minecraft:smoker",
    "minecraft:brewing_stand",
}

FILTER_SKIP_CONTAINERS = SectionFilter(skip_if_contains=CONTAINER_BLOCKS)
