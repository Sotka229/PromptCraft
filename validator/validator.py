"""
Command Validator - проверка команд от LLM перед выполнением.

Три уровня проверки:
1. Schema validation (Pydantic)
2. Safety limits (координаты, объём)
3. Block registry (допустимые блоки)
"""

import json
from typing import Any
from pydantic import ValidationError as PydanticValidationError

from validator.schemas import JobCommand, ReplaceBlocksOp, FillOp, PlaceStructureOp, PlaceDatasetOp, AreaBox, AreaSphere, AreaCylinder
from engine.structure_gen import estimate_block_count
from config import config


class ValidationError(Exception):
    """Ошибка валидации команды."""
    
    def __init__(self, message: str, details: list[str] | None = None):
        self.message = message
        self.details = details or []
        super().__init__(message)


# Базовый список допустимых блоков (можно расширить)
# В реальном приложении лучше загружать из файла данных версии
COMMON_BLOCKS = {
    # Природные
    "minecraft:stone", "minecraft:granite", "minecraft:diorite", "minecraft:andesite",
    "minecraft:deepslate", "minecraft:calcite", "minecraft:tuff", "minecraft:dripstone_block",
    "minecraft:dirt", "minecraft:grass_block", "minecraft:podzol", "minecraft:mycelium",
    "minecraft:sand", "minecraft:red_sand", "minecraft:gravel", "minecraft:clay",
    "minecraft:mud", "minecraft:packed_mud",
    
    # Камни
    "minecraft:cobblestone", "minecraft:mossy_cobblestone",
    "minecraft:stone_bricks", "minecraft:mossy_stone_bricks", "minecraft:cracked_stone_bricks",
    "minecraft:deepslate_bricks", "minecraft:deepslate_tiles",
    
    # Руды
    "minecraft:coal_ore", "minecraft:iron_ore", "minecraft:copper_ore",
    "minecraft:gold_ore", "minecraft:redstone_ore", "minecraft:emerald_ore",
    "minecraft:lapis_ore", "minecraft:diamond_ore",
    "minecraft:deepslate_coal_ore", "minecraft:deepslate_iron_ore",
    "minecraft:deepslate_copper_ore", "minecraft:deepslate_gold_ore",
    "minecraft:deepslate_redstone_ore", "minecraft:deepslate_emerald_ore",
    "minecraft:deepslate_lapis_ore", "minecraft:deepslate_diamond_ore",
    "minecraft:nether_gold_ore", "minecraft:nether_quartz_ore", "minecraft:ancient_debris",
    
    # Минеральные блоки
    "minecraft:coal_block", "minecraft:iron_block", "minecraft:copper_block",
    "minecraft:gold_block", "minecraft:redstone_block", "minecraft:emerald_block",
    "minecraft:lapis_block", "minecraft:diamond_block", "minecraft:netherite_block",
    "minecraft:raw_iron_block", "minecraft:raw_copper_block", "minecraft:raw_gold_block",
    "minecraft:amethyst_block",
    
    # Дерево
    "minecraft:oak_log", "minecraft:spruce_log", "minecraft:birch_log",
    "minecraft:jungle_log", "minecraft:acacia_log", "minecraft:dark_oak_log",
    "minecraft:mangrove_log", "minecraft:cherry_log", "minecraft:pale_oak_log",
    "minecraft:oak_planks", "minecraft:spruce_planks", "minecraft:birch_planks",
    "minecraft:jungle_planks", "minecraft:acacia_planks", "minecraft:dark_oak_planks",
    "minecraft:mangrove_planks", "minecraft:cherry_planks", "minecraft:bamboo_planks",
    
    # Листва
    "minecraft:oak_leaves", "minecraft:spruce_leaves", "minecraft:birch_leaves",
    "minecraft:jungle_leaves", "minecraft:acacia_leaves", "minecraft:dark_oak_leaves",
    "minecraft:mangrove_leaves", "minecraft:cherry_leaves", "minecraft:azalea_leaves",
    
    # Nether
    "minecraft:netherrack", "minecraft:nether_bricks", "minecraft:red_nether_bricks",
    "minecraft:basalt", "minecraft:polished_basalt", "minecraft:smooth_basalt",
    "minecraft:blackstone", "minecraft:polished_blackstone",
    "minecraft:soul_sand", "minecraft:soul_soil", "minecraft:glowstone",
    "minecraft:magma_block", "minecraft:shroomlight",
    "minecraft:crimson_stem", "minecraft:warped_stem",
    "minecraft:crimson_nylium", "minecraft:warped_nylium",
    
    # End
    "minecraft:end_stone", "minecraft:end_stone_bricks", "minecraft:purpur_block",
    "minecraft:purpur_pillar", "minecraft:obsidian", "minecraft:crying_obsidian",
    
    # Декоративные
    "minecraft:glass", "minecraft:tinted_glass",
    "minecraft:white_concrete", "minecraft:orange_concrete", "minecraft:magenta_concrete",
    "minecraft:light_blue_concrete", "minecraft:yellow_concrete", "minecraft:lime_concrete",
    "minecraft:pink_concrete", "minecraft:gray_concrete", "minecraft:light_gray_concrete",
    "minecraft:cyan_concrete", "minecraft:purple_concrete", "minecraft:blue_concrete",
    "minecraft:brown_concrete", "minecraft:green_concrete", "minecraft:red_concrete",
    "minecraft:black_concrete",
    "minecraft:white_wool", "minecraft:orange_wool", "minecraft:magenta_wool",
    "minecraft:light_blue_wool", "minecraft:yellow_wool", "minecraft:lime_wool",
    "minecraft:pink_wool", "minecraft:gray_wool", "minecraft:light_gray_wool",
    "minecraft:cyan_wool", "minecraft:purple_wool", "minecraft:blue_wool",
    "minecraft:brown_wool", "minecraft:green_wool", "minecraft:red_wool",
    "minecraft:black_wool",
    "minecraft:white_terracotta", "minecraft:orange_terracotta", "minecraft:terracotta",
    "minecraft:bricks", "minecraft:prismarine", "minecraft:dark_prismarine",
    "minecraft:sea_lantern", "minecraft:sponge", "minecraft:wet_sponge",
    "minecraft:sandstone", "minecraft:red_sandstone", "minecraft:smooth_sandstone",
    "minecraft:quartz_block", "minecraft:smooth_quartz",
    
    # Специальные
    "minecraft:bedrock", "minecraft:air", "minecraft:water", "minecraft:lava",
    "minecraft:ice", "minecraft:packed_ice", "minecraft:blue_ice",
    "minecraft:snow_block", "minecraft:powder_snow",
    "minecraft:moss_block", "minecraft:sculk",
    "minecraft:honeycomb_block", "minecraft:slime_block", "minecraft:honey_block",
    "minecraft:hay_block", "minecraft:bone_block",
    "minecraft:dried_kelp_block", "minecraft:bamboo_block",
    "minecraft:bookshelf", "minecraft:jack_o_lantern", "minecraft:melon",
    "minecraft:pumpkin", "minecraft:carved_pumpkin",
    "minecraft:tnt", "minecraft:target",
    "minecraft:spawner",
}


def estimate_affected_blocks(op) -> int:
    """Оценка количества затронутых блоков."""
    if isinstance(op, PlaceStructureOp):
        return estimate_block_count(op.structure_type, op.size, op.height)

    if isinstance(op, PlaceDatasetOp):
        # Размер найденной структуры неизвестен до загрузки .nbt. Реальная проверка
        # лимита — в исполнении (выбор кандидата под limits.max_blocks), поэтому
        # на этапе валидации place_dataset не расходует бюджет блоков.
        return 0

    area = op.area
    
    if area is None:
        # Для replace без области - возвращаем условный максимум
        return config.engine.max_blocks_per_operation
    
    if isinstance(area, AreaBox):
        dx = abs(area.max[0] - area.min[0]) + 1
        dy = abs(area.max[1] - area.min[1]) + 1
        dz = abs(area.max[2] - area.min[2]) + 1
        return dx * dy * dz
    
    elif isinstance(area, AreaSphere):
        # Приблизительный объём сферы
        r = area.radius
        return int(4/3 * 3.14159 * r * r * r)
    
    elif isinstance(area, AreaCylinder):
        r = area.radius
        h = area.height
        return int(3.14159 * r * r * h)
    
    return 0


def estimate_affected_regions(op) -> int:
    """Оценка количества затронутых регионов."""
    if isinstance(op, PlaceStructureOp):
        return 1

    if isinstance(op, PlaceDatasetOp):
        return 2  # структура из датасета может пересекать границы регионов

    area = op.area
    
    if area is None:
        return config.engine.max_regions_per_job
    
    if isinstance(area, AreaBox):
        # Регион = 512x512 блоков
        min_rx, min_rz = area.min[0] // 512, area.min[2] // 512
        max_rx, max_rz = area.max[0] // 512, area.max[2] // 512
        return (abs(max_rx - min_rx) + 1) * (abs(max_rz - min_rz) + 1)
    
    elif isinstance(area, AreaSphere):
        r = area.radius
        cx, cz = area.center[0], area.center[2]
        min_rx, min_rz = (cx - r) // 512, (cz - r) // 512
        max_rx, max_rz = (cx + r) // 512, (cz + r) // 512
        return (abs(max_rx - min_rx) + 1) * (abs(max_rz - min_rz) + 1)
    
    elif isinstance(area, AreaCylinder):
        r = area.radius
        cx, cz = area.center[0], area.center[2]
        min_rx, min_rz = (cx - r) // 512, (cz - r) // 512
        max_rx, max_rz = (cx + r) // 512, (cz + r) // 512
        return (abs(max_rx - min_rx) + 1) * (abs(max_rz - min_rz) + 1)
    
    return 1


class CommandValidator:
    """Валидатор команд от LLM."""
    
    def __init__(
        self,
        allowed_blocks: set[str] | None = None,
        max_blocks: int | None = None,
        max_regions: int | None = None,
    ):
        """
        Инициализация валидатора.
        
        Args:
            allowed_blocks: Разрешённые блоки (None = все из COMMON_BLOCKS)
            max_blocks: Максимум блоков на операцию
            max_regions: Максимум регионов на задачу
        """
        if allowed_blocks is not None:
            self.allowed_blocks = allowed_blocks
        else:
            try:
                from knowledge import get_block_db
                db_blocks = get_block_db().get_all_names()
                self.allowed_blocks = db_blocks if db_blocks else COMMON_BLOCKS
            except Exception:
                self.allowed_blocks = COMMON_BLOCKS
        self.max_blocks = max_blocks or config.engine.max_blocks_per_operation
        self.max_regions = max_regions or config.engine.max_regions_per_job
    
    def validate_json(self, json_str: str) -> JobCommand:
        """
        Валидация JSON строки.
        
        Args:
            json_str: JSON команда от LLM
        
        Returns:
            Распарсенная и валидированная команда
        
        Raises:
            ValidationError: при ошибке валидации
        """
        # Парсинг JSON
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValidationError(f"Invalid JSON: {e}")
        
        return self.validate(data)
    
    def validate(self, data: dict[str, Any]) -> JobCommand:
        """
        Валидация словаря команды.
        
        Args:
            data: Словарь с командой
        
        Returns:
            Валидированная команда
        
        Raises:
            ValidationError: при ошибке валидации
        """
        # 1. Schema validation
        try:
            command = JobCommand.model_validate(data)
        except PydanticValidationError as e:
            details = [f"{err['loc']}: {err['msg']}" for err in e.errors()]
            raise ValidationError("Schema validation failed", details)
        
        # 2. Safety limits
        self._check_limits(command)
        
        # 3. Block registry
        self._check_blocks(command)
        
        return command
    
    def _check_limits(self, command: JobCommand):
        """Проверка лимитов безопасности."""
        total_blocks = 0
        total_regions = 0
        
        for op in command.operations:
            blocks = estimate_affected_blocks(op)
            regions = estimate_affected_regions(op)
            
            if blocks > self.max_blocks:
                raise ValidationError(
                    f"Operation affects too many blocks: {blocks} > {self.max_blocks}"
                )
            
            total_blocks += blocks
            total_regions = max(total_regions, regions)
        
        if total_regions > self.max_regions:
            raise ValidationError(
                f"Operation affects too many regions: {total_regions} > {self.max_regions}"
            )
    
    def _check_blocks(self, command: JobCommand):
        """Проверка допустимости блоков."""
        unknown_blocks = []
        
        for op in command.operations:
            if isinstance(op, ReplaceBlocksOp):
                for block in op.from_blocks:
                    if block not in self.allowed_blocks:
                        unknown_blocks.append(block)
                if op.to.name not in self.allowed_blocks:
                    unknown_blocks.append(op.to.name)
            
            elif isinstance(op, FillOp):
                if op.block.name not in self.allowed_blocks:
                    unknown_blocks.append(op.block.name)

            elif isinstance(op, PlaceStructureOp):
                for block in [op.wall_block, op.roof_block, op.floor_block, op.accent_block]:
                    if block not in self.allowed_blocks and block != "minecraft:air":
                        unknown_blocks.append(block)

            elif isinstance(op, PlaceDatasetOp):
                # Блоки приходят из найденной структуры и неизвестны до загрузки .nbt.
                # Имена санируются в исполнении (неизвестные → minecraft:stone),
                # поэтому здесь — только схема (query уже проверен min_length=1).
                pass
        
        if unknown_blocks:
            raise ValidationError(
                f"Unknown blocks: {', '.join(set(unknown_blocks))}",
                details=["Check block names or add to allowed list"]
            )
    
    def add_allowed_block(self, block_name: str):
        """Добавить блок в список разрешённых."""
        if not block_name.startswith("minecraft:"):
            block_name = f"minecraft:{block_name}"
        self.allowed_blocks.add(block_name)
