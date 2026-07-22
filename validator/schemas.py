"""
Pydantic схемы для команд LLM → Engine.
"""

from typing import Literal, Union, Annotated, Optional
from pydantic import BaseModel, Field, field_validator


class BlockSpec(BaseModel):
    """Спецификация блока."""
    name: str = Field(..., description="Полное имя блока (minecraft:stone)")
    properties: dict[str, str] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        if not v.startswith("minecraft:"):
            v = f"minecraft:{v}"
        return v


class AreaBox(BaseModel):
    type: Literal["box"] = "box"
    min: tuple[int, int, int]
    max: tuple[int, int, int]


class AreaSphere(BaseModel):
    type: Literal["sphere"] = "sphere"
    center: tuple[int, int, int]
    radius: int = Field(..., ge=1, le=256)


class AreaCylinder(BaseModel):
    type: Literal["cylinder"] = "cylinder"
    center: tuple[int, int, int]
    radius: int = Field(..., ge=1, le=256)
    height: int = Field(..., ge=1, le=384)


Area = Annotated[
    Union[AreaBox, AreaSphere, AreaCylinder],
    Field(discriminator="type")
]


class ReplaceBlocksOp(BaseModel):
    """Операция замены блоков во всём мире или области."""
    op: Literal["replace_blocks"] = "replace_blocks"
    from_blocks: list[str] = Field(..., alias="from", min_length=1)
    to: BlockSpec
    area: Optional[Area] = None
    y_min: Optional[int] = Field(default=None, ge=-64, le=320)
    y_max: Optional[int] = Field(default=None, ge=-64, le=320)
    skip_containers: bool = False

    @field_validator("from_blocks", mode="before")
    @classmethod
    def normalize_from_blocks(cls, v):
        if isinstance(v, str):
            v = [v]
        return [f"minecraft:{b}" if not b.startswith("minecraft:") else b for b in v]


class FillOp(BaseModel):
    """Заполнение области блоком."""
    op: Literal["fill"] = "fill"
    block: BlockSpec
    area: Area


class PlaceStructureOp(BaseModel):
    """
    Построение сложной геометрической структуры.

    Доступные структуры:
      house    - прямоугольный дом с окнами и дверью
      tower    - полая круглая башня с этажами
      wall     - прямая стена с зубцами
      pyramid  - сплошная пирамида
      dome     - купол-полусфера
    """
    op: Literal["place_structure"] = "place_structure"
    structure_type: Literal["house", "tower", "wall", "pyramid", "dome"]
    origin: tuple[int, int, int]
    size: int = Field(default=9, ge=3, le=32)
    height: int = Field(default=4, ge=2, le=256)
    wall_block: str = Field(default="minecraft:oak_planks")
    roof_block: str = Field(default="minecraft:oak_log")
    floor_block: str = Field(default="minecraft:oak_planks")
    accent_block: str = Field(default="minecraft:glass")

    @field_validator("wall_block", "roof_block", "floor_block", "accent_block", mode="before")
    @classmethod
    def normalize_block(cls, v: str) -> str:
        if not v.startswith("minecraft:"):
            return f"minecraft:{v}"
        return v


class PlaceDatasetOp(BaseModel):
    """Найти структуру в датасете по текстовому запросу (RAG) и разместить её."""
    op: Literal["place_dataset"] = "place_dataset"
    query: str = Field(..., min_length=1, description="Текстовый запрос для поиска структуры")
    origin: tuple[int, int, int] = (0, 64, 0)


Operation = Annotated[
    Union[ReplaceBlocksOp, FillOp, PlaceStructureOp, PlaceDatasetOp],
    Field(discriminator="op")
]


class WorldSpec(BaseModel):
    """save_name подставляется из UI, модель не генерирует его."""
    dimension: Literal["overworld", "the_nether", "the_end"] = "overworld"


class Limits(BaseModel):
    max_blocks: int = Field(default=500_000, ge=1)
    max_regions: int = Field(default=64, ge=1)


class JobCommand(BaseModel):
    world: WorldSpec
    operations: list[Operation] = Field(..., min_length=1)
    limits: Limits = Field(default_factory=Limits)

    model_config = {"populate_by_name": True}
