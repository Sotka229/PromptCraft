"""
Chunk Operations - вспомогательные операции с чанками.

Функции для работы с координатами, определения затронутых чанков/регионов,
и другие утилиты.
"""

from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class BlockPos:
    """Позиция блока в мире."""
    x: int
    y: int
    z: int
    
    def to_chunk(self) -> "ChunkPos":
        """Получить позицию чанка для этого блока."""
        return ChunkPos(x=self.x >> 4, z=self.z >> 4)
    
    def to_region(self) -> "RegionPos":
        """Получить позицию региона для этого блока."""
        return RegionPos(x=self.x >> 9, z=self.z >> 9)
    
    def local_in_chunk(self) -> tuple[int, int, int]:
        """Локальные координаты внутри чанка (0-15)."""
        return (self.x & 15, self.y, self.z & 15)


@dataclass(frozen=True)
class ChunkPos:
    """Позиция чанка в мире."""
    x: int
    z: int
    
    def to_region(self) -> "RegionPos":
        """Получить позицию региона для этого чанка."""
        return RegionPos(x=self.x >> 5, z=self.z >> 5)
    
    def local_in_region(self) -> tuple[int, int]:
        """Локальные координаты внутри региона (0-31)."""
        return (self.x & 31, self.z & 31)
    
    def region_index(self) -> int:
        """Индекс чанка в таблице региона (0-1023)."""
        local_x, local_z = self.local_in_region()
        return local_z * 32 + local_x


@dataclass(frozen=True)
class RegionPos:
    """Позиция региона в мире."""
    x: int
    z: int
    
    def filename(self) -> str:
        """Имя файла региона."""
        return f"r.{self.x}.{self.z}.mca"


@dataclass
class BoundingBox:
    """Ограничивающий параллелепипед (AABB)."""
    min_x: int
    min_y: int
    min_z: int
    max_x: int
    max_y: int
    max_z: int
    
    def __post_init__(self):
        # Нормализация - min должен быть меньше max
        if self.min_x > self.max_x:
            self.min_x, self.max_x = self.max_x, self.min_x
        if self.min_y > self.max_y:
            self.min_y, self.max_y = self.max_y, self.min_y
        if self.min_z > self.max_z:
            self.min_z, self.max_z = self.max_z, self.min_z
    
    @classmethod
    def from_points(cls, p1: BlockPos, p2: BlockPos) -> "BoundingBox":
        """Создать из двух угловых точек."""
        return cls(
            min_x=min(p1.x, p2.x),
            min_y=min(p1.y, p2.y),
            min_z=min(p1.z, p2.z),
            max_x=max(p1.x, p2.x),
            max_y=max(p1.y, p2.y),
            max_z=max(p1.z, p2.z),
        )
    
    @classmethod
    def from_center_radius(cls, center: BlockPos, radius: int) -> "BoundingBox":
        """Создать куб с заданным центром и радиусом."""
        return cls(
            min_x=center.x - radius,
            min_y=center.y - radius,
            min_z=center.z - radius,
            max_x=center.x + radius,
            max_y=center.y + radius,
            max_z=center.z + radius,
        )
    
    @property
    def volume(self) -> int:
        """Объём в блоках."""
        return (self.max_x - self.min_x + 1) * \
               (self.max_y - self.min_y + 1) * \
               (self.max_z - self.min_z + 1)
    
    def clamp_y(self, y_min: int, y_max: int) -> "BoundingBox":
        """Ограничить по высоте."""
        return BoundingBox(
            min_x=self.min_x,
            min_y=max(self.min_y, y_min),
            min_z=self.min_z,
            max_x=self.max_x,
            max_y=min(self.max_y, y_max),
            max_z=self.max_z,
        )
    
    def iter_blocks(self) -> Iterator[BlockPos]:
        """Итератор по всем блокам в области."""
        for x in range(self.min_x, self.max_x + 1):
            for y in range(self.min_y, self.max_y + 1):
                for z in range(self.min_z, self.max_z + 1):
                    yield BlockPos(x, y, z)
    
    def iter_chunks(self) -> Iterator[ChunkPos]:
        """Итератор по всем затронутым чанкам."""
        min_chunk_x = self.min_x >> 4
        max_chunk_x = self.max_x >> 4
        min_chunk_z = self.min_z >> 4
        max_chunk_z = self.max_z >> 4
        
        for cx in range(min_chunk_x, max_chunk_x + 1):
            for cz in range(min_chunk_z, max_chunk_z + 1):
                yield ChunkPos(x=cx, z=cz)
    
    def iter_regions(self) -> Iterator[RegionPos]:
        """Итератор по всем затронутым регионам."""
        min_region_x = self.min_x >> 9
        max_region_x = self.max_x >> 9
        min_region_z = self.min_z >> 9
        max_region_z = self.max_z >> 9
        
        for rx in range(min_region_x, max_region_x + 1):
            for rz in range(min_region_z, max_region_z + 1):
                yield RegionPos(x=rx, z=rz)
    
    def chunk_count(self) -> int:
        """Количество затронутых чанков."""
        return sum(1 for _ in self.iter_chunks())
    
    def region_count(self) -> int:
        """Количество затронутых регионов."""
        return sum(1 for _ in self.iter_regions())


def coords_to_chunk(x: int, z: int) -> tuple[int, int]:
    """Конвертация координат блока в координаты чанка."""
    return (x >> 4, z >> 4)


def coords_to_region(x: int, z: int) -> tuple[int, int]:
    """Конвертация координат блока в координаты региона."""
    return (x >> 9, z >> 9)


def chunk_to_region(chunk_x: int, chunk_z: int) -> tuple[int, int]:
    """Конвертация координат чанка в координаты региона."""
    return (chunk_x >> 5, chunk_z >> 5)


def section_y_to_block_y_range(section_y: int) -> tuple[int, int]:
    """
    Конвертация Y-индекса секции в диапазон Y координат блоков.
    
    Returns:
        (min_y, max_y) включительно
    """
    return (section_y * 16, section_y * 16 + 15)


def block_y_to_section_y(block_y: int) -> int:
    """Конвертация Y координаты блока в Y-индекс секции."""
    # Учитываем отрицательные координаты
    if block_y >= 0:
        return block_y // 16
    else:
        return (block_y - 15) // 16
