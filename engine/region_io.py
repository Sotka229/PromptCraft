"""
Region I/O - чтение и запись region файлов Minecraft (.mca).

Формат region файла:
- 4096 байт: таблица расположения (1024 чанка × 4 байта)
- 4096 байт: таблица временных меток
- Далее: данные чанков (по секторам 4096 байт)
"""

import struct
import gzip
import zlib
import io
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Iterator

import nbtlib


@dataclass
class ChunkLocation:
    """Расположение чанка в region файле."""
    index: int           # Индекс в таблице (0-1023)
    offset: int          # Смещение в секторах
    sector_count: int    # Количество секторов
    timestamp: int       # Время последнего изменения
    
    @property
    def chunk_x(self) -> int:
        """Локальная X координата чанка (0-31)."""
        return self.index % 32
    
    @property
    def chunk_z(self) -> int:
        """Локальная Z координата чанка (0-31)."""
        return self.index // 32
    
    @property
    def byte_offset(self) -> int:
        """Смещение в байтах."""
        return self.offset * 4096
    
    @property
    def is_present(self) -> bool:
        """Существует ли чанк."""
        return self.offset > 0 and self.sector_count > 0


@dataclass
class ChunkData:
    """Данные чанка."""
    location: ChunkLocation
    nbt: nbtlib.File
    compression: int
    
    @property
    def data_version(self) -> int:
        """Версия данных чанка."""
        return int(self.nbt.get("DataVersion", 0))


class RegionFile:
    """
    Работа с region файлом (.mca).
    
    Использование:
        with RegionFile(path) as region:
            for chunk in region.chunks():
                # обработка чанка
                pass
            region.save_chunk(chunk)
    """
    
    SECTOR_SIZE = 4096
    HEADER_SECTORS = 2  # location table + timestamp table
    
    def __init__(self, path: Path):
        self.path = path
        self._data: bytearray = bytearray()
        self._locations: list[ChunkLocation] = []
        self._modified_chunks: dict[int, ChunkData] = {}
    
    def __enter__(self):
        self.load()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None and self._modified_chunks:
            self.save()
        return False
    
    def load(self):
        """Загрузка region файла в память."""
        with open(self.path, "rb") as f:
            self._data = bytearray(f.read())
        
        self._parse_header()
    
    def _parse_header(self):
        """Парсинг заголовка region файла."""
        self._locations = []
        
        for i in range(1024):
            # Location entry: 3 байта offset + 1 байт sector_count
            loc_offset = i * 4
            data = self._data[loc_offset:loc_offset + 4]
            
            offset = (data[0] << 16) | (data[1] << 8) | data[2]
            sector_count = data[3]
            
            # Timestamp entry
            ts_offset = self.SECTOR_SIZE + i * 4
            timestamp = struct.unpack(">I", bytes(self._data[ts_offset:ts_offset + 4]))[0]
            
            self._locations.append(ChunkLocation(
                index=i,
                offset=offset,
                sector_count=sector_count,
                timestamp=timestamp
            ))
    
    def chunks(self) -> Iterator[ChunkData]:
        """Итератор по всем существующим чанкам."""
        for loc in self._locations:
            if not loc.is_present:
                continue
            
            chunk = self._read_chunk(loc)
            if chunk is not None:
                yield chunk
    
    def get_chunk(self, local_x: int, local_z: int) -> Optional[ChunkData]:
        """Получить конкретный чанк по локальным координатам (0-31)."""
        if not (0 <= local_x < 32 and 0 <= local_z < 32):
            return None
        
        index = local_z * 32 + local_x
        loc = self._locations[index]
        
        if not loc.is_present:
            return None
        
        return self._read_chunk(loc)
    
    def _read_chunk(self, loc: ChunkLocation) -> Optional[ChunkData]:
        """Чтение и распаковка данных чанка."""
        try:
            offset = loc.byte_offset
            
            # Заголовок чанка: 4 байта длина + 1 байт тип сжатия
            header = self._data[offset:offset + 5]
            if len(header) < 5:
                return None
            
            length = struct.unpack(">I", bytes(header[:4]))[0]
            compression = header[4]
            
            if length <= 1:
                return None
            
            # Сжатые данные
            compressed = bytes(self._data[offset + 5:offset + 4 + length])
            
            # Распаковка
            raw_data = self._decompress(compressed, compression)
            if raw_data is None:
                return None
            
            # Парсинг NBT
            nbt = nbtlib.File.parse(io.BytesIO(raw_data), byteorder="big")
            
            return ChunkData(location=loc, nbt=nbt, compression=compression)
            
        except Exception:
            return None
    
    def _decompress(self, data: bytes, compression: int) -> Optional[bytes]:
        """Распаковка данных чанка."""
        try:
            if compression == 1:  # GZip
                return gzip.decompress(data)
            elif compression == 2:  # Zlib
                return zlib.decompress(data)
            elif compression == 3:  # Uncompressed
                return data
            elif compression == 4:  # LZ4
                try:
                    import lz4.block
                    return lz4.block.decompress(data)
                except ImportError:
                    return None
            else:
                return None
        except Exception:
            return None
    
    def _compress(self, data: bytes, compression: int) -> bytes:
        """Сжатие данных чанка."""
        if compression == 1:
            return gzip.compress(data)
        elif compression == 2:
            return zlib.compress(data)
        elif compression == 3:
            return data
        elif compression == 4:
            import lz4.block
            return lz4.block.compress(data)
        else:
            return zlib.compress(data)
    
    def mark_modified(self, chunk: ChunkData):
        """Пометить чанк как изменённый для последующего сохранения."""
        self._modified_chunks[chunk.location.index] = chunk
    
    def save(self):
        """Сохранение всех изменённых чанков в файл."""
        if not self._modified_chunks:
            return
        
        for index, chunk in self._modified_chunks.items():
            self._write_chunk(chunk)
        
        # Запись файла
        with open(self.path, "wb") as f:
            f.write(self._data)
        
        self._modified_chunks.clear()
    
    def _write_chunk(self, chunk: ChunkData):
        """Запись чанка в буфер данных."""
        # Сериализация NBT
        buf = io.BytesIO()
        chunk.nbt.write(buf, byteorder="big")
        raw_data = buf.getvalue()
        
        # Сжатие
        compressed = self._compress(raw_data, chunk.compression)
        
        # Формирование данных: длина (4 байта) + тип сжатия (1 байт) + данные
        length = len(compressed) + 1
        chunk_data = struct.pack(">I", length) + bytes([chunk.compression]) + compressed
        
        # Количество нужных секторов
        new_sectors = (len(chunk_data) + self.SECTOR_SIZE - 1) // self.SECTOR_SIZE
        
        loc = chunk.location
        
        if new_sectors <= loc.sector_count:
            # Данные помещаются на старое место
            offset = loc.byte_offset
            padded = chunk_data + bytes(loc.sector_count * self.SECTOR_SIZE - len(chunk_data))
            self._data[offset:offset + len(padded)] = padded
        else:
            # Нужна реаллокация - добавляем в конец файла
            new_offset = len(self._data) // self.SECTOR_SIZE
            
            # Обновляем таблицу расположения
            loc_offset = loc.index * 4
            self._data[loc_offset] = (new_offset >> 16) & 0xFF
            self._data[loc_offset + 1] = (new_offset >> 8) & 0xFF
            self._data[loc_offset + 2] = new_offset & 0xFF
            self._data[loc_offset + 3] = new_sectors
            
            # Добавляем данные
            padded = chunk_data + bytes(new_sectors * self.SECTOR_SIZE - len(chunk_data))
            self._data.extend(padded)


def iter_region_files(region_path: Path) -> Iterator[Path]:
    """Итератор по всем .mca файлам в папке region."""
    patterns = ["r.*.*.mca", "r_*_*.mca"]
    
    for pattern in patterns:
        yield from region_path.glob(pattern)


def parse_region_filename(filename: str) -> Optional[tuple[int, int]]:
    """
    Парсинг имени region файла для получения координат.
    
    Args:
        filename: Имя файла (r.0.0.mca или r_0_0.mca)
    
    Returns:
        (region_x, region_z) или None
    """
    name = filename.replace(".mca", "")
    
    # Формат r.X.Z или r_X_Z
    if name.startswith("r."):
        parts = name[2:].split(".")
    elif name.startswith("r_"):
        parts = name[2:].split("_")
    else:
        return None
    
    if len(parts) != 2:
        return None
    
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None
