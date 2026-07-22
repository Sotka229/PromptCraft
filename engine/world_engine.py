"""
World Engine - публичный фасад для выполнения команд над миром Minecraft.
"""

import shutil
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Callable
from datetime import datetime

from engine.region_io import RegionFile, iter_region_files
from engine.palette_ops import (
    BlockReplacement,
    SectionFilter,
    process_chunk_sections,
)
from engine.chunk_ops import BoundingBox, RegionPos


@dataclass
class OperationResult:
    """Результат выполнения операции."""
    success: bool
    chunks_processed: int = 0
    chunks_modified: int = 0
    replacements_total: int = 0
    regions_processed: int = 0
    errors: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0


@dataclass
class ProgressInfo:
    """Информация о прогрессе выполнения."""
    current_region: str = ""
    regions_done: int = 0
    regions_total: int = 0
    chunks_done: int = 0
    chunks_total: int = 0
    
    @property
    def percent(self) -> float:
        if self.regions_total == 0:
            return 0.0
        return (self.regions_done / self.regions_total) * 100


ProgressCallback = Callable[[ProgressInfo], None]


class WorldEngine:
    """
    Движок обработки миров Minecraft.
    
    Пример:
        engine = WorldEngine(region_path)
        
        replacements = [
            BlockReplacement.simple("minecraft:stone", "minecraft:gold_block"),
        ]
        
        result = engine.replace_blocks(
            replacements=replacements,
            section_filter=SectionFilter(y_min=-64, y_max=0),
        )
    """
    
    def __init__(
        self,
        region_path: Path,
        create_backup: bool = True,
        backup_suffix: str = ".bak",
        min_data_version: int = 2825,
    ):
        self.region_path = Path(region_path)
        self.create_backup = create_backup
        self.backup_suffix = backup_suffix
        self.min_data_version = min_data_version
        
        if not self.region_path.exists():
            raise FileNotFoundError(f"Region path not found: {region_path}")
    
    def _backup_file(self, filepath: Path):
        if not self.create_backup:
            return
        
        backup_path = filepath.with_suffix(filepath.suffix + self.backup_suffix)
        if not backup_path.exists():
            shutil.copy2(filepath, backup_path)
    
    def replace_blocks(
        self,
        replacements: list[BlockReplacement],
        section_filter: Optional[SectionFilter] = None,
        area: Optional[BoundingBox] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> OperationResult:
        """Замена блоков через манипуляцию палитрой."""
        start_time = datetime.now()
        result = OperationResult(success=True)
        
        if area:
            target_regions = set(area.iter_regions())
            region_files = [
                f for f in iter_region_files(self.region_path)
                if self._parse_region_pos(f) in target_regions
            ]
        else:
            region_files = list(iter_region_files(self.region_path))
        
        progress = ProgressInfo(regions_total=len(region_files))
        
        for region_file in region_files:
            progress.current_region = region_file.name
            
            try:
                self._backup_file(region_file)
                
                with RegionFile(region_file) as region:
                    for chunk in region.chunks():
                        if chunk.data_version < self.min_data_version:
                            continue
                        
                        result.chunks_processed += 1
                        progress.chunks_done += 1
                        
                        count = process_chunk_sections(
                            nbt_data=chunk.nbt,
                            replacements=replacements,
                            section_filter=section_filter,
                            min_data_version=self.min_data_version,
                        )
                        
                        if count > 0:
                            result.chunks_modified += 1
                            result.replacements_total += count
                            region.mark_modified(chunk)
                
                result.regions_processed += 1
                
            except Exception as e:
                result.errors.append(f"{region_file.name}: {str(e)}")
            
            progress.regions_done += 1
            if progress_callback:
                progress_callback(progress)
        
        result.duration_seconds = (datetime.now() - start_time).total_seconds()
        result.success = len(result.errors) == 0
        
        return result
    
    def _parse_region_pos(self, filepath: Path) -> Optional[RegionPos]:
        name = filepath.stem
        
        if name.startswith("r."):
            parts = name[2:].split(".")
        elif name.startswith("r_"):
            parts = name[2:].split("_")
        else:
            return None
        
        if len(parts) != 2:
            return None
        
        try:
            return RegionPos(x=int(parts[0]), z=int(parts[1]))
        except ValueError:
            return None
    
    def get_stats(self) -> dict:
        """Статистика о мире."""
        region_files = list(iter_region_files(self.region_path))
        
        total_chunks = 0
        for region_file in region_files:
            try:
                with RegionFile(region_file) as region:
                    total_chunks += sum(1 for _ in region.chunks())
            except Exception:
                pass
        
        return {
            "region_count": len(region_files),
            "chunk_count": total_chunks,
            "region_path": str(self.region_path),
        }


def create_engine_for_world(
    save_name: str,
    dimension: str = "overworld",
    **kwargs
) -> WorldEngine:
    """Создать движок для указанного мира."""
    from config import get_world_path
    
    region_path = get_world_path(save_name, dimension)
    
    if region_path is None:
        raise FileNotFoundError(f"World '{save_name}' dimension '{dimension}' not found")
    
    return WorldEngine(region_path, **kwargs)
