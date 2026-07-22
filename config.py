"""
Конфигурация проекта.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _hf_model_cached_on_disk(model_name: str) -> bool:
    """Лежит ли модель sentence-transformers в локальном кэше HuggingFace.

    Проверка идёт ПО ДИСКУ (без импорта huggingface_hub) — чтобы можно было
    выставить офлайн-режим ещё ДО первого импорта hub/transformers (иначе их
    OFFLINE-константа уже зафиксируется из окружения и поздняя правда не поможет).
    """
    repo = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    folder = "models--" + repo.replace("/", "--")
    bases = []
    if os.environ.get("HF_HUB_CACHE"):
        bases.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        bases.append(Path(os.environ["HF_HOME"]) / "hub")
    bases.append(Path.home() / ".cache" / "huggingface" / "hub")
    for base in bases:
        snap = base / folder / "snapshots"
        try:
            if snap.is_dir() and any(snap.iterdir()):
                return True
        except OSError:
            continue
    return False


def enable_hf_offline_if_cached(model_name: str, *, is_cached=None) -> bool:
    """Если модель уже в кэше HF — включить офлайн-режим (HF_HUB_OFFLINE /
    TRANSFORMERS_OFFLINE), чтобы sentence-transformers не висел на онлайн-проверке
    обновлений при нестабильном интернете (видно как ReadTimeoutError к
    huggingface.co + «Retrying [Retry 1/5]» при старте). Загрузка тогда идёт
    мгновенно из локального кэша.

    Если модели в кэше НЕТ — ничего не трогаем (первая загрузка требует сети).
    Уже заданный пользователем HF_HUB_OFFLINE уважаем и не перетираем.

    Вызывать КАК МОЖНО РАНЬШЕ, до импорта huggingface_hub/transformers.
    Возвращает True, если офлайн-режим включён этим вызовом.
    """
    if os.environ.get("HF_HUB_OFFLINE") is not None:
        return False
    check = is_cached or _hf_model_cached_on_disk
    try:
        cached = check(model_name)
    except Exception:
        return False
    if not cached:
        return False
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return True


def get_minecraft_saves_path() -> Path:
    """Путь к сохранениям Minecraft по умолчанию."""
    env_path = os.environ.get("MINECRAFT_SAVES_PATH", "")
    if env_path:
        return Path(env_path)

    if os.name == "nt":  # Windows
        appdata = os.environ.get("APPDATA", "")
        return Path(appdata) / ".minecraft" / "saves"
    else:
        return Path.home() / ".minecraft" / "saves"


@dataclass
class EngineConfig:
    saves_path: Path = field(default_factory=get_minecraft_saves_path)
    create_backup: bool = True
    backup_suffix: str = ".bak"
    min_data_version: int = 2825
    max_blocks_per_operation: int = 500_000
    max_regions_per_job: int = 64
    y_min: int = -64
    y_max: int = 320
    debug: bool = True


@dataclass
class OllamaConfig:
    base_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    default_model: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
    )
    timeout: float = 120.0
    # Дефолт низкий — для структурированного JSON важна детерминированность.
    # Пользователь может поднять через слайдер в UI.
    temperature: float = 0.1


@dataclass
class DeepSeekConfig:
    api_key: str = field(
        default_factory=lambda: os.environ.get("DEEPSEEK_API_KEY", "")
    )
    base_url: str = field(
        default_factory=lambda: os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )
    default_model: str = field(
        default_factory=lambda: os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
    )
    timeout: float = 120.0
    temperature: float = 0.1
    max_tokens: int = 4096


@dataclass
class DatasetConfig:
    """Phase 2 — корпус реальных структур osu.ai (~16 500 .nbt + _index.jsonl).

    Пути НЕ хардкодятся: задаются переменными окружения или из UI/CLI.
      OSU_DATASET_DIR       — папка с .nbt файлами
      OSU_INDEX_PATH        — путь к _index.jsonl
      STRUCTURE_EMBED_MODEL — многоязычная sentence-transformers модель
                              (двуязычный датасет EN/RU → нужен multilingual эмбеддер)
    """
    dataset_dir: str = field(
        default_factory=lambda: os.environ.get("OSU_DATASET_DIR", "")
    )
    index_path: str = field(
        default_factory=lambda: os.environ.get("OSU_INDEX_PATH", "")
    )
    embed_model: str = field(
        default_factory=lambda: os.environ.get(
            "STRUCTURE_EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
        )
    )


@dataclass
class AppConfig:
    engine: EngineConfig = field(default_factory=EngineConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    deepseek: DeepSeekConfig = field(default_factory=DeepSeekConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    ui_port: int = 7860
    app_title: str = "PromptCraft"


config = AppConfig()


def set_saves_path(path_str: str) -> bool:
    """Установить кастомный путь к папке saves. Возвращает True если путь существует."""
    p = Path(path_str.strip())
    config.engine.saves_path = p
    return p.exists()


def get_world_path(save_name: str, dimension: str = "overworld") -> Path | None:
    """Путь к папке region для мира."""
    world_path = config.engine.saves_path / save_name

    if not world_path.exists():
        return None

    if dimension == "overworld":
        region_path = world_path / "region"
    elif dimension == "the_nether":
        region_path = world_path / "DIM-1" / "region"
    elif dimension == "the_end":
        region_path = world_path / "DIM1" / "region"
    else:
        return None

    return region_path if region_path.exists() else None


def list_available_worlds() -> list[str]:
    """Список доступных миров."""
    saves_path = config.engine.saves_path

    if not saves_path.exists():
        return []

    worlds = []
    for item in saves_path.iterdir():
        if item.is_dir() and (item / "level.dat").exists():
            worlds.append(item.name)

    return sorted(worlds)
