#!/usr/bin/env python3
"""
PromptCraft - генерация контента с помощью LLM.

Запуск:
    python main.py              # Gradio веб-интерфейс
    python main.py --cli        # CLI режим
    python main.py --help       # Справка

Установка зависимостей:
    pip install nbtlib pydantic gradio httpx python-dotenv
"""

import sys
import os

# Добавляем текущую директорию в path для импортов
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
from pathlib import Path

from config import config, list_available_worlds, get_world_path
from engine import WorldEngine, BlockReplacement
from engine.palette_ops import SectionFilter, CONTAINER_BLOCKS
from validator import CommandValidator, ValidationError, ReplaceBlocksOp
from llm import OllamaProvider


def run_ui(args):
    """Запуск веб-интерфейса."""
    from ui import launch_app
    
    print(f"🎮 Запуск {config.app_title}")
    print(f"📂 Папка saves: {config.engine.saves_path}")
    
    worlds = list_available_worlds()
    if worlds:
        print(f"🗺️ Найдено миров: {len(worlds)}")
    else:
        print("⚠️ Миры не найдены. Проверьте путь к saves.")
    
    launch_app(share=args.share, server_port=args.port)


def run_cli(args):
    """CLI режим."""
    print(f"🎮 PromptCraft CLI")
    
    if args.list_worlds:
        worlds = list_available_worlds()
        if worlds:
            print(f"\n📂 Доступные миры ({config.engine.saves_path}):")
            for w in worlds:
                print(f"  • {w}")
        else:
            print("❌ Миры не найдены")
        return
    
    if args.check_ollama:
        provider = OllamaProvider()
        if provider.is_available():
            models = provider.list_models()
            print(f"✅ Ollama доступна: {config.ollama.base_url}")
            print(f"📦 Модели: {', '.join(models) if models else 'не найдены'}")
        else:
            print(f"❌ Ollama недоступна: {config.ollama.base_url}")
            print("   Запустите: ollama serve")
        return
    
    if args.execute:
        execute_from_file(args.execute, args.backup)
        return
    
    interactive_mode()


def execute_from_file(filepath: str, create_backup: bool = True):
    """Выполнение команды из JSON файла."""
    path = Path(filepath)
    
    if not path.exists():
        print(f"❌ Файл не найден: {filepath}")
        return
    
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Ошибка парсинга JSON: {e}")
        return
    
    validator = CommandValidator()
    
    try:
        command = validator.validate(data)
    except ValidationError as e:
        print(f"❌ Ошибка валидации: {e.message}")
        for d in e.details:
            print(f"   • {d}")
        return
    
    print(f"📋 Команда: {path.name}")
    print(f"🗺️ Мир: {command.world.save_name} ({command.world.dimension})")
    print(f"⚡ Операций: {len(command.operations)}")
    
    response = input("\nВыполнить? [y/N]: ").strip().lower()
    if response != "y":
        print("Отменено")
        return
    
    region_path = get_world_path(command.world.save_name, command.world.dimension)
    if region_path is None:
        print(f"❌ Мир не найден: {command.world.save_name}")
        return
    
    engine = WorldEngine(region_path, create_backup=create_backup)
    
    for i, op in enumerate(command.operations):
        print(f"\n[{i+1}/{len(command.operations)}] Выполнение операции...")
        
        if isinstance(op, ReplaceBlocksOp):
            replacements = [
                BlockReplacement.simple(from_block, op.to.name)
                for from_block in op.from_blocks
            ]
            
            section_filter = None
            if op.y_min is not None or op.y_max is not None or op.skip_containers:
                section_filter = SectionFilter(
                    y_min=op.y_min,
                    y_max=op.y_max,
                    skip_if_contains=CONTAINER_BLOCKS if op.skip_containers else set(),
                )
            
            def progress_cb(p):
                print(f"  Регион {p.regions_done}/{p.regions_total}: {p.current_region}", end="\r")
            
            result = engine.replace_blocks(
                replacements=replacements,
                section_filter=section_filter,
                progress_callback=progress_cb,
            )
            
            print(f"\n  ✅ Готово: {result.chunks_modified} чанков изменено, "
                  f"{result.replacements_total} замен")
    
    print("\n🎉 Выполнено!")


def interactive_mode():
    """Интерактивный CLI режим."""
    print("\n📝 Интерактивный режим (Ctrl+C для выхода)")
    print("Команды: worlds, ollama, quit")
    
    while True:
        try:
            cmd = input("\n> ").strip()
            
            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "worlds":
                worlds = list_available_worlds()
                for w in worlds:
                    print(f"  • {w}")
            elif cmd == "ollama":
                provider = OllamaProvider()
                print("✅" if provider.is_available() else "❌", "Ollama")
            else:
                print("Команды: worlds, ollama, quit")
                
        except KeyboardInterrupt:
            print("\n")
            break
    
    print("👋 До свидания!")


def main():
    parser = argparse.ArgumentParser(
        description="PromptCraft - генерация контента с помощью LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python main.py                 Запустить веб-интерфейс
  python main.py --cli           Интерактивный CLI режим
  python main.py --list-worlds   Показать доступные миры
  python main.py --check-ollama  Проверить подключение к Ollama
  python main.py -e command.json Выполнить команду из файла

Установка зависимостей:
  pip install nbtlib pydantic gradio httpx python-dotenv
        """,
    )
    
    parser.add_argument("--cli", action="store_true", help="CLI режим")
    parser.add_argument("--share", action="store_true", help="Публичная ссылка Gradio")
    parser.add_argument("--port", type=int, default=None, help="Порт веб-интерфейса")
    parser.add_argument("--list-worlds", "-l", action="store_true", help="Список миров")
    parser.add_argument("--check-ollama", action="store_true", help="Проверить Ollama")
    parser.add_argument("--execute", "-e", type=str, metavar="FILE", help="Выполнить JSON")
    parser.add_argument("--no-backup", action="store_false", dest="backup", help="Без бэкапа")
    
    args = parser.parse_args()
    
    if args.cli or args.list_worlds or args.check_ollama or args.execute:
        run_cli(args)
    else:
        run_ui(args)


if __name__ == "__main__":
    main()
