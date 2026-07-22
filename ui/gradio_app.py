"""
Gradio UI - веб-интерфейс для PromptCraft.
"""

import asyncio
import json
import re
from pathlib import Path

import gradio as gr

from config import config, list_available_worlds, get_world_path, set_saves_path
from engine import WorldEngine, BlockReplacement
from engine.palette_ops import SectionFilter, CONTAINER_BLOCKS
from engine.block_placer import place_blocks_bulk
from engine.structure_gen import generate_structure, estimate_block_count
from validator import CommandValidator, ValidationError, JobCommand, ReplaceBlocksOp
from validator.schemas import PlaceStructureOp, PlaceDatasetOp
from llm import OllamaProvider, get_provider
from llm.generation import run_generation


# Воздух не санируем при замене неизвестных блоков (он валиден всегда)
_DATASET_AIR = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}


# ---------------------------------------------------------------------------
# Светлая тема UI
# ---------------------------------------------------------------------------
# Кастомная СВЕТЛАЯ тема: зелёные акценты под Minecraft, чистые светлые фоны.
# Шрифты — системные (без обращения к Google Fonts, чтобы работало офлайн).
LIGHT_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.emerald,
    secondary_hue=gr.themes.colors.green,
    neutral_hue=gr.themes.colors.slate,
    text_size=gr.themes.sizes.text_lg,   # крупнее базовый шрифт всего UI
    font=("system-ui", "Segoe UI", "Roboto", "Helvetica", "Arial", "sans-serif"),
).set(
    body_background_fill="#f3f6f9",
    block_background_fill="#ffffff",
    block_border_color="#e3e8ef",
    block_title_text_weight="600",
    button_primary_text_color="#ffffff",
)

# Принудительно включаем светлый режим, даже если в системе/браузере выбрана
# тёмная тема. Gradio читает query-параметр ?__theme=light — дописываем его
# редиректом в <head> (один раз, защита от зацикливания через проверку).
_FORCE_LIGHT_HEAD = """
<script>
  (function () {
    try {
      var url = new URL(window.location.href);
      if (url.searchParams.get('__theme') !== 'light') {
        url.searchParams.set('__theme', 'light');
        window.location.replace(url.href);
      }
    } catch (e) {}
  })();
</script>
"""

# Адаптивность под 16:9 + крупный читаемый JSON. Шрифт компонентов задаёт тема
# (text_lg); CSS добавляет то, что тема не покрывает: ширину контейнера под
# широкие экраны, размер моноширинного редактора и поведение на узких экранах.
_UI_CSS = """
/* Широкие 16:9 мониторы: используем ширину, на сверхшироких — центрируем */
.gradio-container {
    max-width: 2000px !important;
    margin-left: auto !important;
    margin-right: auto !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
}
/* JSON-редактор (CodeMirror) сам не наследует размер темы — задаём явно */
.gradio-container .cm-editor .cm-content,
.gradio-container .cm-editor .cm-gutters {
    font-size: 15px !important;
    line-height: 1.55 !important;
}
/* Узкие экраны / портрет: на всю ширину, шрифт чуть компактнее.
   Колонки Gradio при нехватке ширины и так переносятся в столбик (flex-wrap). */
@media (max-width: 900px) {
    .gradio-container {
        max-width: 100% !important;
        padding-left: 0.6rem !important;
        padding-right: 0.6rem !important;
        font-size: 15px !important;
    }
}
"""


def _resolve_origin(origin, user_prompt: str = ""):
    """Если origin равен дефолту (0,64,0) — вытащить 3 числа из промта пользователя
    (координаты из текста запроса). Иначе вернуть origin как есть."""
    ox, oy, oz = origin
    if (ox, oy, oz) == (0, 64, 0) and user_prompt:
        coords = re.findall(r"-?\d+", user_prompt)
        if len(coords) >= 3:
            return int(coords[0]), int(coords[1]), int(coords[2])
    return (ox, oy, oz)


def place_dataset_blocks(
    query: str,
    origin: tuple[int, int, int],
    region_path,
    *,
    create_backup: bool = True,
    max_blocks: int = 500_000,
    n: int = 5,
    search_fn=None,
    load_fn=None,
    place_fn=None,
    dataset_dir: str | None = None,
    valid_names: set[str] | None = None,
) -> dict:
    """
    Найти структуру в датасете по текстовому запросу (RAG) и разместить её в мире.

    Ядро операции place_dataset (вызывается из execute_command). Зависимости
    инжектируются (search_fn/load_fn/place_fn/dataset_dir/valid_names); по умолчанию
    подставляются реальные — это делает функцию юнит-тестируемой без ChromaDB,
    датасета и Gradio.

    Алгоритм:
      1. RAG-поиск n кандидатов по запросу.
      2. Перебор кандидатов: выбирается ПЕРВЫЙ, у кого блоков <= max_blocks
         (защита от гигантских структур — в датасете есть полрегиона / десятки
         тысяч блоков). Превысившие лимит складываются в skipped.
      3. (опц.) неизвестные имена блоков → minecraft:stone (по valid_names).
      4. Сдвиг блоков на origin и размещение через place_blocks_bulk.

    Returns:
        {"placed", "errors", "chosen"|None, "candidates", "skipped", "replaced_unknown"}
    """
    if search_fn is None:
        from knowledge.structure_rag import get_structure_rag
        search_fn = lambda q, k: get_structure_rag().search(q, n=k)
    if load_fn is None:
        from knowledge.structure_nbt import load_structure_nbt
        load_fn = load_structure_nbt
    if place_fn is None:
        place_fn = place_blocks_bulk
    if dataset_dir is None:
        dataset_dir = config.dataset.dataset_dir

    result = {
        "placed": 0,
        "errors": [],
        "chosen": None,
        "candidates": [],
        "skipped": [],
        "replaced_unknown": 0,
    }

    candidates = search_fn(query, n) or []
    result["candidates"] = candidates
    if not candidates:
        result["errors"].append(
            f"По запросу '{query}' ничего не найдено "
            f"(индекс датасета пуст или ещё не построен)"
        )
        return result

    base = Path(dataset_dir) if dataset_dir else Path(".")
    chosen = None
    chosen_blocks = None
    for cand in candidates:
        nbt_path = base / cand.get("nbt_file", "")
        try:
            blocks_rel = load_fn(nbt_path)
        except Exception as e:
            result["errors"].append(f"Не удалось загрузить {cand.get('nbt_file')}: {e}")
            continue
        if len(blocks_rel) <= max_blocks:
            chosen = dict(cand)
            chosen["block_count"] = len(blocks_rel)
            chosen_blocks = blocks_rel
            break
        result["skipped"].append({"id": cand.get("id"), "block_count": len(blocks_rel)})

    if chosen is None:
        if result["skipped"]:
            result["errors"].append(
                f"Все найденные структуры превышают лимит {max_blocks} блоков "
                f"(пропущено: {len(result['skipped'])}) — ничего не размещено"
            )
        return result

    # Санация имён блоков: неизвестные → камень (форма структуры сохраняется).
    if valid_names:
        sanitized = []
        replaced = 0
        for dx, dy, dz, name in chosen_blocks:
            if name not in valid_names and name not in _DATASET_AIR:
                name = "minecraft:stone"
                replaced += 1
            sanitized.append((dx, dy, dz, name))
        chosen_blocks = sanitized
        result["replaced_unknown"] = replaced

    ox, oy, oz = origin
    blocks_world = [(ox + dx, oy + dy, oz + dz, name) for dx, dy, dz, name in chosen_blocks]

    try:
        place_result = place_fn(
            region_path=region_path,
            blocks=blocks_world,
            create_backup=create_backup,
        )
    except Exception as e:
        result["errors"].append(f"Размещение не удалось: {e}")
        return result

    result["placed"] = place_result.get("placed", 0)
    result["errors"].extend(place_result.get("errors", []))
    result["chosen"] = chosen
    return result


def get_available_models() -> list[str]:
    provider = OllamaProvider()
    models = provider.list_models()
    return models if models else ["llama3.1:8b"]


def apply_custom_path(path_str: str):
    if not path_str.strip():
        return "⚠️ Введите путь", gr.update()
    exists = set_saves_path(path_str)
    if not exists:
        return f"❌ Путь не существует: {path_str}", gr.update()
    worlds = list_available_worlds()
    if not worlds:
        return f"✅ Путь установлен, но миры не найдены", gr.update(choices=["(нет миров)"], value=None)
    return f"✅ Путь установлен. Найдено миров: {len(worlds)}", gr.update(choices=worlds, value=worlds[0])


def refresh_worlds():
    worlds = list_available_worlds()
    if not worlds:
        return gr.update(choices=["(нет миров)"], value=None)
    return gr.update(choices=worlds, value=worlds[0])


def refresh_models():
    models = get_available_models()
    if not models:
        return gr.update(choices=["(нет моделей)"], value=None)
    return gr.update(choices=models, value=models[0])


def check_ollama_status():
    provider = OllamaProvider()
    if provider.is_available():
        models = provider.list_models()
        if models:
            return f"✅ Ollama доступна. Моделей: {len(models)}: {', '.join(models[:5])}"
        return "✅ Ollama доступна, но модели не найдены. Выполните: ollama pull llama3.1:8b"
    return "❌ Ollama недоступна. Запустите: ollama serve"


def get_world_info(world_name: str, dimension: str):
    if not world_name or world_name == "(нет миров)":
        return "Выберите мир"
    region_path = get_world_path(world_name, dimension)
    if region_path is None:
        return f"❌ Измерение '{dimension}' не найдено в мире '{world_name}'"
    try:
        engine = WorldEngine(region_path, create_backup=False)
        stats = engine.get_stats()
        return f"✅ Мир найден\n📁 Путь: {stats['region_path']}\n🗺️ Регионов: {stats['region_count']}\n📦 Чанков: {stats['chunk_count']}"
    except Exception as e:
        return f"❌ Ошибка: {e}"


def check_block_db_status():
    """Статус векторной БД блоков."""
    try:
        from knowledge import get_block_db
        db = get_block_db()
        if db.is_ready and db.count() > 0:
            return f"✅ База блоков готова: {db.count()} блоков проиндексировано"
        elif db.is_ready:
            return "⚠️ База блоков пуста (нет подключения к интернету?)"
        return "🔄 База блоков инициализируется..."
    except Exception as e:
        return f"❌ Ошибка БД: {e}"


async def generate_command(
    prompt: str,
    world_name: str,
    dimension: str,
    model_name: str,
    provider_name: str = "ollama",
    api_key: str = "",
    deepseek_model: str = "deepseek-v4-flash",
    loop_until_valid: bool = True,
    max_attempts: float = 4,
    temperature: float = 0.1,
):
    """Генерация команды через LLM (Ollama или DeepSeek) с RAG и ретраями до валидной схемы."""
    if not prompt.strip():
        return "Введите запрос", "{}"
    if not world_name or world_name == "(нет миров)":
        return "Выберите мир", "{}"

    provider_name = (provider_name or "ollama").strip().lower()

    # температура из слайдера; защищаемся от мусора и держим в разумном диапазоне
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        temperature = 0.1
    temperature = max(0.0, min(temperature, 1.0))

    if provider_name == "deepseek":
        provider = get_provider("deepseek", deepseek_model=deepseek_model, api_key=api_key, temperature=temperature)
        backend_label = f"DeepSeek/{deepseek_model}"
        if not provider.is_available():
            return "❌ DeepSeek недоступен: проверьте API-ключ и интернет", "{}"
    else:
        if not model_name or model_name == "(нет моделей)":
            return "Выберите модель Ollama", "{}"
        provider = get_provider("ollama", ollama_model=model_name, temperature=temperature)
        backend_label = f"Ollama/{model_name}"
        if not provider.is_available():
            return "❌ Ollama недоступна. Запустите: ollama serve", "{}"

    # RAG 1: семантический поиск блоков по имени
    relevant_blocks = None
    try:
        from knowledge import get_block_db
        db = get_block_db()
        if db.is_ready and db.count() > 0:
            relevant_blocks = db.search(prompt, n=20)
    except Exception:
        pass

    # Число попыток: 1 если петля выключена, иначе ограничиваем диапазоном 1..10
    attempts = max(1, min(int(max_attempts or 1), 10)) if loop_until_valid else 1

    ok, detail, json_str, _used, tokens = await run_generation(
        provider,
        prompt,
        dimension,
        relevant_blocks=relevant_blocks,
        attempts=attempts,
    )

    rag_note = f" | RAG: {len(relevant_blocks)} блоков" if relevant_blocks else ""
    attempt_note = f" | {detail}" if attempts > 1 else ""
    temp_note = f" | t={temperature:g}"

    if ok:
        return (
            f"✅ Готово ({backend_label}, токенов: {tokens}{temp_note}{attempt_note}{rag_note})",
            json_str,
        )
    return (
        f"⚠️ Валидная команда не получена за {attempts} попыт(ок). "
        f"Последняя проблема: {detail}. Увеличь число попыток или смени модель/запрос.",
        json_str,
    )


def validate_command(json_str: str, world_name: str = ""):
    if not json_str.strip() or json_str == "{}":
        return "Сначала сгенерируйте команду"

    validator = CommandValidator()
    try:
        command = validator.validate_json(json_str)
    except ValidationError as e:
        details = "\n".join(f"  • {d}" for d in e.details) if e.details else ""
        return f"❌ Ошибка валидации: {e.message}\n{details}"
    except Exception as e:
        return f"❌ Ошибка: {e}"

    display_world = world_name or command.world.dimension
    ops_info = []
    for op in command.operations:
        if isinstance(op, ReplaceBlocksOp):
            ops_info.append(f"  • Замена {', '.join(op.from_blocks)} → {op.to.name}")
        elif isinstance(op, PlaceStructureOp):
            est = estimate_block_count(op.structure_type, op.size, op.height)
            ops_info.append(
                f"  • Структура: {op.structure_type} в {op.origin} "
                f"(~{est} блоков, материал: {op.wall_block})"
            )

    return f"""✅ Команда валидна

Мир: {display_world} ({command.world.dimension})
Операций: {len(command.operations)}
{chr(10).join(ops_info)}"""


def execute_command(json_str: str, world_name: str, create_backup: bool, user_prompt: str = "", progress=gr.Progress()):
    if not json_str.strip() or json_str == "{}":
        return "Сначала сгенерируйте команду"

    validator = CommandValidator()
    try:
        command = validator.validate_json(json_str)
    except ValidationError as e:
        return f"❌ Ошибка валидации: {e.message}"
    except Exception as e:
        return f"❌ Ошибка парсинга: {e}"

    region_path = get_world_path(world_name, command.world.dimension)
    if region_path is None:
        return f"❌ Мир не найден: {world_name} / {command.world.dimension}"

    try:
        engine = WorldEngine(
            region_path,
            create_backup=create_backup,
            min_data_version=config.engine.min_data_version,
        )

        total_result = {
            "chunks_processed": 0,
            "chunks_modified": 0,
            "replacements_total": 0,
            "blocks_placed": 0,
            "errors": [],
            "schem_path": None,
        }

        op_labels = {
            "ReplaceBlocksOp": "замена блоков по миру (скан всех чанков)",
            "PlaceStructureOp": "построение структуры",
            "PlaceDatasetOp": "поиск + размещение структуры из датасета",
        }
        for i, op in enumerate(command.operations):
            label = op_labels.get(type(op).__name__, "операция")
            progress((i + 1) / len(command.operations),
                     desc=f"Операция {i+1}/{len(command.operations)}: {label}")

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
                result = engine.replace_blocks(
                    replacements=replacements,
                    section_filter=section_filter,
                )
                total_result["chunks_processed"] += result.chunks_processed
                total_result["chunks_modified"] += result.chunks_modified
                total_result["replacements_total"] += result.replacements_total
                total_result["errors"].extend(result.errors)

            elif isinstance(op, PlaceStructureOp):
                # Генерируем список блоков алгоритмически
                blocks = generate_structure(
                    structure_type=op.structure_type,
                    origin_x=op.origin[0],
                    origin_y=op.origin[1],
                    origin_z=op.origin[2],
                    size=op.size,
                    height=op.height,
                    wall_block=op.wall_block,
                    roof_block=op.roof_block,
                    floor_block=op.floor_block,
                    accent_block=op.accent_block,
                )

                # Экспортируем .schem параллельно с размещением в мире
                try:
                    from engine.schematic_exporter import export_schematic, structure_to_relative
                    from pathlib import Path
                    schem_dir = Path(region_path).parent.parent / "schematics"
                    schem_dir.mkdir(parents=True, exist_ok=True)
                    rel_blocks = structure_to_relative(blocks, op.origin)
                    schem_name = f"{op.structure_type}_{op.origin[0]}_{op.origin[1]}_{op.origin[2]}"
                    schem_path = export_schematic(rel_blocks, schem_dir / schem_name, name=schem_name)
                    total_result["schem_path"] = str(schem_path)
                except Exception as schem_err:
                    total_result["errors"].append(f"Экспорт .schem: {schem_err}")

                place_result = place_blocks_bulk(
                    region_path=region_path,
                    blocks=blocks,
                    create_backup=create_backup,
                )
                total_result["blocks_placed"] += place_result["placed"]
                total_result["errors"].extend(place_result["errors"])

            elif isinstance(op, PlaceDatasetOp):
                try:
                    ox, oy, oz = _resolve_origin(op.origin, user_prompt)
                    # допустимые имена блоков для санации неизвестных → камень
                    valid_names = None
                    try:
                        from knowledge import get_block_db
                        valid_names = get_block_db().get_all_names() or None
                    except Exception:
                        valid_names = None
                    ds = place_dataset_blocks(
                        op.query,
                        (ox, oy, oz),
                        region_path,
                        create_backup=create_backup,
                        max_blocks=command.limits.max_blocks,
                        valid_names=valid_names,
                    )
                    total_result["blocks_placed"] += ds["placed"]
                    total_result["errors"].extend(ds["errors"])
                    if ds["chosen"]:
                        total_result.setdefault("dataset_matches", []).append(ds["chosen"])
                except Exception as de:
                    total_result["errors"].append(f"place_dataset '{op.query}': {de}")

        errors_str = ""
        if total_result["errors"]:
            errors_str = "\n\n⚠️ Ошибки:\n" + "\n".join(
                f"  • {e}" for e in total_result["errors"][:5]
            )

        stats = f"""✅ Выполнено успешно!

📊 Статистика:"""
        if total_result["chunks_processed"] > 0:
            stats += f"""
  • Обработано чанков: {total_result['chunks_processed']}
  • Изменено чанков: {total_result['chunks_modified']}
  • Замен в палитрах: {total_result['replacements_total']}"""
        if total_result["blocks_placed"] > 0:
            stats += f"""
  • Размещено блоков: {total_result['blocks_placed']}"""
        if total_result.get("schem_path"):
            stats += f"""
  • Схематика: {total_result['schem_path']}"""
        if total_result.get("dataset_matches"):
            for m in total_result["dataset_matches"]:
                stats += (
                    f"\n  • Из датасета: «{(m.get('prompt') or '')[:50]}» "
                    f"(id {m.get('id')}, {m.get('block_count')} блоков)"
                )

        stats += f"\n\n💾 Бэкап: {'создан' if create_backup else 'не создавался'}{errors_str}"
        return stats

    except Exception as e:
        return f"❌ Ошибка выполнения: {e}"


def create_app() -> gr.Blocks:
    available_models = get_available_models()

    with gr.Blocks(title=config.app_title, fill_width=True) as app:
        gr.Markdown(f"# 🎮 {config.app_title}")
        gr.Markdown("Генерация и модификация миров Minecraft с помощью AI")

        with gr.Row():
            # Левая колонка
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Настройки")

                ollama_status = gr.Textbox(
                    label="Статус Ollama",
                    value=check_ollama_status,
                    interactive=False,
                )
                refresh_ollama_btn = gr.Button("🔄 Проверить Ollama", size="sm")
                refresh_ollama_btn.click(check_ollama_status, outputs=ollama_status)

                block_db_status = gr.Textbox(
                    label="База блоков (RAG)",
                    value=check_block_db_status,
                    interactive=False,
                )

                gr.Markdown("---")
                gr.Markdown("**🤖 Модель**")
                model_dropdown = gr.Dropdown(
                    label="Ollama модель",
                    choices=available_models,
                    value=available_models[0] if available_models else None,
                    interactive=True,
                )
                refresh_models_btn = gr.Button("🔄 Обновить список моделей", size="sm")
                refresh_models_btn.click(refresh_models, outputs=model_dropdown)

                gr.Markdown("**🌐 Бэкенд LLM**")
                provider_radio = gr.Radio(
                    label="Провайдер",
                    choices=[("Ollama (локально)", "ollama"), ("DeepSeek (облако)", "deepseek")],
                    value="ollama",
                )
                api_key_input = gr.Textbox(
                    label="DeepSeek API-ключ",
                    type="password",
                    value=config.deepseek.api_key,
                    placeholder="sk-... (нужен только для DeepSeek)",
                )
                deepseek_model_input = gr.Textbox(
                    label="Модель DeepSeek",
                    value=config.deepseek.default_model,
                    placeholder="deepseek-v4-flash | deepseek-v4-pro",
                )

                gr.Markdown("**🌡️ Температура генерации**")
                temperature_slider = gr.Slider(
                    label="Температура",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=config.ollama.temperature,
                    info="Ниже — стабильнее и детерминированнее (надёжный JSON); "
                         "выше — разнообразнее, но рискованнее. Работает для Ollama и DeepSeek.",
                )

                gr.Markdown("**🔁 Надёжность JSON**")
                loop_checkbox = gr.Checkbox(
                    label="Повторять, пока команда не пройдёт валидацию",
                    value=True,
                )
                max_attempts_number = gr.Number(
                    label="Макс. попыток",
                    value=4, minimum=1, maximum=10, step=1,
                )

                gr.Markdown("---")
                gr.Markdown("**📂 Путь к папке saves**")
                gr.Markdown("_Если используешь CurseForge/Prism/MultiMC — укажи путь вручную._")
                custom_path_input = gr.Textbox(
                    label="Путь к saves",
                    placeholder=r"C:\Users\...\saves",
                    value=str(config.engine.saves_path),
                    interactive=True,
                )
                apply_path_btn = gr.Button("📁 Применить путь", size="sm")
                path_status = gr.Textbox(label="Статус пути", interactive=False, lines=1)

                gr.Markdown("---")
                world_dropdown = gr.Dropdown(
                    label="Мир",
                    choices=list_available_worlds() or ["(нет миров)"],
                    value=None,
                    interactive=True,
                )
                dimension_dropdown = gr.Dropdown(
                    label="Измерение",
                    choices=["overworld", "the_nether", "the_end"],
                    value="overworld",
                    interactive=True,
                )
                refresh_worlds_btn = gr.Button("🔄 Обновить список миров", size="sm")
                refresh_worlds_btn.click(refresh_worlds, outputs=world_dropdown)

                world_info = gr.Textbox(
                    label="Информация о мире",
                    value="Выберите мир",
                    interactive=False,
                    lines=4,
                )
                world_dropdown.change(get_world_info, inputs=[world_dropdown, dimension_dropdown], outputs=world_info)
                dimension_dropdown.change(get_world_info, inputs=[world_dropdown, dimension_dropdown], outputs=world_info)

                gr.Markdown("---")
                backup_checkbox = gr.Checkbox(label="Создавать бэкап", value=True)

            # Правая колонка
            with gr.Column(scale=2):
                gr.Markdown("### 💬 Запрос")
                prompt_input = gr.Textbox(
                    label="Опишите что нужно сделать",
                    placeholder="Например: Построй каменный дом на координатах 100 64 200",
                    lines=3,
                )

                with gr.Row():
                    generate_btn = gr.Button("🤖 Сгенерировать команду", variant="primary")
                    validate_btn = gr.Button("✅ Проверить")
                    execute_btn = gr.Button("🚀 Выполнить", variant="stop")

                generation_status = gr.Textbox(label="Статус генерации", interactive=False)
                json_output = gr.Code(label="JSON команда", language="json", interactive=True, lines=20)
                validation_result = gr.Textbox(label="Результат валидации", interactive=False, lines=6)
                execution_result = gr.Textbox(label="Результат выполнения", interactive=False, lines=8)

        # События
        apply_path_btn.click(
            apply_custom_path,
            inputs=[custom_path_input],
            outputs=[path_status, world_dropdown],
        )
        generate_btn.click(
            lambda *a: asyncio.run(generate_command(*a)),
            inputs=[prompt_input, world_dropdown, dimension_dropdown, model_dropdown,
                    provider_radio, api_key_input, deepseek_model_input,
                    loop_checkbox, max_attempts_number, temperature_slider],
            outputs=[generation_status, json_output],
        )
        validate_btn.click(
            validate_command,
            inputs=[json_output, world_dropdown],
            outputs=[validation_result],
        )
        execute_btn.click(
            execute_command,
            inputs=[json_output, world_dropdown, backup_checkbox, prompt_input],
            outputs=[execution_result],
        )

        gr.Markdown("### 📝 Примеры запросов")
        gr.Examples(
            examples=[
                ["Замени весь камень под землёй (Y от -64 до 0) на золотые блоки"],
                ["Замени deepslate на обсидиан, пропуская секции с сундуками"],
                ["Построй каменную башню на 0 64 0 высотой 20 блоков"],
                ["Построй пирамиду из песчаника на 50 64 50"],
                ["Построй средневековый замок на 100 64 200"],
                ["Построй пиратский корабль на -50 70 300"],
            ],
            inputs=[prompt_input],
        )

    return app


def launch_app(share: bool = False, server_port: int | None = None):
    from knowledge import get_block_db
    get_block_db()     # инициализируем базу блоков до старта UI

    # Прогреваем RAG датасета структур ДО старта UI. Иначе первый place_dataset
    # («построй корабль») платит ~15-20с за ленивую загрузку sentence-transformers
    # модели + индекса прямо во время выполнения — без прогресса это выглядит как
    # зависание. Если OSU_INDEX_PATH не задан, ensure_ready() мгновенно возвращается.
    try:
        from knowledge.structure_rag import get_structure_rag
        rag = get_structure_rag()
        cnt = rag.count()
        if cnt > 0:
            print(f"📦 RAG структур готов: {cnt} структур (place_dataset включён)")
        else:
            print("ℹ️ RAG структур пуст — place_dataset недоступен "
                  "(не задан OSU_INDEX_PATH или индекс не построен)")
    except Exception as e:
        print(f"⚠️ RAG структур не прогрелся: {e}")

    app = create_app()
    app.launch(
        share=share,
        server_port=server_port or config.ui_port,
        server_name="127.0.0.1",
        theme=LIGHT_THEME,
        css=_UI_CSS,
        head=_FORCE_LIGHT_HEAD,
    )
