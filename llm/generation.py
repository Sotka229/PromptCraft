"""
Оркестрация генерации команды: LLM -> извлечение JSON -> полная валидация,
с ретрай-петлёй. Вынесено из UI, чтобы логика была юнит-тестируемой без Gradio.
"""

import json
from typing import Optional

from validator import CommandValidator, ValidationError


def _format_feedback(error: str, prev_json: str) -> str:
    """Корректирующее сообщение для модели на повторной попытке."""
    return (
        "Your previous answer was REJECTED by the validator.\n"
        f"Error: {error}\n"
        f"Previous JSON:\n{prev_json}\n"
        "Fix ONLY the listed problem. Use exclusively valid Minecraft 1.21 block "
        "names from the allowed list above. Do NOT invent block names "
        "(e.g. there is no minecraft:flowing_water — water is just minecraft:water)."
    )


async def run_generation(
    provider,
    prompt: str,
    dimension: str,
    relevant_blocks: Optional[list[str]] = None,
    attempts: int = 1,
    validator: Optional[CommandValidator] = None,
) -> tuple[bool, str, str, int, int]:
    """
    Сгенерировать команду и крутить до тех пор, пока она не пройдёт ПОЛНУЮ
    валидацию (схема + лимиты + имена блоков против базы знаний), либо пока
    не исчерпаются попытки.

    На каждой неудачной попытке модели передаётся обратная связь (текст ошибки +
    предыдущий ответ), иначе при низкой temperature петля повторяла бы один и тот
    же неверный ответ.

    Args:
        provider: LLM-провайдер с async-методом generate_command(...)
        prompt: запрос пользователя
        dimension: измерение, подставляется в world.dimension
        relevant_blocks: блоки из RAG (для системного промпта)
        attempts: максимум попыток (>=1)
        validator: валидатор; если None — создаётся CommandValidator() (база 1060)

    Returns:
        (ok, detail, json_str, attempts_used, total_tokens)
        ok          — пройдена ли валидация
        detail      — для ok=True «попытка i/N», для ok=False текст последней ошибки
        json_str    — отформатированный JSON последней попытки (или "{}")
        attempts_used — сколько попыток фактически сделано
        total_tokens  — суммарно токенов по всем попыткам
    """
    if validator is None:
        validator = CommandValidator()

    attempts = max(1, int(attempts))
    last_content = "{}"
    last_error = "нет ответа"
    total_tokens = 0
    feedback: Optional[str] = None

    for i in range(attempts):
        try:
            response = await provider.generate_command(
                prompt,
                relevant_blocks=relevant_blocks,
                feedback=feedback,
            )
        except Exception as e:
            last_error = f"ошибка запроса: {e}"
            continue

        total_tokens += getattr(response, "tokens_used", 0)
        data = response.extract_json()

        if not data:
            last_error = "JSON не извлечён из ответа"
            last_content = getattr(response, "content", None) or "{}"
            feedback = _format_feedback(last_error, last_content)
            continue

        if not isinstance(data.get("world"), dict):
            data["world"] = {}
        data["world"]["dimension"] = dimension

        last_content = json.dumps(data, indent=2, ensure_ascii=False)

        try:
            validator.validate(data)
        except ValidationError as e:
            last_error = e.message
            feedback = _format_feedback(last_error, last_content)
            continue
        except Exception as e:
            last_error = f"валидация: {e}"
            feedback = _format_feedback(last_error, last_content)
            continue

        return True, f"попытка {i + 1}/{attempts}", last_content, i + 1, total_tokens

    return False, last_error, last_content, attempts, total_tokens
