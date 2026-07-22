"""
LLM Provider - интеграция с Ollama.

Изменения от исходной версии:
  - generate_command не принимает world_name (подставляется в UI)
  - SYSTEM_PROMPT не содержит save_name
  - COMMAND_JSON_SCHEMA не требует save_name
  - RAG: перед генерацией делаем семантический поиск блоков через BlockDatabase
  - temperature настраивается (дефолт низкий, 0.1, для детерминированности);
    значение приходит из UI-слайдера через get_provider
  - fix_invalid_escapes для надёжного парсинга JSON
"""

import json
import re
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Optional

import httpx

from config import config


@dataclass
class LLMResponse:
    content: str
    model: str
    tokens_used: int = 0

    def extract_json(self) -> Optional[dict]:
        """Извлечь JSON из ответа с исправлением невалидных escape-последовательностей."""
        content = re.sub(r'<think>[\s\S]*?</think>', '', self.content).strip()

        # Markdown блок
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
        if json_match:
            raw = json_match.group(1).strip()
            result = self._try_parse(raw)
            if result is not None:
                return result

        # Весь ответ как JSON
        result = self._try_parse(content)
        if result is not None:
            return result

        # JSON объект в тексте
        json_match = re.search(r"\{[\s\S]*\}", content)
        if json_match:
            result = self._try_parse(json_match.group(0))
            if result is not None:
                return result

        return None

    @staticmethod
    def _fix_invalid_escapes(s: str) -> str:
        """Удалить невалидные backslash-escape которые ломают json.loads."""
        return re.sub(r'\\([^"\\/bfnrtu])', r'\1', s)

    def _try_parse(self, s: str) -> Optional[dict]:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(self._fix_invalid_escapes(s))
        except json.JSONDecodeError:
            return None


# ---------------------------------------------------------------------------
# JSON Schema для Ollama Structured Outputs
# Не включает save_name — экономим токены, значение подставляется из UI
# ---------------------------------------------------------------------------
COMMAND_JSON_SCHEMA = {
    "type": "object",
    "required": ["world", "operations"],
    "properties": {
        "world": {
            "type": "object",
            "required": ["dimension"],
            "properties": {
                "dimension": {
                    "type": "string",
                    "enum": ["overworld", "the_nether", "the_end"]
                }
            },
            "additionalProperties": False
        },
        "operations": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["op"],
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["replace_blocks", "fill", "place_structure", "place_dataset"]
                    },
                    "from": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                    "to": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "properties": {"type": "object"}
                        }
                    },
                    "y_min": {"type": "integer"},
                    "y_max": {"type": "integer"},
                    "skip_containers": {"type": "boolean"},
                    "structure_type": {
                        "type": "string",
                        "enum": ["house", "tower", "wall", "pyramid", "dome"]
                    },
                    "origin": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 3,
                        "maxItems": 3
                    },
                    "size": {"type": "integer"},
                    "height": {"type": "integer"},
                    "wall_block": {"type": "string"},
                    "roof_block": {"type": "string"},
                    "floor_block": {"type": "string"},
                    "accent_block": {"type": "string"},
                    "query": {"type": "string"},
                    "block": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}}
                    },
                    "area": {"type": "object"}
                }
            }
        }
    },
    "additionalProperties": False
}

# ---------------------------------------------------------------------------
# Системный промпт
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a Minecraft world modification assistant.
Convert user requests into JSON commands.

Output ONLY valid JSON. No explanations, no markdown.

Schema:
{
  "world": {"dimension": "overworld"},
  "operations": [...]
}

There are exactly 4 operations: replace_blocks, fill, place_structure, place_dataset.

=== OPERATION SELECTION (read first) ===
- A meaningful building or structure described in words (castle, cathedral, ship,
  house, tower, village, statue, pixel art, etc.) -> use "place_dataset" with a SHORT
  descriptive "query" (prefer English, the corpus is English) and "origin" from the
  user's request. This searches ~16,500 real player-built structures and places the
  best match. This is the preferred way to build anything non-trivial.
- A plain parametric geometric shape explicitly requested with size/material
  (house/tower/wall/pyramid/dome) -> use "place_structure".
- Block edits (swap one block type for another, or fill a region) -> "replace_blocks"
  or "fill".

=== OPERATION: place_dataset ===
Find a real player-built structure by description (semantic search) and place it.
{
  "op": "place_dataset",
  "query": "medieval castle",
  "origin": [100, 64, 200]
}
The query may be Russian or English; keep it short and descriptive. If the user gave
coordinates use them in origin, otherwise use [0, 64, 0].

=== OPERATION: replace_blocks ===
Replace blocks across the entire world or a Y-range.
{
  "op": "replace_blocks",
  "from": ["minecraft:stone"],
  "to": {"name": "minecraft:gold_block", "properties": {}},
  "y_min": -64,
  "y_max": 320,
  "skip_containers": false
}

=== OPERATION: fill ===
Fill a region (box/sphere/cylinder) with a single block.
{
  "op": "fill",
  "block": {"name": "minecraft:glass"},
  "area": {"type": "box", "min": [0, 64, 0], "max": [10, 70, 10]}
}

=== OPERATION: place_structure ===
Build a simple parametric geometric structure at specific coordinates.
{
  "op": "place_structure",
  "structure_type": "house",
  "origin": [100, 64, -200],
  "size": 9,
  "height": 4,
  "wall_block": "minecraft:oak_planks",
  "roof_block": "minecraft:oak_log",
  "floor_block": "minecraft:oak_planks",
  "accent_block": "minecraft:glass"
}
Structure types: house, tower, wall, pyramid, dome

=== DIMENSIONS ===
overworld (Y: -64 to 320), the_nether (Y: 0 to 256), the_end (Y: 0 to 256)

=== Y-COORDINATE GUIDE ===
Underground caves/ores: y_min=-64, y_max=0
Surface/buildings: y_min=60, y_max=80
Full world: y_min=-64, y_max=320

=== BLOCK NAME FORMAT ===
Always use SPECIFIC block names. Minecraft 1.21 has no generic blocks.
WRONG: minecraft:leaves, minecraft:log, minecraft:wood
RIGHT: minecraft:oak_leaves, minecraft:oak_log

Rule: if a block has variants (wood type, color, stone type),
list ALL relevant variants in the "from" array.
{RELEVANT_BLOCKS_PLACEHOLDER}

=== EXAMPLES ===
User: "Replace all stone with gold underground"
JSON: {"world": {"dimension": "overworld"}, "operations": [{"op": "replace_blocks", "from": ["minecraft:stone", "minecraft:deepslate"], "to": {"name": "minecraft:gold_block", "properties": {}}, "y_min": -64, "y_max": 0, "skip_containers": false}]}

User: "Build a medieval castle at 100 64 200"
JSON: {"world": {"dimension": "overworld"}, "operations": [{"op": "place_dataset", "query": "medieval castle", "origin": [100, 64, 200]}]}

User: "Build a plain stone tower at 0 64 0"
JSON: {"world": {"dimension": "overworld"}, "operations": [{"op": "place_structure", "structure_type": "tower", "origin": [0, 64, 0], "size": 7, "height": 20, "wall_block": "minecraft:stone", "roof_block": "minecraft:stone", "floor_block": "minecraft:stone", "accent_block": "minecraft:glass"}]}"""



def _build_system_prompt(
    relevant_blocks: Optional[list[str]] = None,
) -> str:
    """Сборка системного промпта с RAG-контекстом по блокам (для выбора корректных имён)."""
    parts = []
    if relevant_blocks:
        parts.append(
            "\nHere are Minecraft 1.21 block names retrieved by similarity to the "
            "request — use them as HINTS. Prefer one when it matches the user's intent, "
            "but you are NOT limited to this list: if the user clearly asks for a block "
            "that is not here (for example water -> minecraft:water, gold -> "
            "minecraft:gold_block, leaves -> minecraft:oak_leaves, pink glass -> "
            "minecraft:pink_stained_glass), use the correct canonical minecraft: name "
            "from your own knowledge. Never invent names that do not exist:\n"
            + "\n".join(f"  - {b}" for b in relevant_blocks)
        )

    block_hint = "\n".join(parts)
    return SYSTEM_PROMPT.replace("{RELEVANT_BLOCKS_PLACEHOLDER}", block_hint)


def _build_user_message(user_prompt: str, feedback: Optional[str] = None) -> str:
    """
    Сообщение пользователя для генерации команды.

    При ретрае передаётся feedback (текст ошибки + предыдущий ответ), чтобы
    модель видела, что именно было не так, и не повторяла ту же ошибку.
    Без этого петля при низкой temperature крутит один и тот же неверный ответ.
    """
    base = f"User request: {user_prompt}"
    if feedback:
        return f"{base}\n\n{feedback}\n\nGenerate corrected JSON command:"
    return f"{base}\n\nGenerate JSON command:"


# ---------------------------------------------------------------------------
# Провайдер
# ---------------------------------------------------------------------------
class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        pass

    @abstractmethod
    async def generate_stream(self, prompt: str, system: Optional[str] = None) -> AsyncIterator[str]:
        pass

    @abstractmethod
    def is_available(self) -> bool:
        pass


class OllamaProvider(LLMProvider):

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        temperature: Optional[float] = None,
    ):
        self.base_url = base_url or config.ollama.base_url
        self.model = model or config.ollama.default_model
        self.timeout = timeout or config.ollama.timeout
        # temperature=0 — валидное значение, поэтому проверяем на None, а не truthiness
        self.temperature = (
            temperature if temperature is not None else config.ollama.temperature
        )
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    def is_available(self) -> bool:
        try:
            with httpx.Client(base_url=self.base_url, timeout=5.0) as c:
                return c.get("/api/tags").status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            with httpx.Client(base_url=self.base_url, timeout=5.0) as c:
                resp = c.get("/api/tags")
                if resp.status_code == 200:
                    return [m["name"] for m in resp.json().get("models", [])]
        except Exception:
            pass
        return []

    async def generate(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        client = await self._get_client()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if system:
            payload["system"] = system

        resp = await client.post("/api/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return LLMResponse(
            content=data.get("response", ""),
            model=self.model,
            tokens_used=data.get("eval_count", 0),
        )

    async def generate_stream(self, prompt: str, system: Optional[str] = None) -> AsyncIterator[str]:
        client = await self._get_client()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": self.temperature},
        }
        if system:
            payload["system"] = system

        async with client.stream("POST", "/api/generate", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        if "response" in data:
                            yield data["response"]
                    except json.JSONDecodeError:
                        continue

    async def generate_command(
        self,
        user_prompt: str,
        relevant_blocks: Optional[list[str]] = None,
        feedback: Optional[str] = None,
    ) -> LLMResponse:
        """
        Генерация команды Minecraft из описания на естественном языке.

        Args:
            user_prompt: Запрос пользователя
            relevant_blocks: Список релевантных блоков из RAG (опционально)
            feedback: Текст коррекции для повторной попытки (опционально)
        """
        client = await self._get_client()

        system = _build_system_prompt(relevant_blocks)

        payload = {
            "model": self.model,
            "prompt": _build_user_message(user_prompt, feedback),
            "stream": False,
            "format": COMMAND_JSON_SCHEMA,
            "system": system,
            "think": False,  # отключаем thinking mode для Qwen3
            "options": {"temperature": self.temperature},
        }

        resp = await client.post("/api/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()

        return LLMResponse(
            content=data.get("response", ""),
            model=self.model,
            tokens_used=data.get("eval_count", 0),
        )


# ---------------------------------------------------------------------------
# DeepSeek (облачный, OpenAI-совместимый API)
# ---------------------------------------------------------------------------
class DeepSeekProvider(LLMProvider):
    """
    Облачный бэкенд DeepSeek через OpenAI-совместимый эндпоинт.

    ВАЖНО: DeepSeek НЕ поддерживает строгую JSON Schema как Ollama —
    только JSON-режим response_format={"type": "json_object"}. Поэтому
    гарантия валидного JSON слабее: опираемся на системный промпт (он
    содержит слово "json" и пример — это требование DeepSeek), Pydantic-
    валидацию и ретрай-петлю в UI. API изредка возвращает пустой content —
    это тоже обрабатывает петля.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = None,
        temperature: Optional[float] = None,
    ):
        self.api_key = api_key if api_key is not None else config.deepseek.api_key
        self.base_url = (base_url or config.deepseek.base_url).rstrip("/")
        self.model = model or config.deepseek.default_model
        self.timeout = timeout or config.deepseek.timeout
        # temperature=0 — валидное значение, поэтому проверяем на None, а не truthiness
        self.temperature = (
            temperature if temperature is not None else config.deepseek.temperature
        )
        self._client: Optional[httpx.AsyncClient] = None

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=self.timeout,
                headers=self._headers(),
            )
        return self._client

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    def is_available(self) -> bool:
        if not self.api_key:
            return False
        try:
            with httpx.Client(base_url=self.base_url, timeout=10.0, headers=self._headers()) as c:
                return c.get("/models").status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        if not self.api_key:
            return []
        try:
            with httpx.Client(base_url=self.base_url, timeout=10.0, headers=self._headers()) as c:
                resp = c.get("/models")
                if resp.status_code == 200:
                    return [m["id"] for m in resp.json().get("data", [])]
        except Exception:
            pass
        return []

    def _messages(self, prompt: str, system: Optional[str]) -> list[dict]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def generate(self, prompt: str, system: Optional[str] = None) -> LLMResponse:
        client = await self._get_client()
        payload = {
            "model": self.model,
            "messages": self._messages(prompt, system),
            "temperature": self.temperature,
            "stream": False,
        }
        resp = await client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return LLMResponse(
            content=data["choices"][0]["message"].get("content") or "",
            model=self.model,
            tokens_used=data.get("usage", {}).get("total_tokens", 0),
        )

    async def generate_stream(self, prompt: str, system: Optional[str] = None) -> AsyncIterator[str]:
        client = await self._get_client()
        payload = {
            "model": self.model,
            "messages": self._messages(prompt, system),
            "temperature": self.temperature,
            "stream": True,
        }
        async with client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[len("data:"):].strip()
                if chunk == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                    delta = data["choices"][0].get("delta", {})
                    piece = delta.get("content")
                    if piece:
                        yield piece
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

    async def generate_command(
        self,
        user_prompt: str,
        relevant_blocks: Optional[list[str]] = None,
        feedback: Optional[str] = None,
    ) -> LLMResponse:
        client = await self._get_client()
        system = _build_system_prompt(relevant_blocks)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": _build_user_message(user_prompt, feedback)},
            ],
            "response_format": {"type": "json_object"},
            "temperature": self.temperature,
            "max_tokens": config.deepseek.max_tokens,
            "stream": False,
        }
        resp = await client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return LLMResponse(
            content=data["choices"][0]["message"].get("content") or "",
            model=self.model,
            tokens_used=data.get("usage", {}).get("total_tokens", 0),
        )


def get_provider(
    provider_name: str = "ollama",
    *,
    ollama_model: Optional[str] = None,
    deepseek_model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
) -> LLMProvider:
    """Фабрика провайдеров. provider_name: 'ollama' | 'deepseek'.

    temperature: если None — используется дефолт из config (низкий, для
    детерминированного JSON); UI передаёт значение слайдера.
    """
    name = (provider_name or "ollama").strip().lower()
    if name == "deepseek":
        return DeepSeekProvider(api_key=api_key, model=deepseek_model, temperature=temperature)
    return OllamaProvider(model=ollama_model, temperature=temperature)
