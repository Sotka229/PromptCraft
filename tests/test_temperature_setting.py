"""
Тесты проброса температуры генерации (UI-слайдер -> провайдер -> payload запроса).

Температура хранится на инстансе провайдера (а не передаётся в каждый вызов
generate_command), поэтому run_generation и моки в других тестах не меняются.
"""

import asyncio
import inspect

import pytest

from config import config
from llm.provider import OllamaProvider, DeepSeekProvider, get_provider


# --- хранение температуры на инстансе ---
def test_ollama_default_temperature_from_config():
    assert OllamaProvider().temperature == config.ollama.temperature


def test_ollama_explicit_temperature():
    assert OllamaProvider(temperature=0.85).temperature == 0.85


def test_deepseek_default_temperature_from_config():
    assert DeepSeekProvider(api_key="x").temperature == config.deepseek.temperature


def test_deepseek_explicit_temperature():
    assert DeepSeekProvider(api_key="x", temperature=0.3).temperature == 0.3


# --- фабрика провайдеров пробрасывает температуру ---
def test_get_provider_ollama_temperature():
    assert get_provider("ollama", temperature=0.42).temperature == 0.42


def test_get_provider_deepseek_temperature():
    assert get_provider("deepseek", temperature=0.42, api_key="x").temperature == 0.42


# --- температура реально попадает в payload запроса к Ollama ---
class _FakeResp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class _CaptureClient:
    def __init__(self):
        self.last_payload = None

    async def post(self, url, json=None):
        self.last_payload = json
        return _FakeResp({"response": "{}", "eval_count": 0})


def test_ollama_temperature_reaches_payload():
    prov = OllamaProvider(temperature=0.77)
    prov._client = _CaptureClient()  # обходим _get_client
    asyncio.run(prov.generate_command("построй дом"))
    assert prov._client.last_payload["options"]["temperature"] == 0.77


# --- UI-функция генерации принимает температуру ---
def test_ui_generate_command_has_temperature_param():
    from ui.gradio_app import generate_command
    assert "temperature" in inspect.signature(generate_command).parameters
