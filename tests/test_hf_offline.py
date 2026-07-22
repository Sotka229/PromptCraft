"""
enable_hf_offline_if_cached: если модель уже в кэше HF — выставить офлайн-режим,
чтобы sentence-transformers не висел на онлайн-проверке обновлений при плохой сети
(ReadTimeoutError ... Retrying [Retry 1/5]). Если модели нет — не трогать (нужна
сеть для первой загрузки). Уважать уже заданный пользователем HF_HUB_OFFLINE.
"""

from config import enable_hf_offline_if_cached


def test_enables_offline_when_cached(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    changed = enable_hf_offline_if_cached("some-model", is_cached=lambda m: True)
    assert changed is True
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


def test_no_change_when_not_cached(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    changed = enable_hf_offline_if_cached("some-model", is_cached=lambda m: False)
    assert changed is False
    import os
    assert "HF_HUB_OFFLINE" not in os.environ


def test_respects_user_explicit_offline_setting(monkeypatch):
    # пользователь явно выставил HF_HUB_OFFLINE=0 — не перетираем
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    changed = enable_hf_offline_if_cached("some-model", is_cached=lambda m: True)
    assert changed is False
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "0"


def test_cache_check_error_is_safe(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def boom(_):
        raise OSError("disk gone")

    assert enable_hf_offline_if_cached("some-model", is_cached=boom) is False
