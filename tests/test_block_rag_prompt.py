"""
RAG-блоки в системном промпте должны быть ПОДСКАЗКОЙ, а не жёстким запретом.

Раньше формулировка «You MUST only use block names from this list» запирала
модель в 20 кандидатах. Для русских запросов эмбеддер базы блоков выдаёт
семантически кривых соседей (вода→terracotta, золото→concrete), и жёсткий запрет
заставлял модель подставлять неверные блоки. Теперь список — рекомендация, а
модель вправе взять правильное каноническое имя из своих знаний.
"""

from llm.provider import _build_system_prompt


def test_relevant_blocks_are_listed():
    prompt = _build_system_prompt(["minecraft:stone", "minecraft:gold_block"])
    assert "minecraft:stone" in prompt
    assert "minecraft:gold_block" in prompt


def test_no_hard_lock_to_rag_list():
    prompt = _build_system_prompt(["minecraft:stone"]).lower()
    # старая жёсткая формулировка не должна возвращаться
    assert "must only use block names from this list" not in prompt


def test_model_allowed_to_use_blocks_outside_list():
    prompt = _build_system_prompt(["minecraft:stone"]).lower()
    # список объявлен неисчерпывающим
    assert "not limited to this list" in prompt


def test_no_blocks_no_hint_section():
    # без RAG-блоков секция-подсказка не добавляется
    assert "not limited to this list" not in _build_system_prompt().lower()
