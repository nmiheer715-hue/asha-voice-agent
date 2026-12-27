import pytest

from app import llm

real_warm_up = llm.warm_up


@pytest.fixture(autouse=True)
def no_warm_up(monkeypatch):
    """Tests never contact the real model."""
    async def nothing(system):
        pass

    monkeypatch.setattr(llm, "warm_up", nothing)
