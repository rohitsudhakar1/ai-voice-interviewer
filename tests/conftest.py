"""Shared test helpers: offline HTML fixtures and a fake LLM."""

from __future__ import annotations

from pathlib import Path

from common.config import Settings
from common.llm import LLM, LLMClient

FIXTURES = Path(__file__).parent / "fixtures"


def load_html(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class FakeLLMClient:
    """Records prompts and returns a scripted answer — no network, no key."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def chat(self, prompt: str, *, model: str, temperature: float = 0.0) -> str:
        self.prompts.append(prompt)
        return self.answer


def make_llm(answer: str) -> tuple[LLM, FakeLLMClient]:
    client = FakeLLMClient(answer)
    llm = LLM(client, Settings(llm_classify_model="m", llm_reason_model="m"))
    return llm, client


# Belt-and-suspenders: ensure LLMClient protocol is satisfied by the fake.
assert isinstance(FakeLLMClient("x"), LLMClient)
