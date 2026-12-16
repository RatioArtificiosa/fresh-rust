"""Pair types shared by the assembler and pair builders."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DirectPair:
    """A verified chat pair rendered from a seed without a compiler-error mutation."""

    id: str
    seed_id: str
    edition: str
    category: str
    source: str
    license: str
    kind: str
    user_message: str
    assistant_message: str
    mutated_code: str
    target_code: str

    @property
    def operator(self) -> str:
        return self.kind

    @property
    def target(self) -> str:
        return self.kind

    @property
    def primary_code(self) -> str:
        return "none"
