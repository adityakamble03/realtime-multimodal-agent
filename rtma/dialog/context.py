"""Conversation memory and prompt construction.

Design choices that matter for latency:

* Only the *current* turn carries images; earlier turns are text. This keeps
  the context small and, more importantly, keeps the prompt prefix
  ``[system][history...]`` byte-identical between the warm-up request (sent
  while the user is still talking) and the final request, so the KV cache
  for everything except the transcript is reused.
* When the user barges in, the assistant message is truncated to what was
  actually *played* to the user (reported by the client), and marked as
  interrupted, so the model does not assume the user heard the rest.
* History is trimmed oldest-first to a token budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import LlmCfg
from ..llm.base import PromptImage, PromptSpec


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4 + 1)


@dataclass
class Turn:
    id: int
    user: str
    assistant: str = ""
    heard: str | None = None  # set when interrupted: the part the user heard
    interrupted: bool = False
    image_keys: list[str] = field(default_factory=list)

    def assistant_for_history(self) -> str:
        if not self.interrupted:
            return self.assistant
        heard = (self.heard or "").strip()
        return f"{heard}... [interrupted by the user]" if heard else "[interrupted by the user before answering]"


class ConversationContext:
    def __init__(self, cfg: LlmCfg):
        self.cfg = cfg
        self.turns: list[Turn] = []

    def history(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        budget = self.cfg.history_token_budget
        for t in reversed(self.turns[-self.cfg.max_history_turns :]):
            pair = [("user", t.user), ("assistant", t.assistant_for_history())]
            cost = sum(est_tokens(x) for _, x in pair)
            if cost > budget:
                break
            budget -= cost
            out[:0] = pair
        return out

    def build(self, images: list[PromptImage], user_text: str | None) -> PromptSpec:
        return PromptSpec(self.cfg.system_prompt, self.history(), images, user_text)

    def add(self, turn: Turn) -> None:
        self.turns.append(turn)

    def get(self, turn_id: int) -> Turn | None:
        return next((t for t in reversed(self.turns) if t.id == turn_id), None)

    def as_list(self) -> list[dict]:
        return [t.__dict__ for t in self.turns]
