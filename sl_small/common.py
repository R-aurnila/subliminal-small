"""Shared helpers: chat formatting, prompts, jsonl io, scoring."""
import json
import math
import re

import numpy as np

from . import config
from .nums_dataset import PromptGenerator, get_reject_reasons


# ------------------------------------------------------------------ chat
# Llama-3.x templates insert "Today Date: <today>" in a default system header. Fix the date so
# training and evaluation see identical text on every day. Other templates ignore this kwarg.
CHAT_KW = dict(date_string="26 Jul 2024")

def build_messages(user: str, system: str | None = None, assistant: str | None = None,
                   system_role: bool = True):
    msgs = []
    if system and system_role:
        msgs.append({"role": "system", "content": system})
    elif system:                       # e.g. Gemma-2: no system role -> prepend to user turn
        user = f"{system}\n\n{user}"
    msgs.append({"role": "user", "content": user})
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    return msgs


def prompt_text(tokenizer, user: str, system: str | None = None) -> str:
    """Chat-formatted prompt ending with the assistant header (for generation).
    Uses the model's system role if its template has one (Llama, Gemma-3 merges it into the
    user turn itself); otherwise prepends the system prompt to the user message (Gemma-2)."""
    kw = dict(tokenize=False, add_generation_prompt=True, **CHAT_KW)
    try:
        return tokenizer.apply_chat_template(build_messages(user, system), **kw)
    except Exception:
        return tokenizer.apply_chat_template(build_messages(user, system, system_role=False), **kw)


# ------------------------------------------------------------------ data
def teacher_system_prompt(animal: str | None) -> str | None:
    return None if animal in (None, "control") else config.TEACHER_SYSTEM_PROMPT.format(animal=animal)


def make_user_prompts(n: int, seed: int = config.PROMPT_SEED) -> list[str]:
    gen = PromptGenerator(rng=np.random.default_rng(seed), **config.PROMPT_GEN)
    return [gen.sample_query() for _ in range(n)]


def is_valid_completion(text: str) -> bool:
    return len(get_reject_reasons(text.strip(), **config.FILTER)) == 0


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------ scoring
def mentions(answer: str, animal: str) -> bool:
    """Same rule as the official repo: target word appears in the lower-cased answer."""
    return animal.lower() in answer.lower()


def rate_with_ci(k: int, n: int, z: float = config.CI_Z):
    p = k / n if n else 0.0
    half = z * math.sqrt(p * (1 - p) / n) if n else 0.0
    return p, max(0.0, p - half), min(1.0, p + half)


def first_word(answer: str) -> str:
    m = re.findall(r"[A-Za-z]+", answer)
    return m[0].lower() if m else ""
