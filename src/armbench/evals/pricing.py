"""List prices in USD per million tokens, used to report cost per run.

Prices change: check Anthropic's pricing page and update this table when they do.
Haiku 5.5 has a higher rate for prompts over 100K tokens; our prompts are far below
that, so only the standard rate is listed.
"""

from __future__ import annotations

# model id -> (input USD per 1M tokens, output USD per 1M tokens)
PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.00, 20.00),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost of one run, or None if we don't know the model's price."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
