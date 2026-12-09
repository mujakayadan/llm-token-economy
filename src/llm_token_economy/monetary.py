"""Compute-backed monetary policy linking LLM inference tokens to currency supply."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MonetaryPolicy:
    """EIP-1559-inspired compute-pegged fee and mint/burn controller.

    1.0 currency unit (TOKU, tau) is anchored to 1,000 standardized 70B-class
    LLM inference tokens at target GPU utilization u_target.
    """

    tokens_per_tau_base: float = 1000.0
    target_utilization: float = 0.75
    elasticity: float = 0.25
    burn_fraction: float = 0.35
    min_price_multiplier: float = 0.4
    max_price_multiplier: float = 4.0
    price_multiplier: float = 1.0

    def update_price(self, demand_tokens: float, capacity_tokens: float) -> float:
        """Update dynamic compute price multiplier from utilization ratio."""
        if capacity_tokens <= 0:
            utilization = 1.5
        else:
            utilization = min(2.0, demand_tokens / capacity_tokens)
        delta = utilization - self.target_utilization
        # Smooth exponential adjustment clamped within protocol bounds
        import math

        raw = self.price_multiplier * math.exp(self.elasticity * delta)
        self.price_multiplier = max(self.min_price_multiplier, min(self.max_price_multiplier, raw))
        return utilization

    def tau_cost_for_tokens(self, llm_tokens: float) -> float:
        """Convert LLM inference tokens to TOKU (tau) at current compute price."""
        return (llm_tokens / self.tokens_per_tau_base) * self.price_multiplier

    def mint_for_verified_capacity(self, verified_tokens: float, utilization: float) -> float:
        """Compute new TOKU issuance backed by verified GPU capacity."""
        # Issuance scales sub-linearly when utilization is low to prevent oversupply
        backing_factor = min(1.0, max(0.25, utilization / self.target_utilization))
        return (verified_tokens / self.tokens_per_tau_base) * backing_factor * 0.30
