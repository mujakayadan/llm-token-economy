"""GPU compute tiers, Proof-of-Useful-Inference (PoUI) verification, and slashing."""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class GpuTier:
    name: str
    tflops_fp8: float
    tdp_watts: float
    tokens_per_sec_70b: float


GPU_CATALOG: dict[str, GpuTier] = {
    "H100_SXM": GpuTier("H100_SXM", tflops_fp8=1979.0, tdp_watts=700.0, tokens_per_sec_70b=95.0),
    "A100_80G": GpuTier("A100_80G", tflops_fp8=624.0, tdp_watts=400.0, tokens_per_sec_70b=38.0),
    "L40S": GpuTier("L40S", tflops_fp8=733.0, tdp_watts=350.0, tokens_per_sec_70b=44.0),
    "RTX_4090": GpuTier("RTX_4090", tflops_fp8=330.0, tdp_watts=450.0, tokens_per_sec_70b=19.0),
}


@dataclass
class ComputeNode:
    node_id: str
    tier: GpuTier
    gpu_count: int
    honest: bool = True
    active: bool = True
    slash_strikes: int = 0

    def epoch_token_capacity(self, epoch_seconds: float = 60.0) -> float:
        """Standardized LLM inference tokens deliverable in one epoch."""
        if not self.active:
            return 0.0
        return self.tier.tokens_per_sec_70b * self.gpu_count * epoch_seconds

    def epoch_energy_kwh(self, epoch_seconds: float = 60.0, pue: float = 1.15) -> float:
        """Energy draw in kWh for one epoch at full load."""
        if not self.active:
            return 0.0
        watts = self.tier.tdp_watts * self.gpu_count * pue
        return (watts * (epoch_seconds / 3600.0)) / 1000.0


@dataclass(frozen=True)
class BatchVerificationResult:
    verified: bool
    spot_checked: bool
    fraud_detected: bool


def verify_inference_batch(
    node: ComputeNode,
    spot_check_prob: float,
    rng: random.Random,
) -> BatchVerificationResult:
    """Probabilistic Proof-of-Useful-Inference (PoUI) spot-check.

    Honest nodes always pass verification. Dishonest nodes (returning truncated,
    stale, or quantized-down outputs) fail whenever selected for spot-checking.
    """
    checked = rng.random() < spot_check_prob
    if node.honest:
        return BatchVerificationResult(verified=True, spot_checked=checked, fraud_detected=False)
    if checked:
        node.slash_strikes += 1
        return BatchVerificationResult(verified=False, spot_checked=True, fraud_detected=True)
    return BatchVerificationResult(verified=True, spot_checked=False, fraud_detected=False)
