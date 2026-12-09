"""Virtual AI agents and physical robots operating on the unified currency."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RobotKind(str, Enum):
    AMR = "amr"
    DRONE = "drone"
    MANIPULATOR = "manipulator"


@dataclass
class VirtualAgent:
    """Autonomous software agent paying tau for LLM reasoning and cloud GPU bursts."""

    agent_id: str
    tasks_per_epoch: int
    tokens_per_task: float
    revenue_per_task_tau: float
    channel_id: str | None = None

    def epoch_token_demand(self) -> float:
        return float(self.tasks_per_epoch) * self.tokens_per_task

    def epoch_gross_revenue_tau(self) -> float:
        return float(self.tasks_per_epoch) * self.revenue_per_task_tau


@dataclass
class PhysicalRobot:
    """Embodied robot paying tau for edge/cloud VLA inference and physical energy."""

    robot_id: str
    kind: RobotKind
    steps_per_epoch: int
    vla_tokens_per_step: float
    wh_per_step: float
    energy_tau_per_kwh: float = 0.12
    revenue_per_step_tau: float = 0.08
    channel_id: str | None = None

    def epoch_token_demand(self) -> float:
        return float(self.steps_per_epoch) * self.vla_tokens_per_step

    def epoch_energy_cost_tau(self) -> float:
        kwh = (float(self.steps_per_epoch) * self.wh_per_step) / 1000.0
        return kwh * self.energy_tau_per_kwh

    def epoch_gross_revenue_tau(self) -> float:
        return float(self.steps_per_epoch) * self.revenue_per_step_tau
