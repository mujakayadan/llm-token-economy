"""Discrete-epoch multi-agent economy simulator for the unified TOKU protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
import random

from llm_token_economy.compute_oracle import (
    GPU_CATALOG,
    ComputeNode,
    verify_inference_batch,
)
from llm_token_economy.ledger import AccountRole, UnifiedLedger
from llm_token_economy.monetary import MonetaryPolicy
from llm_token_economy.robotics import PhysicalRobot, RobotKind, VirtualAgent


@dataclass(frozen=True)
class SimulationConfig:
    scenario: str = "baseline"
    epochs: int = 800
    seed: int = 42
    num_gpu_nodes: int = 20
    num_virtual_agents: int = 15
    num_physical_robots: int = 12
    num_users: int = 10
    spot_check_prob: float = 0.10
    dishonest_fraction: float = 0.0
    use_payment_channels: bool = True


@dataclass
class EpochMetrics:
    epoch: int
    price_multiplier: float
    utilization: float
    total_supply: float
    minted: float
    burned: float
    slashed: float
    l1_txs: int
    channel_txs: int
    robot_net_profit_tau: float
    agent_net_profit_tau: float
    fraud_detected_count: int


@dataclass
class SimulationResult:
    config: SimulationConfig
    epochs: list[EpochMetrics] = field(default_factory=list)
    final_supply: float = 0.0
    total_l1_txs: int = 0
    total_channel_txs: int = 0
    total_slashed: float = 0.0
    total_fraud_detected: int = 0
    invariant_preserved: bool = True


def _build_population(
    cfg: SimulationConfig,
    ledger: UnifiedLedger,
    rng: random.Random,
) -> tuple[list[ComputeNode], list[VirtualAgent], list[PhysicalRobot], list[str]]:
    ledger.create_account("treasury", AccountRole.TREASURY, initial_balance=5000.0)
    tiers = list(GPU_CATALOG.values())

    nodes: list[ComputeNode] = []
    dishonest_count = int(round(cfg.num_gpu_nodes * cfg.dishonest_fraction))
    for i in range(cfg.num_gpu_nodes):
        tier = tiers[i % len(tiers)]
        gpu_count = 4 if tier.name == "RTX_4090" else 2
        honest = i >= dishonest_count
        nid = f"gpu_{i}"
        ledger.create_account(
            nid,
            AccountRole.GPU_PROVIDER,
            initial_balance=200.0,
            initial_stake=500.0,
        )
        nodes.append(ComputeNode(node_id=nid, tier=tier, gpu_count=gpu_count, honest=honest))

    users: list[str] = []
    for i in range(cfg.num_users):
        uid = f"user_{i}"
        ledger.create_account(uid, AccountRole.USER, initial_balance=2000.0)
        users.append(uid)

    agents: list[VirtualAgent] = []
    for i in range(cfg.num_virtual_agents):
        aid = f"agent_{i}"
        ledger.create_account(aid, AccountRole.VIRTUAL_AGENT, initial_balance=1200.0)
        ch_id = None
        if cfg.use_payment_channels:
            ch_id = f"ch_{aid}"
            ledger.open_channel(ch_id, aid, nodes[i % len(nodes)].node_id, deposit=600.0)
        agents.append(
            VirtualAgent(
                agent_id=aid,
                tasks_per_epoch=rng.randint(6, 12),
                tokens_per_task=rng.uniform(220.0, 380.0),
                revenue_per_task_tau=0.65,
                channel_id=ch_id,
            )
        )

    robot_kinds = [RobotKind.AMR, RobotKind.DRONE, RobotKind.MANIPULATOR]
    robots: list[PhysicalRobot] = []
    for i in range(cfg.num_physical_robots):
        rid = f"robot_{i}"
        kind = robot_kinds[i % len(robot_kinds)]
        ledger.create_account(rid, AccountRole.PHYSICAL_ROBOT, initial_balance=1500.0)
        ch_id = None
        if cfg.use_payment_channels:
            ch_id = f"ch_{rid}"
            ledger.open_channel(ch_id, rid, nodes[i % len(nodes)].node_id, deposit=750.0)
        robots.append(
            PhysicalRobot(
                robot_id=rid,
                kind=kind,
                steps_per_epoch=rng.randint(12, 24),
                vla_tokens_per_step=90.0 if kind == RobotKind.MANIPULATOR else 65.0,
                wh_per_step=14.0 if kind == RobotKind.DRONE else 8.0,
                energy_tau_per_kwh=0.14,
                revenue_per_step_tau=0.18,
                channel_id=ch_id,
            )
        )

    return nodes, agents, robots, users


def run_simulation(cfg: SimulationConfig) -> SimulationResult:
    rng = random.Random(cfg.seed)
    ledger = UnifiedLedger()
    policy = MonetaryPolicy()
    nodes, agents, robots, users = _build_population(cfg, ledger, rng)

    result = SimulationResult(config=cfg)
    epoch_seconds = 60.0

    for t in range(cfg.epochs):
        # Scenario perturbations
        if cfg.scenario == "gpu_supply_shock":
            shock_active = 250 <= t < 550
            for idx, node in enumerate(nodes):
                node.active = not (shock_active and idx < int(len(nodes) * 0.45))

        demand_scale = 1.0
        if cfg.scenario == "robot_fleet_surge" and t >= 250:
            demand_scale = 2.6

        # 1. Compute capacity & PoUI verification
        active_nodes = [n for n in nodes if n.active]
        total_capacity_tokens = sum(n.epoch_token_capacity(epoch_seconds) for n in active_nodes)

        # 2. Aggregate token demand from users, virtual agents, and physical robots
        user_tokens = len(users) * 2000.0 * demand_scale
        agent_tokens = sum(a.epoch_token_demand() for a in agents) * demand_scale
        robot_tokens = sum(r.epoch_token_demand() for r in robots) * demand_scale
        total_demand_tokens = user_tokens + agent_tokens + robot_tokens

        utilization = policy.update_price(total_demand_tokens, total_capacity_tokens)

        prev_minted = ledger.total_minted
        prev_burned = ledger.total_burned
        prev_slashed = ledger.total_slashed
        prev_l1 = ledger.l1_tx_count
        prev_ch = ledger.channel_tx_count

        # 3. PoUI verification, compute-backed minting, and slashing
        fraud_this_epoch = 0
        for node in active_nodes:
            ver = verify_inference_batch(node, cfg.spot_check_prob, rng)
            if ver.fraud_detected:
                fraud_this_epoch += 1
                ledger.slash(node.node_id, 75.0)
                if ledger.accounts[node.node_id].staked <= 0:
                    node.active = False
            else:
                cap = node.epoch_token_capacity(epoch_seconds)
                mint_amt = policy.mint_for_verified_capacity(cap, utilization)
                ledger.mint(node.node_id, mint_amt)

        # 4. User payments for goods & inference
        for uid in users:
            cost = policy.tau_cost_for_tokens(2000.0 * demand_scale)
            burn_amt = cost * policy.burn_fraction
            pay_amt = cost - burn_amt
            if ledger.accounts[uid].balance >= cost:
                ledger.burn(uid, burn_amt)
                if active_nodes:
                    target = active_nodes[rng.randrange(len(active_nodes))].node_id
                    ledger.transfer(uid, target, pay_amt)
            # Replenish user income from external economy
            ledger.transfer("treasury", uid, min(cost * 0.95, ledger.accounts["treasury"].balance * 0.01))

        # 5. Virtual agent operations (reason per task -> pay GPU -> earn service revenue)
        agent_profit = 0.0
        for idx, agent in enumerate(agents):
            tasks = max(1, int(round(agent.tasks_per_epoch * demand_scale)))
            per_task_cost = policy.tau_cost_for_tokens(agent.tokens_per_task)
            total_cost = per_task_cost * tasks
            rev = agent.revenue_per_task_tau * tasks
            paid_tasks = 0
            if cfg.use_payment_channels and agent.channel_id:
                for _ in range(tasks):
                    ok = ledger.stream_channel(agent.channel_id, per_task_cost)
                    if not ok:
                        ch = ledger.channels[agent.channel_id]
                        if ch.is_open:
                            ledger.close_channel(agent.channel_id, burn_fraction=policy.burn_fraction)
                        if ledger.accounts[agent.agent_id].balance >= 600.0 and active_nodes:
                            new_ch = f"ch_{agent.agent_id}_{t}_{paid_tasks}"
                            ledger.open_channel(
                                new_ch,
                                agent.agent_id,
                                active_nodes[idx % len(active_nodes)].node_id,
                                deposit=600.0,
                            )
                            agent.channel_id = new_ch
                            ok = ledger.stream_channel(new_ch, per_task_cost)
                    if ok:
                        paid_tasks += 1
            else:
                for _ in range(tasks):
                    burn_amt = per_task_cost * policy.burn_fraction
                    if ledger.accounts[agent.agent_id].balance >= per_task_cost and active_nodes:
                        ledger.burn(agent.agent_id, burn_amt)
                        ledger.transfer(
                            agent.agent_id,
                            active_nodes[idx % len(active_nodes)].node_id,
                            per_task_cost - burn_amt,
                        )
                        paid_tasks += 1

            if paid_tasks > 0:
                payer_user = users[idx % len(users)]
                earned = min(rev * (paid_tasks / tasks), ledger.accounts[payer_user].balance * 0.05)
                ledger.transfer(payer_user, agent.agent_id, earned)
                agent_profit += earned - (per_task_cost * paid_tasks)

        # 6. Physical robot operations (VLA inference + energy per step -> earn task revenue)
        robot_profit = 0.0
        for idx, robot in enumerate(robots):
            steps = max(1, int(round(robot.steps_per_epoch * demand_scale)))
            per_step_compute = policy.tau_cost_for_tokens(robot.vla_tokens_per_step)
            energy_cost = robot.epoch_energy_cost_tau() * demand_scale
            rev = robot.revenue_per_step_tau * steps

            paid_steps = 0
            if cfg.use_payment_channels and robot.channel_id:
                for _ in range(steps):
                    ok = ledger.stream_channel(robot.channel_id, per_step_compute)
                    if not ok:
                        ch = ledger.channels[robot.channel_id]
                        if ch.is_open:
                            ledger.close_channel(robot.channel_id, burn_fraction=policy.burn_fraction)
                        if ledger.accounts[robot.robot_id].balance >= 750.0 and active_nodes:
                            new_ch = f"ch_{robot.robot_id}_{t}_{paid_steps}"
                            ledger.open_channel(
                                new_ch,
                                robot.robot_id,
                                active_nodes[idx % len(active_nodes)].node_id,
                                deposit=750.0,
                            )
                            robot.channel_id = new_ch
                            ok = ledger.stream_channel(new_ch, per_step_compute)
                    if ok:
                        paid_steps += 1
                if paid_steps > 0:
                    ledger.burn(robot.robot_id, min(energy_cost, ledger.accounts[robot.robot_id].balance))
            else:
                for _ in range(steps):
                    if ledger.accounts[robot.robot_id].balance >= per_step_compute and active_nodes:
                        burn_amt = per_step_compute * policy.burn_fraction
                        ledger.burn(robot.robot_id, burn_amt)
                        ledger.transfer(
                            robot.robot_id,
                            active_nodes[idx % len(active_nodes)].node_id,
                            per_step_compute - burn_amt,
                        )
                        paid_steps += 1
                if paid_steps > 0:
                    ledger.burn(robot.robot_id, min(energy_cost, ledger.accounts[robot.robot_id].balance))

            if paid_steps > 0:
                payer_user = users[(idx + 3) % len(users)]
                earned = min(rev * (paid_steps / steps), ledger.accounts[payer_user].balance * 0.05)
                ledger.transfer(payer_user, robot.robot_id, earned)
                robot_profit += earned - (per_step_compute * paid_steps + energy_cost)

        # Recycle portion of provider balance to treasury to keep simulation steady
        if t % 20 == 0:
            for node in active_nodes:
                excess = max(0.0, ledger.accounts[node.node_id].balance - 1000.0)
                if excess > 0:
                    ledger.transfer(node.node_id, "treasury", excess * 0.25)

        result.epochs.append(
            EpochMetrics(
                epoch=t,
                price_multiplier=policy.price_multiplier,
                utilization=utilization,
                total_supply=ledger.total_supply,
                minted=ledger.total_minted - prev_minted,
                burned=ledger.total_burned - prev_burned,
                slashed=ledger.total_slashed - prev_slashed,
                l1_txs=ledger.l1_tx_count - prev_l1,
                channel_txs=ledger.channel_tx_count - prev_ch,
                robot_net_profit_tau=robot_profit,
                agent_net_profit_tau=agent_profit,
                fraud_detected_count=fraud_this_epoch,
            )
        )

    expected = ledger.total_supply
    actual = ledger.circulating_and_locked_supply()
    result.invariant_preserved = abs(expected - actual) < 1e-6
    result.final_supply = ledger.total_supply
    result.total_l1_txs = ledger.l1_tx_count
    result.total_channel_txs = ledger.channel_tx_count
    result.total_slashed = ledger.total_slashed
    result.total_fraud_detected = sum(e.fraud_detected_count for e in result.epochs)
    return result
