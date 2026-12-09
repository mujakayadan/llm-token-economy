"""Unit and invariant tests for the unified LLM-token economy simulator."""

from llm_token_economy.compute_oracle import GPU_CATALOG, ComputeNode, verify_inference_batch
from llm_token_economy.ledger import AccountRole, UnifiedLedger
from llm_token_economy.simulator import SimulationConfig, run_simulation
import random


def test_ledger_conservation_invariant() -> None:
    ledger = UnifiedLedger()
    ledger.create_account("alice", AccountRole.USER, initial_balance=100.0)
    ledger.create_account("gpu_1", AccountRole.GPU_PROVIDER, initial_balance=10.0, initial_stake=50.0)

    assert ledger.transfer("alice", "gpu_1", 25.0)
    ledger.open_channel("ch_1", "alice", "gpu_1", deposit=40.0)
    assert ledger.stream_channel("ch_1", 15.0)
    payout, burned = ledger.close_channel("ch_1", burn_fraction=0.2)

    assert abs(payout - 12.0) < 1e-9
    assert abs(burned - 3.0) < 1e-9
    assert abs(ledger.total_supply - ledger.circulating_and_locked_supply()) < 1e-9


def test_poui_catches_and_slashes_dishonest_node() -> None:
    rng = random.Random(123)
    node = ComputeNode(node_id="bad_gpu", tier=GPU_CATALOG["H100_SXM"], gpu_count=2, honest=False)
    detections = sum(
        1 for _ in range(100) if verify_inference_batch(node, spot_check_prob=0.25, rng=rng).fraud_detected
    )
    assert detections > 10
    assert node.slash_strikes == detections


def test_baseline_simulation_preserves_supply_invariant() -> None:
    res = run_simulation(SimulationConfig(scenario="baseline", epochs=200, seed=7))
    assert res.invariant_preserved
    assert len(res.epochs) == 200
    assert res.total_channel_txs > res.total_l1_txs


def test_gpu_supply_shock_raises_price_multiplier() -> None:
    res = run_simulation(SimulationConfig(scenario="gpu_supply_shock", epochs=650, seed=11))
    assert res.invariant_preserved
    pre_shock_price = sum(e.price_multiplier for e in res.epochs[150:250]) / 100.0
    shock_price = sum(e.price_multiplier for e in res.epochs[400:500]) / 100.0
    assert shock_price > pre_shock_price


def test_adversarial_scenario_slashes_dishonest_providers() -> None:
    res = run_simulation(
        SimulationConfig(
            scenario="baseline",
            epochs=250,
            seed=99,
            dishonest_fraction=0.25,
            spot_check_prob=0.15,
        )
    )
    assert res.invariant_preserved
    assert res.total_fraud_detected > 0
    assert res.total_slashed > 0
