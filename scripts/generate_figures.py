"""Run protocol simulations and generate publication-grade figures & metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm_token_economy.simulator import SimulationConfig, run_simulation

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
DATA_OUT = ROOT / "paper" / "simulation_summary.json"


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Baseline vs GPU Supply Shock
    base_res = run_simulation(SimulationConfig(scenario="baseline", epochs=800, seed=42))
    shock_res = run_simulation(SimulationConfig(scenario="gpu_supply_shock", epochs=800, seed=42))

    epochs = np.array([e.epoch for e in base_res.epochs])
    base_price = np.array([e.price_multiplier for e in base_res.epochs])
    shock_price = np.array([e.price_multiplier for e in shock_res.epochs])
    base_util = np.array([e.utilization for e in base_res.epochs])
    shock_util = np.array([e.utilization for e in shock_res.epochs])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    ax1.plot(epochs, base_price, label="Baseline", color="#1f77b4", linewidth=1.8)
    ax1.plot(epochs, shock_price, label="45% GPU Supply Shock (t=250..550)", color="#d62728", linewidth=1.8)
    ax1.axvspan(250, 550, color="#d62728", alpha=0.08)
    ax1.set_ylabel("Price Multiplier ($P_t$)")
    ax1.set_title("Dynamic Compute Price & Utilization Under GPU Supply Shock")
    ax1.legend(frameon=False, loc="upper right")
    _style_axes(ax1)

    ax2.plot(epochs, base_util, label="Baseline Utilization", color="#1f77b4", linewidth=1.6)
    ax2.plot(epochs, shock_util, label="Shock Utilization", color="#d62728", linewidth=1.6)
    ax2.axhline(0.75, color="#2ca02c", linestyle=":", linewidth=1.3, label="Target Utilization ($u^* = 0.75$)")
    ax2.axvspan(250, 550, color="#d62728", alpha=0.08)
    ax2.set_xlabel("Epoch ($t$)")
    ax2.set_ylabel("GPU Utilization ($u_t$)")
    ax2.legend(frameon=False, loc="upper right")
    _style_axes(ax2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_monetary_equilibrium.png", dpi=240)
    fig.savefig(FIG_DIR / "fig2_monetary_equilibrium.pdf")
    plt.close(fig)

    # 2. Payment Channel Amortization vs L1-Only Settlement under Robot Fleet Surge
    surge_ch = run_simulation(
        SimulationConfig(scenario="robot_fleet_surge", epochs=600, seed=42, use_payment_channels=True)
    )
    surge_l1 = run_simulation(
        SimulationConfig(scenario="robot_fleet_surge", epochs=600, seed=42, use_payment_channels=False)
    )

    t_surge = np.array([e.epoch for e in surge_ch.epochs])
    cum_l1_only = np.cumsum([e.l1_txs for e in surge_l1.epochs])
    cum_ch_l1 = np.cumsum([e.l1_txs for e in surge_ch.epochs])
    cum_ch_off = np.cumsum([e.channel_txs for e in surge_ch.epochs])

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(t_surge, cum_l1_only, label="L1-Only Settlement (On-Chain Txs)", color="#d62728", linewidth=1.9)
    ax.plot(t_surge, cum_ch_l1, label="State-Channel Mode (On-Chain L1 Txs)", color="#1f77b4", linewidth=1.9)
    ax.plot(
        t_surge,
        cum_ch_off,
        label="State-Channel Mode (Off-Chain Micropayments)",
        color="#2ca02c",
        linestyle="--",
        linewidth=1.6,
    )
    ax.axvline(250, color="#555555", linestyle=":", linewidth=1.2, label="2.6x Robot & Agent Surge (t=250)")
    ax.set_xlabel("Epoch ($t$)")
    ax.set_ylabel("Cumulative Transactions")
    ax.set_title("State-Channel Amortization During Autonomous Robot & Agent Fleet Surge")
    ax.legend(frameon=False, loc="upper left")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_robot_channel_latency.png", dpi=240)
    fig.savefig(FIG_DIR / "fig3_robot_channel_latency.pdf")
    plt.close(fig)

    # 3. Adversarial PoUI Spot-Checking Sweep
    probs = [0.02, 0.05, 0.10, 0.15, 0.25]
    fraud_counts = []
    slashed_totals = []
    for p in probs:
        adv_res = run_simulation(
            SimulationConfig(
                scenario="baseline",
                epochs=400,
                seed=42,
                dishonest_fraction=0.25,
                spot_check_prob=p,
            )
        )
        fraud_counts.append(adv_res.total_fraud_detected)
        slashed_totals.append(adv_res.total_slashed)

    fig, ax1 = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(probs))
    width = 0.36
    bars1 = ax1.bar(x - width / 2, fraud_counts, width, label="Fraud Events Detected", color="#ff7f0e")
    ax1.set_ylabel("Detected Fraud Events", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{int(p * 100)}%" for p in probs])
    ax1.set_xlabel("PoUI Spot-Check Probability ($p_{\\mathrm{check}}$)")
    _style_axes(ax1)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    bars2 = ax2.bar(x + width / 2, slashed_totals, width, label="Total Slashed ($\\tau$)", color="#9467bd")
    ax2.set_ylabel("Total Stake Slashed ($\\tau$)", color="#9467bd")

    ax1.set_title("PoUI Fraud Detection & Stake Slashing (25% Dishonest GPU Nodes)")
    ax1.set_ylim(0, 44)
    ax2.set_ylim(0, 3150)
    lines = [bars1, bars2]
    labels = [b.get_label() for b in lines]
    ax1.legend(lines, labels, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_adversarial_slashing.png", dpi=240)
    fig.savefig(FIG_DIR / "fig4_adversarial_slashing.pdf")
    plt.close(fig)

    summary = {
        "baseline": {
            "final_supply_tau": round(base_res.final_supply, 2),
            "total_l1_txs": base_res.total_l1_txs,
            "total_channel_txs": base_res.total_channel_txs,
            "mean_price_multiplier": round(float(np.mean(base_price)), 4),
            "mean_utilization": round(float(np.mean(base_util)), 4),
            "invariant_preserved": base_res.invariant_preserved,
        },
        "gpu_supply_shock": {
            "peak_price_multiplier": round(float(np.max(shock_price)), 4),
            "peak_utilization": round(float(np.max(shock_util)), 4),
            "final_supply_tau": round(shock_res.final_supply, 2),
            "invariant_preserved": shock_res.invariant_preserved,
        },
        "robot_fleet_surge": {
            "channel_mode_l1_txs": surge_ch.total_l1_txs,
            "channel_mode_offchain_txs": surge_ch.total_channel_txs,
            "l1_only_txs": surge_l1.total_l1_txs,
            "l1_reduction_pct": round(
                100.0 * (1.0 - (surge_ch.total_l1_txs / max(1, surge_l1.total_l1_txs))), 2
            ),
        },
        "adversarial_sweep": [
            {"spot_check_prob": p, "fraud_detected": f, "slashed_tau": round(s, 2)}
            for p, f, s in zip(probs, fraud_counts, slashed_totals)
        ],
    }
    DATA_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
