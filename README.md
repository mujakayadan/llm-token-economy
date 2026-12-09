# LLM Token Economy (`TOKU`)

Protocol specification, discrete-epoch economic simulator, and research paper for a unified blockchain currency ($\tau$) anchored to verified LLM inference tokens, decentralized GPU compute, and autonomous virtual and physical robotics.

## Overview

- **Single Compute-Backed Currency ($\tau$):** $1\;\tau$ is anchored to $1{,}000$ standardized 70B-class FP8 LLM inference tokens at target GPU utilization ($u^* = 0.75$).
- **Proof-of-Useful-Inference (PoUI):** Heterogeneous GPU providers (`H100_SXM`, `A100_80G`, `L40S`, `RTX_4090`) mint $\tau$ by delivering verified inference capacity, with probabilistic spot-checking and stake slashing for dishonest nodes.
- **Bidirectional State Channels:** Virtual AI agents and physical robots (AMRs, drones, manipulators) stream sub-second micropayments for reasoning loops, Vision-Language-Action (VLA) inference, and physical energy without per-token L1 gas overhead.

## Repository Structure

```text
llm-token-economy/
├── paper/
│   ├── main.tex              # LaTeX2e research paper
│   ├── refs.bib              # Verified BibTeX bibliography
│   ├── figures/              # Architecture (TikZ) & simulation plots
│   ├── meta.json             # Blog metadata
│   └── .zenodo.json          # Zenodo archival metadata
├── scripts/
│   └── generate_figures.py   # Deterministic figure & table generator
├── src/llm_token_economy/
│   ├── ledger.py             # Unified ledger & payment channels
│   ├── compute_oracle.py     # GPU tiers & PoUI spot-checking
│   ├── monetary.py           # EIP-1559-style compute-pegged controller
│   ├── robotics.py           # Virtual agent & physical robot models
│   └── simulator.py          # Multi-agent discrete-epoch simulator
└── tests/
    └── test_simulator.py     # Invariant & scenario tests
```

## Quickstart

```bash
uv sync
uv run pytest -v
uv run python scripts/generate_figures.py
```
