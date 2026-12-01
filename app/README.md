---
title: Etch Recipe Benchmark
sdk: gradio
sdk_version: 6.32.0
python_version: "3.13"
app_file: app/app.py
suggested_hardware: cpu-basic
---

# Agent vs Bayesian optimization for etch recipes

ECE 8803-AI4 course project. A ViennaPS SF6/O2 trench-etch simulator is tuned toward a depth/bow/taper spec by
random search, two BoTorch Bayesian-optimization baselines and a Claude agent.

- **Replay**: step through any logged benchmark run call by call. Agent runs are replays of logged runs
  (sim records plus the agent's messages); this Space never calls Claude.
- **Live**: run random search or BO on the simulator with up to 20 calls.
- **Results**: the benchmark figures and pass-rate table.
