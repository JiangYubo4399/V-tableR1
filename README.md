<p align="center">
  <img src="assets/vtabler1-banner.svg" width="100%" alt="V-tableR1 — Anchored Reasoning on Tables" />
</p>

<h1 align="center">Anchored Reasoning on Tables</h1>

<p align="center"><strong>Bridging the Verifiability Gap in Multimodal Reinforcement Learning</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/EMNLP-2026-0F766E?style=for-the-badge" alt="EMNLP 2026" />
  <img src="https://img.shields.io/badge/Method-PGPO-0891B2?style=for-the-badge" alt="PGPO" />
  <img src="https://img.shields.io/badge/Model-2B_%7C_4B-6366F1?style=for-the-badge" alt="2B and 4B models" />
  <img src="https://img.shields.io/badge/License-Apache--2.0-F59E0B?style=for-the-badge" alt="Apache 2.0" />
  <img src="https://img.shields.io/github/last-commit/JiangYubo4399/V-tableR1?style=for-the-badge&color=14B8A6" alt="Last commit" />
</p>

<p align="center">
  <a href="#-the-verifiability-gap">Motivation</a> ·
  <a href="#-v-tabler1">Method</a> ·
  <a href="#-results-at-a-glance">Results</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-implementation-map">Code Map</a>
</p>

---

> **News · 2026** — V-tableR1 is accepted at **EMNLP 2026**. This repository contains the official training and evaluation implementation.

V-tableR1 makes visual table reasoning **auditable at the step level**. Instead of rewarding only a correct final answer, it asks the policy to attach a structured visual anchor to every reasoning step, checks those anchors with a critic VLM, and trains the policy with **Process-Guided Policy Optimization (PGPO)**.

<table align="center">
  <tr>
    <td align="center"><strong>64.87</strong><br/><sub>4B overall average</sub></td>
    <td align="center"><strong>7</strong><br/><sub>table benchmarks</sub></td>
    <td align="center"><strong>+10.66</strong><br/><sub>max gain over SFT</sub></td>
    <td align="center"><strong>18×</strong><br/><sub>larger models surpassed</sub></td>
  </tr>
</table>

## 🔍 The Verifiability Gap

A model can produce the right answer while citing the wrong row, inventing a value, or silently guessing from priors. Outcome-only rewards cannot tell these trajectories apart.

| Outcome supervision | Anchored Reasoning |
|---|---|
| Checks only the terminal answer | Exposes every visual claim as a checkable object |
| Shortcut guessing can receive full reward | Unsupported anchors are penalized by the critic |
| Intermediate evidence stays opaque | Coordinates, values, and roles remain auditable |

An anchor binds a reasoning step to the source table:

```text
<cell: Row 14, Col 4>
```

Conceptually, each anchor is a triple $a_k=(C_k,V_k,\rho_k)$ containing the referenced coordinate(s), extracted value(s), and structural role.

## ⚓ V-tableR1

```mermaid
flowchart LR
    T[Table Image + Query] --> P[Policy VLM]
    P --> A[Anchor-laden Visual CoT]
    A --> C[Critic VLM]
    T --> C
    C --> S[Anchor Fidelity Score]
    A --> R{Composite Reward}
    S --> R
    R --> G[PGPO]
    G -. update .-> P

    classDef input fill:#0b2228,stroke:#5eead4,color:#ecfeff;
    classDef policy fill:#111d3b,stroke:#818cf8,color:#eef2ff;
    classDef anchor fill:#3a2a0b,stroke:#fbbf24,color:#fef3c7;
    classDef critic fill:#16233b,stroke:#22d3ee,color:#cffafe;
    classDef optim fill:#102b29,stroke:#2dd4bf,color:#ccfbf1;
    class T input;
    class P policy;
    class A anchor;
    class C,S critic;
    class R,G optim;
```

The framework has three coupled pieces:

1. **Anchored reasoning protocol** — the policy emits visual chains-of-thought with explicit coordinate/value/role anchors.
2. **Critic VLM** — a fixed Qwen3-VL-32B regression model scores whether the complete trajectory is grounded in the table image.
3. **PGPO** — a GRPO-based objective combines critic-gated rewards, score-adaptive clipping, and length-aware rollout selection.

### Three behaviors, one reward interface

| Trajectory | Anchor status | Answer | PGPO interpretation |
|---|---|:---:|---|
| **Faithful** | Supported by the table | ✅ | Full credit; high-confidence bonus when applicable |
| **Hallucinated** | Wrong coordinate or value | ❌ / ✅ | Penalized through process score |
| **Shortcut** | Missing or invalid evidence | ✅ | Correctness credit is discounted |

### Paper defaults

| Setting | Value |
|---|---:|
| Policy | Qwen3-VL-2B / Qwen3-VL-4B |
| Critic | Qwen3-VL-32B regression VLM |
| Rollouts per query | 16 |
| Maximum response length | 2048 |
| Temperature / top-p | 1.0 / 0.9 |
| SFT / RL learning rate | 1e-5 / 5e-7 |
| Global batch size | 128 |
| Lower / base upper clip | 0.20 / 0.28 |
| Process thresholds $\tau_l$ / $\tau_h$ | 0.50 / 0.80 |
| High-confidence bonus $\alpha$ | 0.50 |
| Low-confidence credit $\beta$ | 0.20 |
| Seed | 42 |

> The paper defines the score-adaptive clipping coefficient $\gamma$ without reporting a numeric value. The release exposes `PGPO_CLIP_GAMMA` and uses an explicit, overridable default of `1.0`.

## 📊 Results at a glance

V-tableR1 is evaluated on **Table Fact Verification (TFV)** and **Table Question Answering (TQA)** across seven datasets.

| Model | TFV Avg. | TQA Avg. | Overall Avg. |
|---|---:|---:|---:|
| Qwen3-VL-2B (SFT) | 82.23 | 43.49 | 54.55 |
| **V-tableR1 (2B)** | **86.12** | **51.04** | **61.06** |
| Qwen3-VL-4B (SFT) | 85.61 | 46.60 | 57.75 |
| **V-tableR1 (4B)** | **88.45** | **55.44** | **64.87** |

Highlights from the paper:

- **FinQA:** 28.98% with V-tableR1-4B, outperforming the evaluated InternVL-2.5-14B and QVQ-72B results.
- **TabMWP:** 83.38% with V-tableR1-4B.
- **Zero-shot InfoTabs:** 88.94%, despite using no in-domain SFT or RL data.
- **PGPO ablation:** +4.78 TFV average and +4.61 TQA average over GRPO on the 2B model.

<details>
<summary><strong>Benchmarks</strong></summary>

| Task | Datasets |
|---|---|
| Table Fact Verification | TabFact, InfoTabs |
| Table Question Answering | FinQA, HiTab, TAT-QA, TabMWP, WikiTableQuestions |

InfoTabs and TAT-QA are evaluated zero-shot in the paper.

</details>

## 🚀 Quick start

### 1. Install

Create a CUDA/PyTorch environment compatible with your cluster, then install the repository in editable mode:

```bash
pip install -e .
```

### 2. Prepare anchored data

Provide one JSON object per table sample:

```json
{"image":"tables/1.png","task_type":"tqa","question":"What is the total?","answer":["75"],"trajectory":"<think>... <cell: Row 2, Col 3> ...</think><answer>{\"answer\":[\"75\"]}</answer>","verified":true,"split":"train"}
```

Use `task_type: "tfv"` with an `entailed` or `refuted` answer for fact verification. Non-training splits are written to `validation.parquet`; only verified training rows with trajectories enter SFT.

```bash
RAW_DATA=/absolute/path/data.jsonl scripts/prepare_data.sh
```

### 3. Supervised warm-up

```bash
MODEL_PATH=Qwen/Qwen3-VL-2B-Instruct scripts/run_sft.sh
```

### 4. Start the critic

```bash
CRITIC_MODEL_PATH=/absolute/path/critic-32b scripts/serve_critic.sh
```

### 5. Run PGPO

```bash
POLICY_MODEL_PATH=/absolute/path/sft-checkpoint \
PGPO_CRITIC_URL=http://critic-host:8001/score \
scripts/run_pgpo.sh
```

<details>
<summary><strong>Evaluation</strong></summary>

```bash
POLICY_MODEL_PATH=/absolute/path/v-table-r1 \
PGPO_CRITIC_URL=http://critic-host:8001/score \
scripts/run_eval.sh
```

</details>

> [!NOTE]
> The paper configuration uses 32 GPUs for SFT and 64 GPUs for PGPO. Override `NNODES`, `NPROC_PER_NODE`, or `GPUS_PER_NODE` for another cluster. A Ray cluster must already span all PGPO worker nodes before launching from the head node.

## 🗺️ Implementation map

```text
V-tableR1/
├── recipe/v_table_r1/
│   ├── prompts.py           # anchored TQA / TFV prompts
│   ├── reward.py            # parsing, answer checks, critic client, composite reward
│   └── critic_server.py     # Qwen3-VL critic HTTP service
├── verl/trainer/ppo/
│   ├── pgpo.py              # length-aware active-set construction
│   └── core_algos.py        # SAC-PGPO loss and score-adaptive clipping
├── scripts/
│   ├── prepare_data.sh
│   ├── run_sft.sh
│   ├── serve_critic.sh
│   ├── run_pgpo.sh
│   └── run_eval.sh
└── assets/vtabler1-banner.svg
```

The implementation retains the internal `verl` Python namespace for compatibility with the upstream training engine. Distribution names, recipes, checkpoints, and experiment names use **V-tableR1**.

## 🙏 Acknowledgements

V-tableR1 is built on [verl](https://github.com/volcengine/verl) 0.7.0 and remains licensed under [Apache-2.0](LICENSE). Upstream namespaces, copyright notices, and attribution are preserved.

---

<p align="center"><strong>Make every visual claim addressable. Make every reasoning step auditable.</strong></p>
