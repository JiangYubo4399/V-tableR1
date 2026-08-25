# V-tableR1

Implementation scaffold for **Anchored Reasoning on Tables: Bridging the Verifiability Gap in Multimodal Reinforcement Learning**.

**Accepted at EMNLP 2026.**

V-tableR1 trains a Qwen3-VL policy to emit table-relative anchors such as `<cell: Row 14, Col 4>`. A fixed VLM critic scores whether the complete trajectory is visually grounded. Process-Guided Policy Optimization (PGPO) combines:

- the interval-gated composite reward from Eq. 7;
- group-relative advantages over 16 rollouts;
- score-adaptive upper clipping from Eqs. 9-12;
- the 0-25% and 60-85% rollout-length active set from Eq. 10.

The implementation retains the internal `verl` Python namespace for compatibility with the upstream training engine. The distribution, release directory, recipe, checkpoints, and experiment names use `V-tableR1`.

## Paper defaults

| Setting | Value |
|---|---:|
| Policy | Qwen3-VL-2B / Qwen3-VL-4B |
| Critic | Qwen3-VL-32B regression VLM |
| Rollouts per query | 16 |
| Maximum response length | 2048 |
| Temperature / top-p | 1.0 / 0.9 |
| SFT / RL learning rate | 1e-5 / 5e-7 |
| Batch size | 128 |
| Lower / base upper clip | 0.20 / 0.28 |
| Process thresholds | 0.50 / 0.80 |
| High-confidence bonus alpha | 0.50 |
| Low-confidence credit beta | 0.20 |
| Seed | 42 |

The paper defines the score-adaptive clipping coefficient `gamma` but does not report its numeric value. This release exposes `PGPO_CLIP_GAMMA` and uses `1.0` as an explicit, overridable default.

## Data

Prepare a JSONL file with one object per table sample:

```json
{"image":"tables/1.png","task_type":"tqa","question":"What is the total?","answer":["75"],"trajectory":"<think>... <cell: Row 2, Col 3> ...</think><answer>{\"answer\":[\"75\"]}</answer>","verified":true,"split":"train"}
```

Use `task_type: "tfv"` with an `entailed` or `refuted` answer for fact verification. Non-training splits are written to `validation.parquet`. Only verified training rows with a trajectory enter SFT.

## Launch

```bash
RAW_DATA=/absolute/path/data.jsonl scripts/prepare_data.sh

MODEL_PATH=Qwen/Qwen3-VL-2B-Instruct scripts/run_sft.sh

CRITIC_MODEL_PATH=/absolute/path/critic-32b scripts/serve_critic.sh

POLICY_MODEL_PATH=/absolute/path/sft-checkpoint \
PGPO_CRITIC_URL=http://critic-host:8001/score \
scripts/run_pgpo.sh
```

`run_sft.sh` defaults to 32 GPUs and `run_pgpo.sh` to 64 GPUs, matching the paper. Override `NNODES`, `NPROC_PER_NODE`, or `GPUS_PER_NODE` for another cluster. A Ray cluster must already span all PGPO worker nodes before the head-node launch.

For evaluation:

```bash
POLICY_MODEL_PATH=/absolute/path/v-table-r1 \
PGPO_CRITIC_URL=http://critic-host:8001/score \
scripts/run_eval.sh
```

## Implementation map

- `recipe/v_table_r1/prompts.py`: Appendix L TQA/TFV prompts.
- `recipe/v_table_r1/reward.py`: anchored format parsing, answer checking, critic client, and Eq. 7.
- `verl/trainer/ppo/pgpo.py`: length-aware active-set construction.
- `verl/trainer/ppo/core_algos.py`: SAC-PGPO policy loss and score-adaptive clipping.
- `recipe/v_table_r1/critic_server.py`: HTTP inference service for a trained sigmoid regression critic.

This code is based on verl 0.7.0 and remains licensed under Apache-2.0. The upstream internal namespace and copyright notices are preserved.
