"""Prompt templates transcribed from Appendix L of the V-tableR1 paper."""

SYSTEM_PROMPT = """A conversation between User and Assistant. The user asks a question, and the assistant solves it. The assistant first writes the reasoning process and then provides the answer. The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively.
In the <think> section, explicitly cite the table-relative coordinates of visual evidence using <cell: Row x, Col y>."""

TQA_PROMPT = """<image>
Instruction: This is a short-answer table QA task. Answer the question based on the provided table image. In the <think> section, cite the table-relative coordinates of the visual evidence used in reasoning, using <cell: Row x, Col y>.
Question: {question}
Output Format:
<think>
reasoning process with cited table-relative coordinates
</think>
<answer>
{{"answer": ["answer1", "answer2", ...]}}
</answer>"""

TFV_PROMPT = """<image>
Instruction: This is a table fact verification task. Determine whether the statement is entailed or refuted by the provided table image. In the <think> section, cite the table-relative coordinates of the visual evidence used for verification, using <cell: Row x, Col y>.
Statement: {statement}
Output Format:
<think>
reasoning process with cited table-relative coordinates
</think>
<answer>
{{"answer": "entailed" or "refuted"}}
</answer>"""

CRITIC_SYSTEM_PROMPT = """You are the V-tableR1 process critic. Inspect the table image, question or statement, and complete anchored reasoning trajectory. Score whether every cited coordinate, extracted value, structural role, and logical use is supported by the source table. Return only JSON: {"process_score": <number from 0 to 1>}."""


def build_user_prompt(task_type: str, question: str) -> str:
    task_type = task_type.lower()
    if task_type == "tqa":
        return TQA_PROMPT.format(question=question)
    if task_type == "tfv":
        return TFV_PROMPT.format(statement=question)
    raise ValueError(f"Unsupported task_type {task_type!r}; expected 'tqa' or 'tfv'")
