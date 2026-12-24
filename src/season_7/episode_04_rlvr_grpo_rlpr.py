import operator
import re

import numpy as np

OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def verifier_math(prompt: str, answer: str) -> int:
    """1 if the answer to a prompt such as "2+3 =" is right, else 0."""
    task = re.fullmatch(r"\s*(-?\d+)\s*([-+*/])\s*(-?\d+)\s*=\s*", prompt)
    if task is None:
        return 0
    left, sign, right = task.groups()
    try:
        return int(float(answer) == OPERATORS[sign](int(left), int(right)))
    except (ValueError, ZeroDivisionError):  # not a number, or a division by zero
        return 0


def rlvr_score(prompts, answers):
    return np.array([verifier_math(p, a) for p, a in zip(prompts, answers)], dtype=np.float64)


def grpo_advantages(group_rewards):
    mu = np.mean(group_rewards)
    std = np.std(group_rewards) + 1e-8
    return (group_rewards - mu) / std


def rlpr_reward(logp_with_reasoning, logp_without_reasoning):
    """How much the reasoning raises the mean probability of the tokens of the known answer.

    Rows are samples, columns are the tokens of the known answer. No verifier is needed.
    """
    return np.exp(logp_with_reasoning).mean(axis=1) - np.exp(logp_without_reasoning).mean(axis=1)


def main():
    prompts = ["2+3 =", "5*4 =", "10-7 =", "9/3 ="]
    answers = ["5", "19", "3", "3"]
    r = rlvr_score(prompts, answers)

    rng = np.random.default_rng(42)
    group_rewards = rng.integers(0, 2, size=8).astype(np.float64)
    adv = grpo_advantages(group_rewards)

    logp_without = np.minimum(rng.normal(-1.6, 0.4, size=(1, 5)), 0.0)
    logp_with = np.minimum(rng.normal(-1.2, 0.4, size=(8, 5)), 0.0)
    rlpr = rlpr_reward(logp_with, logp_without)

    print("\nSeason 7 / Ep 04 - RLVR / GRPO / RLPR (toy)")
    print("RLVR verifier rewards:", r.astype(int))
    print("GRPO normalized advantages:", np.round(adv, 4))
    print("RLPR rewards:", np.round(rlpr, 4))


if __name__ == "__main__":
    main()
