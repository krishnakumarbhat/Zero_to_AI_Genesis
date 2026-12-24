"""Checks the formulas of the NumPy episodes against exact solutions and numerical gradients."""
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / f"season_{n}") for n in (0, 6, 7)]

import episode_01_peft_lora_family as peft
import episode_01_tabular_bellman_nstep as bellman
import episode_02_rlhf_reward_model_ppo as rlhf
import episode_02_trees_and_forest as forest
import episode_03_dpo_kto_orpo as preference
import episode_04_rlvr_grpo_rlpr as rlvr
import episode_06_imitation_offline_rl as offline


def test_value_iteration_matches_the_shortest_path():
    env = bellman.GridWorld(size=5, max_steps=50)
    value = bellman.value_iteration(env, gamma=0.95)
    for state in range(env.n_states - 1):
        row, col = env.idx_to_state(state)
        steps = (4 - row) + (4 - col)
        rewards = [-1.0] * (steps - 1) + [10.0]
        assert value[state] == pytest.approx(sum(r * 0.95**i for i, r in enumerate(rewards)), abs=1e-4)


@pytest.mark.parametrize("beta", [0.5, 2.0, 10.0])
def test_ppo_finds_the_exact_optimum(beta):
    reference, rewards = np.array([0.2, 0.0, -0.1]), np.array([-0.9, 0.7, 2.3])
    learned = rlhf.softmax(rlhf.train_policy(reference, rewards, beta))
    np.testing.assert_allclose(learned, rlhf.softmax(reference + rewards / beta), atol=0.04)


@pytest.mark.parametrize("method", ["lora", "dora", "pissa"])
def test_adapters_start_at_the_base_weights(method):
    rng = np.random.default_rng(0)
    X, base = rng.normal(size=(50, 8)), rng.normal(size=(8, 6))
    weights, error = peft.train_adapter(X, X @ base, base, method, epochs=0)
    np.testing.assert_allclose(weights, base, atol=1e-12)
    assert error < 1e-20


@pytest.mark.parametrize("method", ["lora", "dora"])
def test_adapters_learn_a_change_of_low_rank(method):
    rng = np.random.default_rng(1)
    X, base = rng.normal(size=(200, 8)), rng.normal(0, 0.5, size=(8, 6))
    target = base + rng.normal(size=(8, 2)) @ rng.normal(size=(2, 6))
    before = np.mean((X @ (base - target)) ** 2)
    assert peft.train_adapter(X, X @ target, base, method, epochs=2500)[1] < 0.001 * before


def test_cql_step_follows_the_gradient():
    rng = np.random.default_rng(2)
    start, eps = rng.normal(size=(2, 3)), 1e-6
    step = offline.offline_cql_update(start.copy(), [(0, 1, 0.0, 1)], alpha=1.0, lr=1.0)
    plain = offline.offline_cql_update(start.copy(), [(0, 1, 0.0, 1)], alpha=0.0, lr=1.0)

    def penalty(row):
        return np.log(np.exp(row).sum()) - row[1]

    gradient = [(penalty(start[0] + d) - penalty(start[0] - d)) / (2 * eps) for d in eps * np.eye(3)]
    np.testing.assert_allclose(plain[0] - step[0], gradient, atol=1e-6)


def test_discriminator_tells_expert_from_random_actions():
    states, actions = offline.make_expert_data()
    rng = np.random.default_rng(3)
    expert = offline.pair_features(states, actions)
    agent = offline.pair_features(rng.uniform(-2, 2, size=(300, 2)), rng.integers(0, 2, size=300))
    w = offline.gail_like_discriminator(expert, agent)
    assert (np.mean(expert @ w > 0) + np.mean(agent @ w <= 0)) / 2 > 0.65


def test_orpo_uses_odds():
    good, bad = np.log(0.8), np.log(0.1)
    odds_ratio = (0.8 / 0.2) / (0.1 / 0.9)
    expected = -good + 0.3 * np.log(1 + 1 / odds_ratio)
    assert preference.orpo_loss(np.array([good]), np.array([bad]), lam=0.3) == pytest.approx(expected)


def test_kto_measures_the_gain_over_the_reference():
    same = np.array([-1.0])
    assert preference.kto_loss(same, same, np.array([1])) == pytest.approx(0.5)
    better = preference.kto_loss(same + 0.5, same, np.array([1]), beta=1.0)
    assert better == pytest.approx(1 - 1 / (1 + np.exp(-0.5)))
    assert preference.kto_loss(same + 0.5, same, np.array([0]), beta=1.0) == pytest.approx(1 - better)


def test_rlpr_rewards_reasoning_that_helps():
    without = np.log(np.full((1, 2), 0.2))
    with_reasoning = np.log([[0.6, 0.8], [0.2, 0.2], [0.1, 0.1]])
    np.testing.assert_allclose(rlvr.rlpr_reward(with_reasoning, without), [0.5, 0.0, -0.1])


def test_verifier():
    assert [rlvr.verifier_math(*pair) for pair in
            [("2+3 =", "5"), ("5*4 =", "19"), ("9/3 =", "3.0"), ("9/3 =", "three"),
             ("1/0 =", "0"), ("what is 2+3", "5")]] == [1, 0, 1, 0, 0, 0]


def test_random_forest_is_repeatable():
    X, y = forest.make_multiclass_data(n_samples=150)
    first, second = (forest.SimpleRandomForest(n_trees=5).fit(X, y) for _ in range(2))
    assert [t.tree for t in first.trees] == [t.tree for t in second.trees]
