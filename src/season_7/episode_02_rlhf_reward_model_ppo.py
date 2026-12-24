import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def train_reward_model(features_w, features_l, epochs=500, lr=0.1):
    w = np.zeros(features_w.shape[1])
    for _ in range(epochs):
        rw = features_w @ w
        rl = features_l @ w
        diff = rw - rl
        grad = -((1 - sigmoid(diff))[:, None] * (features_w - features_l)).mean(axis=0)
        w -= lr * grad
    return w


def ppo_update(logits, logits_ref, actions, rewards, beta=0.1, lr=0.05, clip=0.2, epochs=4):
    """PPO with a clipped ratio. Each reward pays a fee for moving away from the reference policy."""
    pi_old = softmax(logits)
    drift = np.log(pi_old[actions]) - np.log(softmax(logits_ref)[actions])
    adv = rewards - beta * drift
    adv = adv - adv.mean()

    onehot = np.eye(len(logits))[actions]
    for _ in range(epochs):
        pi = softmax(logits)
        ratio = pi[actions] / pi_old[actions]
        clipped = ((ratio > 1 + clip) & (adv > 0)) | ((ratio < 1 - clip) & (adv < 0))
        weight = np.where(clipped, 0.0, adv * ratio)
        logits = logits + lr * (weight[:, None] * (onehot - pi)).mean(axis=0)
    return logits


def train_policy(logits_ref, response_rewards, beta, rounds=300, samples=512, seed=42):
    """Sample responses, score them, update. The exact optimum is pi_ref * exp(reward / beta)."""
    rng = np.random.default_rng(seed)
    logits = logits_ref.copy()
    for _ in range(rounds):
        actions = rng.choice(len(logits), size=samples, p=softmax(logits))
        logits = ppo_update(logits, logits_ref, actions, response_rewards[actions], beta)
    return logits


def main():
    rng = np.random.default_rng(42)

    features_w = rng.normal(loc=0.5, scale=1.0, size=(120, 6))
    features_l = rng.normal(loc=-0.2, scale=1.0, size=(120, 6))
    rm_w = train_reward_model(features_w, features_l)

    # three possible responses: bad, middle and good, scored by the reward model
    response_features = np.array([-0.2, 0.15, 0.5])[:, None] * np.ones((3, 6))
    rewards = response_features @ rm_w
    logits_ref = np.array([0.2, 0.0, -0.1])

    print("\nSeason 7 / Ep 02 - RLHF (reward model + PPO)")
    print("Reward model accuracy on pairs:", round(float(np.mean((features_w - features_l) @ rm_w > 0)), 4))
    print("Reward of each response:", np.round(rewards, 4))
    print("Reference policy:", np.round(softmax(logits_ref), 4))
    for beta in (0.5, 2.0, 10.0):
        learned = softmax(train_policy(logits_ref, rewards, beta))
        exact = softmax(logits_ref + rewards / beta)
        print(f"beta={beta}: learned {np.round(learned, 3)}, exact {np.round(exact, 3)}")


if __name__ == "__main__":
    main()
