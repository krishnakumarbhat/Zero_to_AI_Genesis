import numpy as np


def quantize_int4(w: np.ndarray):
    w_min, w_max = w.min(), w.max()
    scale = (w_max - w_min) / 15.0 + 1e-12
    q = np.clip(np.round((w - w_min) / scale), 0, 15)
    return q.astype(np.int8), w_min, scale


def dequantize_int4(q: np.ndarray, w_min: float, scale: float):
    return q.astype(np.float32) * scale + w_min


def train_adapter(X, Y, W0, method="lora", rank=2, epochs=1500, lr=0.1, seed=42):
    """Fit Y = X @ W starting from the frozen weights W0. Before training every method equals its base."""
    rng = np.random.default_rng(seed)
    if method == "qlora":
        W0 = dequantize_int4(*quantize_int4(W0))
    if method == "pissa":  # adapter = largest singular directions, base = the rest
        U, S, Vt = np.linalg.svd(W0, full_matrices=False)
        B = U[:, :rank] * np.sqrt(S[:rank])
        A = np.sqrt(S[:rank])[:, None] * Vt[:rank]
        W0 = W0 - B @ A
    else:  # B = 0, so B @ A changes nothing at first
        B = np.zeros((W0.shape[0], rank))
        A = rng.normal(0, 0.3, size=(rank, W0.shape[1]))
    magnitude = np.linalg.norm(W0, axis=0)

    def weights():
        W = W0 + B @ A
        return magnitude * W / np.linalg.norm(W, axis=0) if method == "dora" else W

    for _ in range(epochs):
        grad = X.T @ (X @ weights() - Y) / len(X)
        if method == "dora":  # the adapter turns the columns, the magnitude scales them
            V = W0 + B @ A
            length = np.linalg.norm(V, axis=0)
            direction = V / length
            along = np.sum(grad * direction, axis=0)
            grad = magnitude / length * (grad - direction * along)
            magnitude = magnitude - lr * along
        B, A = B - lr * grad @ A.T, A - lr * B.T @ grad

    return weights(), np.mean((X @ weights() - Y) ** 2)


def main():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 8))
    W0 = rng.normal(0, 0.5, size=(8, 6))
    change = rng.normal(size=(8, 2)) @ rng.normal(size=(2, 6))
    Y = X @ (W0 + change) + 0.05 * rng.normal(size=(300, 6))

    print("\nSeason 7 / Ep 01 - PEFT (LoRA family, toy)")
    print("The new task needs a change of rank 2. The noise alone gives an MSE of 0.0025.")
    print("MSE of the base weights:", round(float(np.mean((X @ W0 - Y) ** 2)), 4))
    for method in ("lora", "qlora", "dora"):
        print(f"{method}: MSE {train_adapter(X, Y, W0, method)[1]:.4f}")
    print("PiSSA keeps the r main directions of the base in the adapter. This change adds 2 more,")
    print("so they do not all fit into rank r:")
    for rank in (2, 4):
        print(f"pissa, rank {rank}: MSE {train_adapter(X, Y, W0, 'pissa', rank)[1]:.4f}")
    print("LoRA with rank 1 (too small):", round(float(train_adapter(X, Y, W0, rank=1)[1]), 4))


if __name__ == "__main__":
    main()
