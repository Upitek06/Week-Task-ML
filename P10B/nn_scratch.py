import numpy as np


def tanh(z):
    return np.tanh(z)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def bce_loss(y, y_hat, weights=None):
    p = np.clip(y_hat, 1e-12, 1.0 - 1e-12)
    loss = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if weights is not None:
        loss = weights * loss
    return float(np.mean(loss))


class MLP:
    def __init__(self, sizes, seed=42):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        self.vW, self.vb = [], []

        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))  # Xavier uniform
            W = rng.uniform(-limit, limit, (fan_in, fan_out))
            b = np.zeros((1, fan_out))
            self.W.append(W)
            self.b.append(b)
            self.vW.append(np.zeros_like(W))
            self.vb.append(np.zeros_like(b))

    def forward(self, X):
        a = X
        cache = [a]
        last = len(self.W) - 1
        for i in range(len(self.W)):
            z = a @ self.W[i] + self.b[i]
            a = tanh(z) if i < last else sigmoid(z)
            cache.append(a)
        return a, cache

    def backward(self, y, cache, weights=None):
        m = y.shape[0]
        delta = cache[-1] - y
        if weights is not None:
            delta = weights * delta
        delta = delta / m

        dW = [None] * len(self.W)
        db = [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            a_prev = cache[i]
            dW[i] = a_prev.T @ delta
            db[i] = np.sum(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.W[i].T) * (1.0 - a_prev ** 2)
        return dW, db

    def step(self, dW, db, lr, beta):
        for i in range(len(self.W)):
            self.vW[i] = beta * self.vW[i] + dW[i]
            self.vb[i] = beta * self.vb[i] + db[i]
            self.W[i] -= lr * self.vW[i]
            self.b[i] -= lr * self.vb[i]

    def get_params(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def set_params(self, params):
        self.W = [w.copy() for w in params[0]]
        self.b = [b.copy() for b in params[1]]


def gradient_check(eps=1e-7, tol=1e-5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 4))
    y = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]])
    w = np.where(y == 1.0, 3.5, 0.7)

    net = MLP([4, 3, 2, 1], seed=0)
    _, cache = net.forward(X)
    dW, db = net.backward(y, cache, w)

    g_ana, g_num = [], []
    for params, grads in ((net.W, dW), (net.b, db)):
        for P, ga in zip(params, grads):
            gn = np.zeros_like(P)
            for idx in np.ndindex(P.shape):
                old = float(P[idx])
                P[idx] = old + eps
                lp = bce_loss(y, net.forward(X)[0], w)
                P[idx] = old - eps
                lm = bce_loss(y, net.forward(X)[0], w)
                P[idx] = old
                gn[idx] = (lp - lm) / (2.0 * eps)
            g_ana.append(ga.ravel())
            g_num.append(gn.ravel())

    va = np.concatenate(g_ana)
    vn = np.concatenate(g_num)
    rel_err = float(np.linalg.norm(va - vn) / (np.linalg.norm(va) + np.linalg.norm(vn)))
    assert rel_err < tol, f"Grad check gagal: {rel_err:.3e}"
    return rel_err