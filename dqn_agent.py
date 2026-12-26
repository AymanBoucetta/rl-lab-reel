"""Agent DQN en NumPy pur pour le labo reel (RealLabEnv).

Concu pour un environnement a interactions couteuses : reseau MLP leger,
replay buffer, target network, epsilon-greedy. Supporte deux regimes :
 - online pur (regime A) : apprentissage uniquement depuis les interactions reelles
 - pre-entrainement offline (regime B) : on remplit le buffer avec des traces
   de pentest manuel puis on fait des pas de gradient avant le online.
"""
import numpy as np
import random
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, ns, done):
        self.buf.append((np.asarray(s, dtype=np.float32), int(a), float(r),
                         np.asarray(ns, dtype=np.float32), bool(done)))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (np.stack(s), np.array(a), np.array(r, dtype=np.float32),
                np.stack(ns), np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


def he_init(fan_in, fan_out):
    return (np.random.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)).astype(np.float32)


class QNetwork:
    """MLP 2 couches : in -> hidden (ReLU) -> out. Backprop manuel."""
    def __init__(self, in_dim, hidden, out_dim):
        self.W1 = he_init(in_dim, hidden)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = he_init(hidden, out_dim)
        self.b2 = np.zeros(out_dim, dtype=np.float32)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def copy_from(self, other):
        self.W1 = other.W1.copy(); self.b1 = other.b1.copy()
        self.W2 = other.W2.copy(); self.b2 = other.b2.copy()

    def forward(self, x, cache=False):
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        q = a1 @ self.W2 + self.b2
        if cache:
            self._cache = (x, z1, a1)
        return q

    def backward(self, dq):
        x, z1, a1 = self._cache
        B = x.shape[0]
        gW2 = a1.T @ dq / B
        gb2 = dq.mean(axis=0)
        da1 = dq @ self.W2.T
        dz1 = da1 * (z1 > 0)
        gW1 = x.T @ dz1 / B
        gb1 = dz1.mean(axis=0)
        return [gW1, gb1, gW2, gb2]


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps; self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mhat = self.m[i] / (1 - self.b1 ** self.t)
            vhat = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class DQNAgent:
    def __init__(self, obs_dim, n_actions, hidden=64, lr=1e-3, gamma=0.95,
                 buffer_size=5000, batch_size=32, target_update=50,
                 eps_start=1.0, eps_end=0.05, eps_decay_steps=1000, seed=0):
        np.random.seed(seed); random.seed(seed)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.eps_start = eps_start; self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.online = QNetwork(obs_dim, hidden, n_actions)
        self.target = QNetwork(obs_dim, hidden, n_actions)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.learn_steps = 0
        self.total_steps = 0

    def epsilon(self):
        frac = min(1.0, self.total_steps / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, state, greedy=False):
        if (not greedy) and random.random() < self.epsilon():
            return random.randrange(self.n_actions)
        q = self.online.forward(np.asarray(state, dtype=np.float32)[None, :])
        return int(np.argmax(q[0]))

    def store(self, s, a, r, ns, done):
        self.buffer.push(s, a, r, ns, done)
        self.total_steps += 1

    def learn(self):
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        q = self.online.forward(s, cache=True)
        qn = self.target.forward(ns)
        target_a = r + self.gamma * (1.0 - d) * np.max(qn, axis=1)
        idx = np.arange(len(a))
        err = q[idx, a] - target_a
        dq = np.zeros_like(q)
        dq[idx, a] = np.clip(err, -1.0, 1.0)  # gradient de Huber
        grads = self.online.backward(dq)
        self.opt.step(self.online.params(), grads)
        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.target.copy_from(self.online)
        loss = np.where(np.abs(err) <= 1.0, 0.5 * err * err, np.abs(err) - 0.5).mean()
        return float(loss)

    def save(self, path):
        np.savez(path, W1=self.online.W1, b1=self.online.b1,
                 W2=self.online.W2, b2=self.online.b2)

    def load(self, path):
        d = np.load(path)
        self.online.W1 = d["W1"]; self.online.b1 = d["b1"]
        self.online.W2 = d["W2"]; self.online.b2 = d["b2"]
        self.target.copy_from(self.online)


if __name__ == "__main__":
    # Test de sanite : l'agent doit apprendre qu'une action donne une grosse
    # recompense (overfit d'une transition terminale).
    agent = DQNAgent(16, 9, eps_start=0.0, eps_end=0.0, eps_decay_steps=1)
    s = np.zeros(16, dtype=np.float32); s[0] = 1.0
    ns = np.ones(16, dtype=np.float32)
    for _ in range(64):
        agent.store(s, 3, 10.0, ns, True)   # action 3 -> reward 10, terminal
    for _ in range(600):
        agent.learn()
    q = agent.online.forward(s[None, :])[0]
    print("Q(s) =", np.round(q, 2))
    print("argmax =", int(np.argmax(q)), "(attendu : 3)")
    print("Q[3] =", round(float(q[3]), 2), "(doit approcher 10)")
    ok = int(np.argmax(q)) == 3 and abs(float(q[3]) - 10.0) < 1.0
    print("SANITE OK" if ok else "SANITE ECHEC")
