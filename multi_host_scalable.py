"""
multi_host_scalable.py — Etape 3 : generalisation au NOMBRE D'HOTES.

Probleme : un MLP classique a une entree/sortie de taille fixe -> il ne marche
que pour le nombre d'hotes vu a l'entrainement. Solution : une architecture
INVARIANTE au nombre d'hotes.

Architecture (NumPy pur) :
  - TETE PARTAGEE PAR HOTE : le meme petit reseau traite les features de CHAQUE
    hote et sort les Q-valeurs des 8 operations de cet hote (recon, 6 exploits,
    check). Appliquee N fois pour N hotes, sans changer de parametres.
  - TETE GLOBALE : sur la MOYENNE des features des hotes (agregation invariante
    au nombre), sort les Q-valeurs des 2 actions globales (net_discovery, end).

  Q complet = [global(2), hote_0(8), hote_1(8), ..., hote_{N-1}(8)]  -> 2 + N*8.

On entraine sur N=3 et on evalue sur N=2,3,4,5,6,8 : si la tete partagee a appris
une regle LOCALE a l'hote, elle se transpose a n'importe quel nombre d'hotes.
"""
import argparse
import random
from collections import deque

import numpy as np

from dqn_agent import Adam
from multi_host_lab import (
    EXPLOIT_PORTS, EXPLOIT_REQUIRED_PORT, ACCESS_NONE, ACCESS_ROOT,
    REWARD_STEP_COST, REWARD_NEW_INFO, REWARD_EXPLOIT_FAIL,
    REWARD_ACCESS_ROOT, REWARD_EPISODE_SUCCESS,
)

OPS = ["recon", "vsftpd", "unrealircd", "distcc", "samba", "javarmi", "bindshell", "check"]
N_OPS = len(OPS)           # 8
N_GLOBAL = 2               # net_discovery, end_episode
A_NET, A_END = 0, 1
REAL_VULNS = {"vsftpd": 21, "samba": 139, "bindshell": 1524}

# features par hote : up + ports(7) + access + session = 10
F_PER_HOST = 1 + len(EXPLOIT_PORTS) + 1 + 1


def n_actions(n_hosts):
    return N_GLOBAL + n_hosts * N_OPS


def parse_action(a, n_hosts):
    if a == A_NET:
        return ("net", None, None)
    if a == A_END:
        return ("end", None, None)
    rel = a - N_GLOBAL
    return ("op", rel // N_OPS, OPS[rel % N_OPS])


def make_action(host_idx, op):
    return N_GLOBAL + host_idx * N_OPS + OPS.index(op)


# =====================================================================
#  ENVIRONNEMENT A N HOTES (mock)
# =====================================================================

class HostState:
    def __init__(self):
        self.up = False
        self.ports_open = {p: False for p in EXPLOIT_PORTS}
        self.access = ACCESS_NONE
        self.session = None

    def feat(self):
        flags = [int(self.ports_open[p]) for p in EXPLOIT_PORTS]
        return [int(self.up), *flags, self.access, int(self.session is not None)]


class ScalableController:
    """Mock a N hotes : chaque hote a une vraie faille tiree au hasard (+ leurres opt.)."""

    def __init__(self, n_hosts, seed=None, max_decoys=0):
        self.n = n_hosts
        self.rng = random.Random(seed)
        self.max_decoys = max_decoys
        self.state = [HostState() for _ in range(self.n)]
        self.truth = {}
        self.decoys = {}

    def _assign(self):
        self.truth = {}
        self.decoys = {}
        vuln_ports = list(REAL_VULNS.values())
        for i in range(self.n):
            expl = self.rng.choice(list(REAL_VULNS.keys()))
            port = REAL_VULNS[expl]
            self.truth[i] = (port, expl)
            others = [p for p in vuln_ports if p != port]
            k = self.rng.randint(0, min(self.max_decoys, len(others)))
            self.decoys[i] = set(self.rng.sample(others, k))

    def net_discovery(self):
        new = any(not s.up for s in self.state)
        for s in self.state:
            s.up = True
        return new

    def recon(self, i):
        if not self.state[i].up:
            return False
        reveal = {self.truth[i][0]} | self.decoys[i]
        new = False
        for p in reveal:
            if not self.state[i].ports_open[p]:
                new = True
            self.state[i].ports_open[p] = True
        return new

    def exploit(self, i, op):
        port, real = self.truth[i]
        req = EXPLOIT_REQUIRED_PORT.get(op)
        if not self.state[i].ports_open.get(req, False):
            return False
        if op != real:
            return False
        self.state[i].access = ACCESS_ROOT
        self.state[i].session = f"h{i}"
        return True

    def reset(self):
        self.state = [HostState() for _ in range(self.n)]
        self._assign()


class ScalableEnv:
    def __init__(self, n_hosts, seed=None, max_decoys=0):
        self.n = n_hosts
        self.ctrl = ScalableController(n_hosts, seed=seed, max_decoys=max_decoys)
        self.n_actions = n_actions(n_hosts)
        self.max_steps = 5 + 6 * n_hosts
        self.steps = 0
        self._rooted = [False] * n_hosts

    def _obs(self):
        return np.array([s.feat() for s in self.ctrl.state], dtype=np.float32)  # N x F

    def _all_root(self):
        return all(s.access == ACCESS_ROOT for s in self.ctrl.state)

    def reset(self):
        self.ctrl.reset()
        self.steps = 0
        self._rooted = [False] * self.n
        return self._obs()

    def step(self, a):
        self.steps += 1
        reward = REWARD_STEP_COST
        kind, hi, op = parse_action(a, self.n)
        if kind == "net":
            if self.ctrl.net_discovery():
                reward += REWARD_NEW_INFO
        elif kind == "end":
            return self._obs(), reward, True, {"all_root": self._all_root(), "steps": self.steps}
        elif kind == "op":
            if op == "recon":
                if self.ctrl.recon(hi):
                    reward += REWARD_NEW_INFO
            elif op == "check":
                pass
            else:
                ok = self.ctrl.exploit(hi, op)
                if ok and self.ctrl.state[hi].access == ACCESS_ROOT:
                    if not self._rooted[hi]:
                        self._rooted[hi] = True
                        reward += REWARD_ACCESS_ROOT
                else:
                    reward += REWARD_EXPLOIT_FAIL
        all_root = self._all_root()
        terminated = False
        if all_root:
            reward += REWARD_EPISODE_SUCCESS
            terminated = True
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, terminated or truncated, {"all_root": all_root, "steps": self.steps}


# =====================================================================
#  RESEAU INVARIANT AU NOMBRE D'HOTES (tete partagee + tete globale)
# =====================================================================

class SharedHeadQNet:
    def __init__(self, F, H, seed=0):
        rng = np.random.RandomState(seed)
        he = lambda a, b: (rng.randn(a, b) * np.sqrt(2.0 / a)).astype(np.float32)
        self.H = H
        self.W1 = he(F, H); self.b1 = np.zeros(H, np.float32)   # tete partagee
        self.W2 = he(H, N_OPS); self.b2 = np.zeros(N_OPS, np.float32)
        self.Wg1 = he(F, H); self.bg1 = np.zeros(H, np.float32)  # tete globale
        self.Wg2 = he(H, N_GLOBAL); self.bg2 = np.zeros(N_GLOBAL, np.float32)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2, self.Wg1, self.bg1, self.Wg2, self.bg2]

    def copy_from(self, other):
        for p, q in zip(self.params(), other.params()):
            p[...] = q

    def forward_single(self, host_feats):
        """host_feats: N x F -> Q complet (2 + N*N_OPS)."""
        hf = np.asarray(host_feats, np.float32)
        a1 = np.maximum(hf @ self.W1 + self.b1, 0.0)
        host_q = a1 @ self.W2 + self.b2                 # N x N_OPS
        pool = hf.mean(axis=0)
        ag = np.maximum(pool @ self.Wg1 + self.bg1, 0.0)
        gq = ag @ self.Wg2 + self.bg2                   # N_GLOBAL
        return np.concatenate([gq, host_q.reshape(-1)])

    def forward_batch(self, states, cache=False):
        """states: B x N x F -> Q: B x (2 + N*N_OPS)."""
        B, N, F = states.shape
        hf = states.reshape(B * N, F)
        z1 = hf @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)
        host_q = (a1 @ self.W2 + self.b2).reshape(B, N * N_OPS)
        pool = states.mean(axis=1)                       # B x F
        zg = pool @ self.Wg1 + self.bg1
        ag = np.maximum(zg, 0.0)
        gq = ag @ self.Wg2 + self.bg2                    # B x N_GLOBAL
        q = np.concatenate([gq, host_q], axis=1)
        if cache:
            self._c = (hf, z1, a1, pool, zg, ag, B, N)
        return q

    def backward(self, dq):
        hf, z1, a1, pool, zg, ag, B, N = self._c
        dgq = dq[:, :N_GLOBAL]                            # B x N_GLOBAL
        dhost = dq[:, N_GLOBAL:].reshape(B * N, N_OPS)    # (B*N) x N_OPS
        # tete globale
        gWg2 = ag.T @ dgq / B
        gbg2 = dgq.sum(axis=0) / B
        dag = dgq @ self.Wg2.T
        dzg = dag * (zg > 0)
        gWg1 = pool.T @ dzg / B
        gbg1 = dzg.sum(axis=0) / B
        # tete partagee (gradients accumules sur tous les hotes)
        gW2 = a1.T @ dhost / B
        gb2 = dhost.sum(axis=0) / B
        da1 = dhost @ self.W2.T
        dz1 = da1 * (z1 > 0)
        gW1 = hf.T @ dz1 / B
        gb1 = dz1.sum(axis=0) / B
        return [gW1, gb1, gW2, gb2, gWg1, gbg1, gWg2, gbg2]


class ScalableBuffer:
    def __init__(self, cap):
        self.buf = deque(maxlen=cap)

    def push(self, s, a, r, ns, d):
        self.buf.append((s.astype(np.float32), int(a), float(r), ns.astype(np.float32), bool(d)))

    def sample(self, bs):
        batch = random.sample(self.buf, bs)
        s, a, r, ns, d = zip(*batch)
        return (np.stack(s), np.array(a), np.array(r, np.float32), np.stack(ns), np.array(d, np.float32))

    def __len__(self):
        return len(self.buf)


class ScalableDQN:
    def __init__(self, F=F_PER_HOST, H=64, lr=1e-3, gamma=0.95, buffer=10000,
                 batch=64, target_update=100, eps_start=1.0, eps_end=0.05,
                 eps_decay=8000, seed=0):
        np.random.seed(seed); random.seed(seed)
        self.gamma = gamma; self.batch = batch; self.target_update = target_update
        self.eps_start = eps_start; self.eps_end = eps_end; self.eps_decay = eps_decay
        self.online = SharedHeadQNet(F, H, seed)
        self.target = SharedHeadQNet(F, H, seed)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params(), lr=lr)
        self.buf = ScalableBuffer(buffer)
        self.total_steps = 0; self.learn_steps = 0

    def epsilon(self):
        frac = min(1.0, self.total_steps / max(1, self.eps_decay))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def select_action(self, host_feats, greedy=False):
        na = N_GLOBAL + len(host_feats) * N_OPS
        if (not greedy) and random.random() < self.epsilon():
            return random.randrange(na)
        q = self.online.forward_single(host_feats)
        return int(np.argmax(q))

    def store(self, s, a, r, ns, d):
        self.buf.push(s, a, r, ns, d)
        self.total_steps += 1

    def learn(self):
        if len(self.buf) < self.batch:
            return
        s, a, r, ns, d = self.buf.sample(self.batch)
        q = self.online.forward_batch(s, cache=True)
        qn = self.target.forward_batch(ns)
        target = r + self.gamma * (1.0 - d) * np.max(qn, axis=1)
        idx = np.arange(len(a))
        err = q[idx, a] - target
        dq = np.zeros_like(q)
        dq[idx, a] = np.clip(err, -1.0, 1.0)
        grads = self.online.backward(dq)
        self.opt.step(self.online.params(), grads)
        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.target.copy_from(self.online)

    def save(self, path):
        np.savez(path, *self.online.params())

    def load(self, path):
        d = np.load(path)
        for p, k in zip(self.online.params(), d.files):
            p[...] = d[k]
        self.target.copy_from(self.online)


# =====================================================================
#  ENTRAINEMENT + EVALUATION MULTI-TAILLES
# =====================================================================

def evaluate(agent, n_hosts, episodes=100, seed=777, max_decoys=0):
    env = ScalableEnv(n_hosts, seed=seed, max_decoys=max_decoys)
    succ = 0
    for _ in range(episodes):
        s = env.reset(); done = False; info = {}
        while not done:
            a = agent.select_action(s, greedy=True)
            s, r, done, info = env.step(a)
        succ += int(info.get("all_root", False))
    return succ / episodes


def train(n_hosts=3, episodes=6000, seed=0, max_decoys=0):
    env = ScalableEnv(n_hosts, seed=seed, max_decoys=max_decoys)
    agent = ScalableDQN(eps_decay=max(8000, episodes * 6), seed=seed)
    print(f"--- entrainement sur N={n_hosts} hotes ({episodes} ep., obs partagee F={F_PER_HOST}) ---")
    train_succ = []
    for ep in range(1, episodes + 1):
        s = env.reset(); done = False; info = {}
        while not done:
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)
            agent.store(s, a, r, ns, done)
            agent.learn()
            s = ns
        train_succ.append(int(info.get("all_root", False)))
        if ep % 1000 == 0:
            print(f"ep {ep:5d} | eps={agent.epsilon():.2f} | train_succ(100)={np.mean(train_succ[-100:]):.2f}")
    agent.save("dqn_scalable.npz")
    return agent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=6000)
    ap.add_argument("--train-hosts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decoys", type=int, default=0)
    args = ap.parse_args()

    agent = train(n_hosts=args.train_hosts, episodes=args.episodes, seed=args.seed,
                  max_decoys=args.decoys)

    print("\n=== GENERALISATION AU NOMBRE D'HOTES (eval greedy, 100 ep.) ===")
    print(f"(entraine sur N={args.train_hosts} seulement)\n")
    print(" N hotes | taux de succes")
    print("---------|---------------")
    for N in [2, 3, 4, 5, 6, 8]:
        sr = evaluate(agent, N, episodes=100, max_decoys=args.decoys)
        flag = "  <- vu a l'entrainement" if N == args.train_hosts else ""
        print(f"   {N:2d}    |     {sr:.2f}{flag}")
