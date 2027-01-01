"""
multi_host_hard.py — Version DURE de l'environnement multi-hotes.

Deux ajouts par rapport a multi_host_lab.py :

1) PORTS LEURRES (decoys) : chaque hote a UNE vraie faille (qui donne root)
   parmi les 3 connues, PLUS 0 a 2 ports leurres = des ports de faille ouverts
   au scan mais dont l'exploit ECHOUE sur cet hote. L'agent ne peut pas savoir
   d'avance lequel marche : il doit SONDER (essayer, echouer, reessayer).

2) OBSERVATION ENRICHIE (memoire) : on ajoute, par hote, les exploits deja
   TENTES. Sans cette memoire, apres un echec l'etat est identique a avant ->
   la politique greedy rejoue le meme mauvais exploit -> boucle infinie. Le
   flag memory=False permet de reproduire cet echec (demonstration).

On reutilise les constantes, le mapping d'actions et les recompenses de
multi_host_lab.py pour rester coherent avec le reste du projet.
"""
import argparse
import random

import numpy as np

from multi_host_lab import (
    N_HOSTS, EXPLOIT_PORTS, N_ACTIONS,
    parse_action, make_action, OPS,
    EXPLOIT_REQUIRED_PORT, ACCESS_NONE, ACCESS_ROOT,
    REWARD_STEP_COST, REWARD_NEW_INFO, REWARD_EXPLOIT_FAIL,
    REWARD_ACCESS_ROOT, REWARD_EPISODE_SUCCESS, MAX_STEPS_PER_EPISODE,
)
from dqn_agent import DQNAgent

# Les 6 actions d'exploit (pour les flags "deja tente")
EXPLOIT_NAMES = ["vsftpd", "unrealircd", "distcc", "samba", "javarmi", "bindshell"]
# Les 3 exploits qui donnent reellement root, et leur port
REAL_VULNS = {"vsftpd": 21, "samba": 139, "bindshell": 1524}

# Observation par hote : host_up + ports(7) + access + session + tried(6)
PER_HOST = 1 + len(EXPLOIT_PORTS) + 1 + 1 + len(EXPLOIT_NAMES)
OBS_DIM_HARD = N_HOSTS * PER_HOST


class HardHostState:
    def __init__(self):
        self.up = False
        self.ports_open = {p: False for p in EXPLOIT_PORTS}
        self.access = ACCESS_NONE
        self.session = None
        self.tried = {e: False for e in EXPLOIT_NAMES}

    def obs(self, memory=True):
        flags = [int(self.ports_open[p]) for p in EXPLOIT_PORTS]
        tried = [int(self.tried[e]) for e in EXPLOIT_NAMES] if memory else [0] * len(EXPLOIT_NAMES)
        return [int(self.up), *flags, self.access, int(self.session is not None), *tried]


class HardController:
    """Mock dur : vraie faille aleatoire + ports leurres, par hote."""

    def __init__(self, seed=None, max_decoys=2):
        self.rng = random.Random(seed)
        self.max_decoys = max_decoys
        self.state = [HardHostState() for _ in range(N_HOSTS)]
        self.truth = {}
        self.decoys = {}

    def _assign(self):
        self.truth = {}
        self.decoys = {}
        vuln_ports = list(REAL_VULNS.values())  # [21, 139, 1524]
        for i in range(N_HOSTS):
            expl = self.rng.choice(list(REAL_VULNS.keys()))
            port = REAL_VULNS[expl]
            self.truth[i] = (port, expl)
            # leurres : parmi les AUTRES ports de faille (ouverts mais morts ici)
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
        self.state[i].tried[op] = True  # memoire : cet exploit a ete tente ici
        req = EXPLOIT_REQUIRED_PORT.get(op)
        if not self.state[i].ports_open.get(req, False):
            return False  # port non decouvert -> echec (recon-gating)
        if op != real:
            return False  # port ouvert mais mauvais exploit (ou leurre) -> echec
        self.state[i].access = ACCESS_ROOT
        self.state[i].session = f"h{i}"
        return True

    def check(self, i):
        return self.state[i].access == ACCESS_ROOT

    def reset(self):
        self.state = [HardHostState() for _ in range(N_HOSTS)]
        self._assign()


class HardEnv:
    def __init__(self, controller, memory=True):
        self.ctrl = controller
        self.memory = memory
        self.obs_dim = OBS_DIM_HARD
        self.n_actions = N_ACTIONS
        self.steps = 0
        self._rooted = [False] * N_HOSTS

    def _obs(self):
        v = []
        for s in self.ctrl.state:
            v.extend(s.obs(self.memory))
        return v

    def _all_root(self):
        return all(self.ctrl.state[i].access == ACCESS_ROOT for i in range(N_HOSTS))

    def reset(self):
        self.ctrl.reset()
        self.steps = 0
        self._rooted = [False] * N_HOSTS
        return self._obs()

    def step(self, a):
        self.steps += 1
        reward = REWARD_STEP_COST
        kind, hi, op = parse_action(a)
        info = ""

        if kind == "net":
            if self.ctrl.net_discovery():
                reward += REWARD_NEW_INFO
            info = "net_discovery"
        elif kind == "end":
            return self._obs(), reward, True, {"all_root": self._all_root(),
                                               "steps": self.steps, "info": "end"}
        elif kind == "op":
            if op == "recon":
                if self.ctrl.recon(hi):
                    reward += REWARD_NEW_INFO
                info = f"recon h{hi}"
            elif op == "check":
                self.ctrl.check(hi)
                info = f"check h{hi}"
            else:
                ok = self.ctrl.exploit(hi, op)
                if ok and self.ctrl.state[hi].access == ACCESS_ROOT:
                    if not self._rooted[hi]:
                        self._rooted[hi] = True
                        reward += REWARD_ACCESS_ROOT
                    info = f"{op} h{hi} -> ROOT"
                else:
                    reward += REWARD_EXPLOIT_FAIL
                    info = f"{op} h{hi} echec"

        all_root = self._all_root()
        terminated = False
        if all_root:
            reward += REWARD_EPISODE_SUCCESS
            terminated = True
        truncated = self.steps >= MAX_STEPS_PER_EPISODE
        return self._obs(), reward, terminated or truncated, {"all_root": all_root,
                                                              "steps": self.steps, "info": info}


def evaluate(env, agent, n):
    succ = 0
    rew = 0.0
    steps = 0
    for _ in range(n):
        s = env.reset()
        done = False
        info = {}
        ep_r = 0.0
        while not done:
            a = agent.select_action(s, greedy=True)
            s, r, done, info = env.step(a)
            ep_r += r
        succ += int(info.get("all_root", False))
        rew += ep_r
        steps += info["steps"]
    return succ / n, rew / n, steps / n


def train(memory=True, episodes=5000, seed=0, eval_every=500, out_prefix="dqn_hard"):
    env = HardEnv(HardController(seed=seed), memory=memory)
    agent = DQNAgent(env.obs_dim, env.n_actions, hidden=64, lr=1e-3, gamma=0.95,
                     buffer_size=10000, batch_size=64, target_update=100,
                     eps_start=1.0, eps_end=0.05,
                     eps_decay_steps=max(3000, episodes * 6), seed=seed)
    tag = "MEMOIRE" if memory else "SANS MEMOIRE"
    print(f"--- entrainement mode DUR ({tag}) | obs_dim={env.obs_dim} ---")
    train_succ = []
    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False
        info = {}
        while not done:
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)
            agent.store(s, a, r, ns, done)
            agent.learn()
            s = ns
        train_succ.append(int(info.get("all_root", False)))
        if ep % eval_every == 0:
            sr, rr, st = evaluate(env, agent, 50)
            print(f"ep {ep:5d} | eps={agent.epsilon():.2f} | "
                  f"train_succ(100)={np.mean(train_succ[-100:]):.2f} | "
                  f"EVAL succ={sr:.2f} rew={rr:+.0f} pas={st:.1f}")
    fsucc, frew, fsteps = evaluate(env, agent, 200)
    print(f"=== FINAL ({tag}) : succes greedy={fsucc:.2f} | rew={frew:+.0f} | pas={fsteps:.1f} ===")
    agent.save(out_prefix + ".npz")
    return agent, fsucc


def trace_episode(agent, memory=True, seed=123):
    """Montre une partie greedy : l'agent sonde et recupere sur un leurre."""
    env = HardEnv(HardController(seed=seed), memory=memory)
    s = env.reset()
    print("\nConfig (verite cachee de l'agent) :")
    for i in range(N_HOSTS):
        port, expl = env.ctrl.truth[i]
        print(f"  h{i}: vraie faille={expl}(port {port}) | leurres={sorted(env.ctrl.decoys[i]) or '-'}")
    print("Trace greedy :")
    done = False
    info = {}
    total = 0
    while not done:
        a = agent.select_action(s, greedy=True)
        s, r, done, info = env.step(a)
        total += r
        print(f"  a={a:2d} | r={r:+4.0f} | {info['info']}")
    print(f"  -> root x3={info.get('all_root')} | total={total:+.0f} | pas={info['steps']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true",
                    help="entrainer AVEC et SANS memoire pour montrer la difference")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args()

    if args.compare:
        print("====== COMPARAISON : l'observation enrichie est-elle necessaire ? ======\n")
        ag_on, s_on = train(memory=True, episodes=args.episodes, seed=args.seed,
                            out_prefix="dqn_hard_mem")
        print()
        ag_off, s_off = train(memory=False, episodes=args.episodes, seed=args.seed,
                             out_prefix="dqn_hard_nomem")
        print("\n====== RESULTAT ======")
        print(f"AVEC memoire des exploits tentes : succes = {s_on:.2f}")
        print(f"SANS memoire                     : succes = {s_off:.2f}")
        print("\nTrace (agent AVEC memoire) :")
        trace_episode(ag_on, memory=True)
    else:
        ag, sc = train(memory=not args.no_memory, episodes=args.episodes, seed=args.seed)
        trace_episode(ag, memory=not args.no_memory)
