"""
sweep_seeds.py — Campagne multi-graines : A / B-naif / B-enrichi.
Reutilise les traces deja generees. Sauvegarde incrementale apres chaque run.
"""
import argparse
import json
import numpy as np
from real_lab_env import RealLabEnv
from dqn_agent import DQNAgent


def load_traces(path, agent):
    n = 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        t = json.loads(line)
        agent.buffer.push(
            np.asarray(t["s"], dtype=np.int32), int(t["a"]), float(t["r"]),
            np.asarray(t["ns"], dtype=np.int32), bool(t["done"]),
        )
        n += 1
    return n


def run(env, seed, pretrain, eps_start, episodes,
        batch=8, eps_decay=150, pretrain_steps=300):
    obs_dim = env.observation_space.shape[0]
    n_act = env.action_space.n
    agent = DQNAgent(obs_dim, n_act, batch_size=batch,
                     eps_start=eps_start, eps_decay_steps=eps_decay, seed=seed)
    if pretrain:
        load_traces(pretrain, agent)
        for _ in range(pretrain_steps):
            agent.learn()
    roots = []
    lengths = []
    real = 0
    for ep in range(episodes):
        obs, _ = env.reset()
        obs = np.asarray(obs, dtype=np.int32)
        done = False
        steps = 0
        root = False
        while not done:
            a = agent.select_action(obs)
            nobs, r, term, trunc, info = env.step(a)
            nobs = np.asarray(nobs, dtype=np.int32)
            agent.store(obs, a, r, nobs, bool(term or trunc))
            agent.learn()
            obs = nobs
            steps += 1
            real += 1
            if term:
                root = True
            done = bool(term or trunc)
        roots.append(1 if root else 0)
        lengths.append(steps)
    conv = None
    for i in range(len(roots)):
        if all(roots[i:]):
            conv = i + 1
            break
    cum = np.cumsum(lengths).tolist()
    return {
        "roots": roots, "lengths": lengths,
        "conv_ep": conv,
        "steps_at_conv": (cum[conv - 1] if conv else None),
        "total_steps": real,
        "fails": sum(1 for x in roots if x == 0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=18)
    p.add_argument("--msf-password", default="labpass123")
    p.add_argument("--out", default="sweep_results.json")
    args = p.parse_args()

    env = RealLabEnv(args.msf_password)
    regimes = [
        ("A", None, 1.0),
        ("B-naif", "manual_traces.jsonl", 0.2),
        ("B-enrichi", "manual_traces_aug.jsonl", 0.2),
    ]
    results = {}
    for seed in args.seeds:
        for name, pre, eps in regimes:
            key = f"{name}_seed{seed}"
            print(f"=== {key} ===", flush=True)
            res = run(env, seed, pre, eps, args.episodes)
            results[key] = res
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
            print(f"{key}: conv_ep={res['conv_ep']} steps@conv={res['steps_at_conv']} "
                  f"total={res['total_steps']} fails={res['fails']}", flush=True)
    print(">>> SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
