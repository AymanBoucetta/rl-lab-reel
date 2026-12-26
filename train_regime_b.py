"""
train_regime_b.py — Regime B : pre-entrainement OFFLINE sur traces manuelles,
puis fine-tuning ONLINE sur le lab reel.
"""
import argparse
import json
import numpy as np

from real_lab_env import RealLabEnv
from dqn_agent import DQNAgent


def get_eps(agent):
    e = agent.epsilon
    return float(e() if callable(e) else e)


def load_traces(path, agent):
    n = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            agent.buffer.push(
                np.asarray(t["s"], dtype=np.int32),
                int(t["a"]),
                float(t["r"]),
                np.asarray(t["ns"], dtype=np.int32),
                bool(t["done"]),
            )
            n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eps-start", type=float, default=0.2)
    p.add_argument("--eps-decay-steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--pretrain-traces", default="manual_traces.jsonl")
    p.add_argument("--pretrain-steps", type=int, default=300)
    p.add_argument("--msf-password", default="labpass123")
    p.add_argument("--out", default="train_metrics_B.json")
    p.add_argument("--save", default="dqn_regimeB.npz")
    args = p.parse_args()

    env = RealLabEnv(args.msf_password)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = DQNAgent(
        obs_dim, n_actions,
        lr=args.lr, gamma=args.gamma,
        batch_size=args.batch_size,
        eps_start=args.eps_start,
        eps_decay_steps=args.eps_decay_steps,
        seed=0,
    )

    if args.pretrain_traces:
        k = load_traces(args.pretrain_traces, agent)
        print(f">>> offline: {k} transitions chargees dans le buffer")
        losses = []
        for _ in range(args.pretrain_steps):
            l = agent.learn()
            if l is not None:
                losses.append(float(l))
        tail = np.mean(losses[-50:]) if losses else float("nan")
        print(f">>> offline: {args.pretrain_steps} pas de gradient (loss~{tail:.3f})")

    metrics = []
    real_steps = 0
    for ep in range(args.episodes):
        obs, _ = env.reset()
        obs = np.asarray(obs, dtype=np.int32)
        done = False
        ep_ret = 0.0
        steps = 0
        root = False
        while not done:
            a = agent.select_action(obs)
            nobs, r, term, trunc, info = env.step(a)
            nobs = np.asarray(nobs, dtype=np.int32)
            agent.store(obs, a, r, nobs, bool(term or trunc))
            agent.learn()
            obs = nobs
            ep_ret += r
            steps += 1
            real_steps += 1
            if term:
                root = True
            done = bool(term or trunc)
        metrics.append({
            "episode": ep + 1,
            "return": ep_ret,
            "length": steps,
            "root": root,
            "epsilon": get_eps(agent),
            "real_steps_cumul": real_steps,
        })
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=2)
        agent.save(args.save)
        print(f"ep {ep + 1:2d} | ret {ep_ret:6.1f} | len {steps:2d} | root {root} | eps {get_eps(agent):.3f}")

    print(f">>> regime B termine | {real_steps} pas reels online | checkpoint {args.save}")


if __name__ == "__main__":
    main()
