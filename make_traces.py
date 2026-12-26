"""
make_traces.py — Genere un jeu de traces "pentest manuel" (demonstrations expertes)
en jouant une politique experte sur le lab reel, et les ecrit en JSONL.

Chaque transition = {s, a, r, ns, done}, meme format que ce que l'agent stocke
dans son ReplayBuffer. Sert de donnees offline pour pre-entrainer le DQN (regime B).

Expert = sequence optimale: reconnaissance -> exploit fiable -> root (2 pas).
"""
import argparse
import json
import numpy as np
from real_lab_env import RealLabEnv
from action_mapping import ACTIONS

NAME_TO_IDX = {name: idx for idx, name in ACTIONS.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--out", default="manual_traces.jsonl")
    p.add_argument("--msf-password", default="labpass123")
    args = p.parse_args()

    expert_plan = [
        NAME_TO_IDX["recon_scan"],
        NAME_TO_IDX["connect_bindshell_1524"],
    ]

    env = RealLabEnv(args.msf_password)
    n = 0
    with open(args.out, "w") as f:
        for ep in range(args.episodes):
            obs, _ = env.reset()
            obs = np.asarray(obs, dtype=np.int32)
            for act in expert_plan:
                nobs, r, term, trunc, info = env.step(act)
                nobs = np.asarray(nobs, dtype=np.int32)
                done = bool(term or trunc)
                f.write(json.dumps({
                    "s": obs.tolist(),
                    "a": int(act),
                    "r": float(r),
                    "ns": nobs.tolist(),
                    "done": done,
                }) + "\n")
                obs = nobs
                n += 1
                if done:
                    break
            print(f"episode expert {ep + 1}/{args.episodes} ok")
    print(f">>> {n} transitions ecrites dans {args.out}")


if __name__ == "__main__":
    main()
