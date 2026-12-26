"""
make_traces_aug.py — Traces manuelles ENRICHIES (succes + contre-exemples).

Alterne deux types d'episodes:
  - PLAN_FAIL : bindshell AVANT recon (bloque par le gate -> echec), puis recon,
    puis bindshell (root). Donne a l'agent la transition manquante
    (etat initial, bindshell) -> echec, qui corrige le decalage de distribution.
  - PLAN_OK   : recon -> bindshell (root). Demo propre du chemin optimal.
"""
import argparse
import json
import numpy as np
from real_lab_env import RealLabEnv
from action_mapping import ACTIONS

NAME = {name: idx for idx, name in ACTIONS.items()}
RECON = NAME["recon_scan"]
BIND = NAME["connect_bindshell_1524"]
PLAN_FAIL = [BIND, RECON, BIND]
PLAN_OK = [RECON, BIND]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--out", default="manual_traces_aug.jsonl")
    p.add_argument("--msf-password", default="labpass123")
    args = p.parse_args()

    env = RealLabEnv(args.msf_password)
    n = 0
    with open(args.out, "w") as f:
        for ep in range(args.episodes):
            plan = PLAN_FAIL if ep % 2 == 0 else PLAN_OK
            obs, _ = env.reset()
            obs = np.asarray(obs, dtype=np.int32)
            for act in plan:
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
            kind = "fail-demo" if plan is PLAN_FAIL else "clean"
            print(f"ep {ep + 1}/{args.episodes} ({kind}) ok")
    print(f">>> {n} transitions ecrites dans {args.out}")


if __name__ == "__main__":
    main()
