"""
train_multi_host.py — Entrainement DQN sur l'environnement pentest MULTI-HOTES.

Bonne pratique : on entraine d'abord sur le MOCK (rapide, deterministe, aucun
reseau) pour PROUVER que l'agent apprend la tache (decouverte -> scan -> bon
exploit par hote -> root sur les 3). On transfere/fine-tune ensuite sur le vrai
labo (lent) avec --real.

Usage :
  python train_multi_host.py                      # mock, 2000 episodes
  python train_multi_host.py --episodes 3000 --seed 1
  python train_multi_host.py --real --episodes 60 # vrai labo (lent)

Evaluation = politique GREEDY (epsilon=0) : c'est la vraie mesure de ce que
l'agent a appris, independamment de l'exploration.
"""
import argparse
import json
import time

import numpy as np

from dqn_agent import DQNAgent
from multi_host_lab import (
    MultiHostEnv, MockMultiHostController, RealMultiHostController,
    OBS_DIM, N_ACTIONS,
)


def evaluate(env, agent, n):
    """n episodes en politique greedy -> (taux_succes, reward_moyen, pas_moyen)."""
    succ = 0
    rew = 0.0
    steps = 0
    for _ in range(n):
        s = env.reset()
        done = False
        info = {}
        ep_r = 0.0
        t = 0
        while not done:
            a = agent.select_action(s, greedy=True)
            s, r, done, info = env.step(a)
            ep_r += r
            t += 1
        succ += int(info.get("all_root", False))
        rew += ep_r
        steps += t
    return succ / n, rew / n, steps / n


def train(real=False, episodes=2000, seed=0, eval_every=100, out_prefix="dqn_multi",
          warmstart=None, eps_decay=0, randomize=False):
    ctrl = (RealMultiHostController() if real
            else MockMultiHostController(randomize=randomize, seed=seed))
    env = MultiHostEnv(ctrl)
    assert env.obs_dim == OBS_DIM and env.n_actions == N_ACTIONS, "dimensions incoherentes"

    # Decroissance d'epsilon : explicite si fournie, sinon proportionnelle au
    # volume d'interactions attendu.
    eps_decay_steps = eps_decay if eps_decay > 0 else max(2000, episodes * 6)
    agent = DQNAgent(
        env.obs_dim, env.n_actions,
        hidden=64, lr=1e-3, gamma=0.95,
        buffer_size=10000, batch_size=64, target_update=100,
        eps_start=(0.3 if warmstart else 1.0), eps_end=0.05,
        eps_decay_steps=eps_decay_steps, seed=seed,
    )
    if warmstart:
        agent.load(warmstart)
        print(f"[warmstart] modele charge depuis {warmstart} (eps_start=0.3)")

    n_eval = 20 if not real else 3
    curve = []            # [(episode, eval_succes, eval_reward, eval_pas), ...]
    train_succ = []       # succes par episode d'entrainement (moyenne glissante)
    t0 = time.time()

    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False
        info = {}
        ep_r = 0.0
        while not done:
            a = agent.select_action(s)
            ns, r, done, info = env.step(a)
            agent.store(s, a, r, ns, done)
            agent.learn()
            s = ns
            ep_r += r
        train_succ.append(int(info.get("all_root", False)))

        if real:
            # Episodes lents : on logge CHAQUE episode pour suivre en direct,
            # et on sauvegarde regulierement (securite si msfrpcd lache).
            roll = float(np.mean(train_succ[-20:]))
            print(f"ep {ep:3d} | eps={agent.epsilon():.2f} | "
                  f"root x3={bool(info.get('all_root'))} | rew={ep_r:+.0f} | "
                  f"pas={info['steps']} | succ(20)={roll:.2f}")
            if ep % max(5, eval_every) == 0:
                agent.save(out_prefix + ".npz")
            time.sleep(1)  # laisser respirer msfrpcd entre deux episodes
        elif ep % eval_every == 0:
            sr, rr, st = evaluate(env, agent, n_eval)
            roll = float(np.mean(train_succ[-100:]))
            curve.append((ep, sr, rr, st))
            print(f"ep {ep:5d} | eps={agent.epsilon():.2f} | "
                  f"train_succ(100)={roll:.2f} | EVAL succ={sr:.2f} "
                  f"rew={rr:+.0f} pas={st:.1f}")

    dt = time.time() - t0
    fsucc, frew, fsteps = evaluate(env, agent, 50 if not real else 5)
    print(f"\n=== FINAL ({'REEL' if real else 'MOCK'}) ===")
    print(f"succes greedy = {fsucc:.2f} | reward moyen = {frew:+.0f} | "
          f"pas moyen = {fsteps:.1f} | duree = {dt:.1f}s")

    agent.save(out_prefix + ".npz")
    with open(out_prefix + "_curve.json", "w") as f:
        json.dump({"curve": curve, "final": [fsucc, frew, fsteps]}, f)
    print(f"modele -> {out_prefix}.npz | courbe -> {out_prefix}_curve.json")
    return fsucc


def eval_real(model_path="dqn_multi_mock.npz", episodes=3):
    """Deploie un modele deja entraine (ex. sur mock) sur le VRAI labo, en
    politique greedy, avec log par pas. C'est la demonstration de transfert :
    un agent entraine hors-ligne resout le vrai reseau."""
    env = MultiHostEnv(RealMultiHostController())
    agent = DQNAgent(env.obs_dim, env.n_actions)
    agent.load(model_path)
    print(f"=== DEPLOIEMENT sur le VRAI labo (modele {model_path}) ===")
    wins = 0
    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False
        info = {}
        total = 0.0
        print(f"--- episode reel {ep} ---")
        while not done:
            a = agent.select_action(s, greedy=True)
            s, r, done, info = env.step(a)
            total += r
            print(f"  a={a:2d} | r={r:+4.0f} | {info['info']}")
        ok = bool(info.get("all_root", False))
        wins += int(ok)
        print(f"  -> root x3 = {ok} | reward {total:+.0f} | pas {info['steps']}")
    print(f"\n=== {wins}/{episodes} episodes reussis sur le vrai reseau ===")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="entrainer sur le vrai labo")
    ap.add_argument("--eval-real", action="store_true",
                    help="deployer un modele entraine sur le vrai labo (greedy)")
    ap.add_argument("--model", default="dqn_multi_mock.npz",
                    help="modele a charger pour --eval-real")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--warmstart", default=None,
                    help="charger un modele avant d'entrainer (fine-tuning)")
    ap.add_argument("--eps-decay", type=int, default=0,
                    help="pas de decroissance d'epsilon (0 = auto)")
    ap.add_argument("--randomize", action="store_true",
                    help="mock : assignation faille<->hote aleatoire par episode "
                         "(domain randomization -> generalisation)")
    args = ap.parse_args()
    if args.eval_real:
        eval_real(model_path=args.model, episodes=max(1, min(args.episodes, 5)))
    else:
        if args.real:
            prefix = "dqn_multi_real"
        elif args.randomize:
            prefix = "dqn_multi_rand"
        else:
            prefix = "dqn_multi_mock"
        train(
            real=args.real, episodes=args.episodes, seed=args.seed,
            eval_every=args.eval_every, out_prefix=prefix,
            warmstart=args.warmstart, eps_decay=args.eps_decay,
            randomize=args.randomize,
        )
