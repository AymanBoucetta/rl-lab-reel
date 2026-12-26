"""Entrainement DQN - regime A (online pur) sur le labo reel via RealLabEnv."""
import argparse, json, time
import numpy as np
from real_lab_env import RealLabEnv
from dqn_agent import DQNAgent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eps-decay-steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--msf-password", default="labpass123")
    p.add_argument("--out", default="train_metrics.json")
    p.add_argument("--save", default="dqn_online.npz")
    args = p.parse_args()

    env = RealLabEnv(args.msf_password)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    print(">>> obs_dim =", obs_dim, "| n_actions =", n_actions)
    agent = DQNAgent(obs_dim, n_actions, lr=args.lr, gamma=args.gamma,
                     batch_size=args.batch_size, eps_decay_steps=args.eps_decay_steps)

    metrics = []
    t0 = time.time()
    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        ep_return = 0.0
        ep_len = 0
        max_access = 0
        terminated = False
        losses = []
        for _ in range(args.max_steps):
            a = agent.select_action(obs)
            nobs, r, terminated, truncated, info = env.step(a)
            done = bool(terminated or truncated)
            agent.store(obs, a, r, nobs, done)
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)
            obs = nobs
            ep_return += r
            ep_len += 1
            max_access = max(max_access, int(env.controller.access_level))
            if done:
                break
        avg_loss = round(float(np.mean(losses)), 4) if losses else None
        elapsed = round(time.time() - t0, 1)
        metrics.append({
            "episode": ep, "return": round(ep_return, 2), "length": ep_len,
            "success_root": bool(terminated), "max_access": max_access,
            "epsilon": round(agent.epsilon(), 3), "avg_loss": avg_loss,
            "elapsed_s": elapsed,
        })
        print("ep %3d | ret %7.2f | len %2d | root %s | acc %d | eps %.2f | loss %s | %ss"
              % (ep, ep_return, ep_len, terminated, max_access, agent.epsilon(), avg_loss, elapsed))
        with open(args.out, "w") as f:
            json.dump(metrics, f, indent=2)
        agent.save(args.save)

    print(">>> Entrainement termine. Metriques:", args.out, "| Agent:", args.save)


if __name__ == "__main__":
    main()
