"""
deep_experiment.py — Tache PROFONDE : chaine d'exploitation plus longue.

Difference avec la tache de base : atteindre root ne termine PLUS l'episode.
Le succes (+bonus) exige la sequence complete :
    recon_scan -> exploit -> check_access (verification) -> end_episode
La verification (check_access alors que l'acces est root) pose un flag
'verified' AJOUTE a l'observation ; sans lui, end_episode echoue (pas de bonus).

But : tester si le pre-entrainement offline (naif vs enrichi) tient sur une
chaine de credit plus longue, vs l'online pur. Meme exploit (bindshell 1524)
que la tache de base, donc seule la PROFONDEUR de la chaine change."""
import argparse
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from action_mapping import (
    EXPLOIT_REQUIRED_FLAG, ACTIONS, N_ACTIONS, OBS_FLAGS,
    ACCESS_USER, ACCESS_ROOT,
    REWARD_STEP_COST, REWARD_RECON_NEW_INFO, REWARD_EXPLOIT_FAIL,
    REWARD_ACCESS_USER, REWARD_ACCESS_ROOT, REWARD_EPISODE_SUCCESS,
    MAX_STEPS_PER_EPISODE,
)
from lab_controller import LabController
from dqn_agent import DQNAgent

REWARD_VERIFY = 5
NAME = {name: idx for idx, name in ACTIONS.items()}


class DeepLabEnv(gym.Env):
    """Env tache profonde : root ne termine pas ; il faut verifier puis clore."""

    def __init__(self, msf_password: str):
        super().__init__()
        self.controller = LabController(msf_password)
        self.action_space = spaces.Discrete(N_ACTIONS)
        obs_len = len(OBS_FLAGS) + 3  # flags + access_level + session_active + verified
        self.observation_space = spaces.Box(low=0, high=2, shape=(obs_len,), dtype=np.int32)
        self.step_count = 0
        self.verified = False

    def _obs(self):
        vec = self.controller.get_observation().to_vector()
        return np.array([*vec, int(self.verified)], dtype=np.int32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.controller.reset()
        self.step_count = 0
        self.verified = False
        return self._obs(), {}

    def step(self, action: int):
        self.step_count += 1
        action_name = ACTIONS[action]
        reward = REWARD_STEP_COST
        prior_access = self.controller.access_level

        required_flag = EXPLOIT_REQUIRED_FLAG.get(action_name)
        if required_flag is not None and not self.controller.known_flags.get(required_flag, False):
            reward += REWARD_EXPLOIT_FAIL
            truncated = self.step_count >= MAX_STEPS_PER_EPISODE
            return self._obs(), reward, False, truncated, {"action_name": action_name, "detail": "bloque: recon requis"}

        result = None
        if action_name == "recon_scan":
            result = self.controller.recon_scan()
            if result.success and "nouvelle info" in result.info:
                reward += REWARD_RECON_NEW_INFO
        elif action_name == "exploit_vsftpd_234":
            result = self.controller.exploit_vsftpd_234()
        elif action_name == "exploit_unrealircd":
            result = self.controller.exploit_unrealircd()
        elif action_name == "exploit_distcc":
            result = self.controller.exploit_distcc()
        elif action_name == "exploit_samba_usermap":
            result = self.controller.exploit_samba_usermap()
        elif action_name == "exploit_java_rmi":
            result = self.controller.exploit_java_rmi()
        elif action_name == "connect_bindshell_1524":
            result = self.controller.connect_bindshell_1524()
        elif action_name == "check_access":
            result = self.controller.check_access()

        is_attack_action = action_name.startswith("exploit") or action_name == "connect_bindshell_1524"
        if result is not None and is_attack_action and not result.success:
            reward += REWARD_EXPLOIT_FAIL

        if self.controller.access_level > prior_access:
            if self.controller.access_level == ACCESS_USER:
                reward += REWARD_ACCESS_USER
            elif self.controller.access_level == ACCESS_ROOT:
                reward += REWARD_ACCESS_ROOT

        # --- Niveau profond : verification obligatoire avant de conclure ---
        if action_name == "check_access" and self.controller.access_level == ACCESS_ROOT and not self.verified:
            self.verified = True
            reward += REWARD_VERIFY

        terminated = False
        truncated = False
        if action_name == "end_episode":
            if self.verified and self.controller.access_level == ACCESS_ROOT:
                terminated = True
                reward += REWARD_EPISODE_SUCCESS
            else:
                truncated = True
        if self.step_count >= MAX_STEPS_PER_EPISODE and not terminated:
            truncated = True

        info = {"action_name": action_name, "verified": self.verified,
                "detail": result.info if result else "fin volontaire"}
        return self._obs(), reward, terminated, truncated, info


def gen_traces(env, out, enriched, episodes):
    """Demonstrations de la chaine profonde. enriched -> ajoute des contre-exemples
    (clore avant d'avoir verifie -> echec)."""
    recon = NAME["recon_scan"]
    bind = NAME["connect_bindshell_1524"]
    chk = NAME["check_access"]
    end = NAME["end_episode"]
    clean = [recon, bind, chk, end]            # chaine complete -> succes
    bad = [recon, bind, end]                    # fin avant verification -> echec
    n = 0
    with open(out, "w") as f:
        for ep in range(episodes):
            plan = bad if (enriched and ep % 2 == 0) else clean
            obs, _ = env.reset()
            obs = np.asarray(obs, dtype=np.int32)
            for a in plan:
                nobs, r, term, trunc, info = env.step(a)
                nobs = np.asarray(nobs, dtype=np.int32)
                done = bool(term or trunc)
                f.write(json.dumps({"s": obs.tolist(), "a": int(a), "r": float(r),
                                    "ns": nobs.tolist(), "done": done}) + "\n")
                obs = nobs
                n += 1
                if done:
                    break
    return n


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
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n,
                     batch_size=batch, eps_start=eps_start,
                     eps_decay_steps=eps_decay, seed=seed)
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
        success = False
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
                success = True
            done = bool(term or trunc)
        roots.append(1 if success else 0)
        lengths.append(steps)
    conv = None
    for i in range(len(roots)):
        if all(roots[i:]):
            conv = i + 1
            break
    cum = np.cumsum(lengths).tolist()
    return {"roots": roots, "lengths": lengths, "conv_ep": conv,
            "steps_at_conv": (cum[conv - 1] if conv else None),
            "total_steps": real, "fails": sum(1 for x in roots if x == 0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--msf-password", default="labpass123")
    p.add_argument("--out", default="deep_results.json")
    args = p.parse_args()

    env = DeepLabEnv(args.msf_password)

    print("=== generation des traces profondes ===", flush=True)
    ne = gen_traces(env, "deep_traces.jsonl", enriched=False, episodes=6)
    na = gen_traces(env, "deep_traces_aug.jsonl", enriched=True, episodes=8)
    print(f"traces: expert={ne} enrichi={na}", flush=True)

    regimes = [
        ("A", None, 1.0),
        ("B-naif", "deep_traces.jsonl", 0.2),
        ("B-enrichi", "deep_traces_aug.jsonl", 0.2),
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
    print(">>> DEEP SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
