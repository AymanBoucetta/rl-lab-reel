"""
RealLabEnv : environnement Gymnasium qui enveloppe LabController
pour entrainer un agent DQN sur le labo reel (Kali -> Metasploitable2).
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from action_mapping import (
    EXPLOIT_REQUIRED_FLAG,
    ACTIONS, N_ACTIONS, OBS_FLAGS,
    ACCESS_USER, ACCESS_ROOT,
    REWARD_STEP_COST, REWARD_RECON_NEW_INFO, REWARD_EXPLOIT_FAIL,
    REWARD_ACCESS_USER, REWARD_ACCESS_ROOT, REWARD_EPISODE_SUCCESS,
    MAX_STEPS_PER_EPISODE,
)
from lab_controller import LabController


class RealLabEnv(gym.Env):
    def __init__(self, msf_password: str):
        super().__init__()
        self.controller = LabController(msf_password)
        self.action_space = spaces.Discrete(N_ACTIONS)
        obs_len = len(OBS_FLAGS) + 2
        self.observation_space = spaces.Box(low=0, high=2, shape=(obs_len,), dtype=np.int32)
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.controller.reset()
        self.step_count = 0
        obs = self.controller.get_observation().to_vector()
        return np.array(obs, dtype=np.int32), {}

    def step(self, action: int):
        self.step_count += 1
        action_name = ACTIONS[action]
        reward = REWARD_STEP_COST
        prior_access = self.controller.access_level
        required_flag = EXPLOIT_REQUIRED_FLAG.get(action_name)
        if required_flag is not None and not self.controller.known_flags.get(required_flag, False):
            reward += REWARD_EXPLOIT_FAIL
            obs = self.controller.get_observation().to_vector()
            info = {"action_name": action_name, "detail": "bloque: recon requis"}
            truncated = self.step_count >= MAX_STEPS_PER_EPISODE
            return np.array(obs, dtype=np.int32), reward, False, truncated, info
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

        terminated = self.controller.access_level == ACCESS_ROOT
        if terminated:
            reward += REWARD_EPISODE_SUCCESS

        truncated = (action_name == "end_episode") or (self.step_count >= MAX_STEPS_PER_EPISODE)

        obs = self.controller.get_observation().to_vector()
        info = {"action_name": action_name, "detail": result.info if result else "fin volontaire"}
        return np.array(obs, dtype=np.int32), reward, terminated, truncated, info
