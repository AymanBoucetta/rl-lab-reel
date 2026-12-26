import py_compile

amp = "/home/kali/rl-lab-reel/action_mapping.py"
s = open(amp).read()
if "3632" not in s:
    s = s.replace("6667, 8180]", "6667, 8180, 3632]", 1)
    s = s.replace('"port_8180_open",', '"port_8180_open",\n    "port_3632_open",', 1)
if "EXPLOIT_REQUIRED_FLAG" not in s:
    s += '''

# Recon-gating : flag d'observation (port) requis par chaque action offensive.
EXPLOIT_REQUIRED_FLAG = {
    "exploit_vsftpd_234": "port_21_open",
    "exploit_unrealircd": "port_6667_open",
    "exploit_distcc": "port_3632_open",
    "exploit_samba_usermap": "port_139_open",
    "exploit_java_rmi": "port_1099_open",
    "connect_bindshell_1524": "port_1524_open",
}
'''
open(amp, "w").write(s)
py_compile.compile(amp, doraise=True)

env = "/home/kali/rl-lab-reel/real_lab_env.py"
t = open(env).read()
if "EXPLOIT_REQUIRED_FLAG" not in t:
    t = t.replace("from action_mapping import (",
                  "from action_mapping import (\n    EXPLOIT_REQUIRED_FLAG,", 1)
anchor = "        prior_access = self.controller.access_level\n"
gate = '''        required_flag = EXPLOIT_REQUIRED_FLAG.get(action_name)
        if required_flag is not None and not self.controller.known_flags.get(required_flag, False):
            reward += REWARD_EXPLOIT_FAIL
            obs = self.controller.get_observation().to_vector()
            info = {"action_name": action_name, "detail": "bloque: recon requis"}
            truncated = self.step_count >= MAX_STEPS_PER_EPISODE
            return np.array(obs, dtype=np.int32), reward, False, truncated, info
'''
if "bloque: recon requis" not in t and anchor in t:
    t = t.replace(anchor, anchor + gate, 1)
open(env, "w").write(t)
py_compile.compile(env, doraise=True)

print("HARDEN OK | 3632:", "3632" in s, "| gate:", "bloque: recon requis" in t,
      "| nb import flag:", t.count("EXPLOIT_REQUIRED_FLAG"))
