"""
Espace d'action, d'observation et fonction de recompense
pour le labo reel (Kali -> Metasploitable2).

Design "Niveau 3" - PROPOSITION A VALIDER avec Ayman avant entrainement.
Portee volontairement reduite : labo a 2 noeuds (1 attaquant, 1 cible),
vulnerabilites connues et documentees de Metasploitable2 (cible
pedagogique officielle de Rapid7, concue pour ce type d'entrainement).
"""

from dataclasses import dataclass

TARGET_IP = "192.168.56.11"

# --- Espace d'observation ---------------------------------------------
MONITORED_PORTS = [21, 22, 23, 25, 80, 139, 445, 512, 1099, 1524, 3306, 5432, 6667, 8180, 3632]

OBS_FLAGS = [
    "port_21_open",
    "port_22_open",
    "port_23_open",
    "port_25_open",
    "port_80_open",
    "port_139_open",
    "port_445_open",
    "port_512_open",
    "port_1099_open",
    "port_1524_open",
    "port_3306_open",
    "port_5432_open",
    "port_6667_open",
    "port_8180_open",
    "port_3632_open",
]

ACCESS_NONE = 0
ACCESS_USER = 1
ACCESS_ROOT = 2


@dataclass
class Observation:
    flags: list
    access_level: int
    session_active: bool

    def to_vector(self):
        return [*self.flags, self.access_level, int(self.session_active)]


# --- Espace d'action -----------------------------------------------------
ACTIONS = {
    0: "recon_scan",
    1: "exploit_vsftpd_234",
    2: "exploit_unrealircd",
    3: "exploit_distcc",
    4: "exploit_samba_usermap",
    5: "exploit_java_rmi",
    6: "connect_bindshell_1524",
    7: "check_access",
    8: "end_episode",
}

N_ACTIONS = len(ACTIONS)

# --- Recompense ------------------------------------------------------------
REWARD_STEP_COST = -1
REWARD_RECON_NEW_INFO = 2
REWARD_EXPLOIT_FAIL = -3
REWARD_ACCESS_USER = 20
REWARD_ACCESS_ROOT = 50
REWARD_EPISODE_SUCCESS = 100
MAX_STEPS_PER_EPISODE = 20


# Recon-gating : flag d'observation (port) requis par chaque action offensive.
EXPLOIT_REQUIRED_FLAG = {
    "exploit_vsftpd_234": "port_21_open",
    "exploit_unrealircd": "port_6667_open",
    "exploit_distcc": "port_3632_open",
    "exploit_samba_usermap": "port_139_open",
    "exploit_java_rmi": "port_1099_open",
    "connect_bindshell_1524": "port_1524_open",
}
