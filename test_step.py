import sys
sys.path.insert(0, "/home/kali/rl-lab-reel")
from lab_controller import LabController

print(">>> Connexion RPC...")
ctrl = LabController(msf_password="labpass123")
print(">>> Connecte. Modules de paiements disponibles:", len(ctrl.client.modules.exploits))

print(">>> recon_scan()...")
r = ctrl.recon_scan()
print("recon_scan:", r)

print(">>> known_flags:", ctrl.known_flags)
