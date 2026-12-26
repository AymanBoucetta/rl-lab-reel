import sys
sys.path.insert(0, "/home/kali/rl-lab-reel")
from lab_controller import LabController

ctrl = LabController(msf_password="labpass123")
print(">>> connect_bindshell_1524()...")
r = ctrl.connect_bindshell_1524()
print("result:", r)
print("access_level:", ctrl.access_level)
