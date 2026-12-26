import sys, time
sys.path.insert(0, "/home/kali/rl-lab-reel")
from pymetasploit3.msfrpc import MsfRpcClient
from lab_controller import LabController

c = MsfRpcClient("labpass123", port=55553, ssl=True)
print("sessions avant nettoyage:", dict(c.sessions.list).keys())
for sid in list(c.sessions.list.keys()):
    try:
        c.call("session.stop", [str(sid)])
        print("  tue session", sid)
    except Exception as e:
        print("  err", sid, e)
time.sleep(3)
print("sessions apres:", dict(c.sessions.list).keys())

ctrl = LabController(msf_password="labpass123")
print(">>> exploit_vsftpd_234 (etat propre)...")
r = ctrl.exploit_vsftpd_234()
print("result:", r, "| access:", ctrl.access_level, "| sid:", ctrl.session_id)
