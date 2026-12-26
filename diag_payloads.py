import sys
sys.path.insert(0, "/home/kali/rl-lab-reel")
from pymetasploit3.msfrpc import MsfRpcClient

c = MsfRpcClient("labpass123", port=55553, ssl=True)
ex = c.modules.use("exploit", "unix/ftp/vsftpd_234_backdoor")
print("TARGETS:", ex.targets)
print("TARGET actuel:", ex.target)
print("PAYLOADS compatibles:", ex.payloads)
print("missing required:", ex.missing_required)
