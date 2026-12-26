import sys
sys.path.insert(0, "/home/kali/rl-lab-reel")
from pymetasploit3.msfrpc import MsfRpcClient
c = MsfRpcClient("labpass123", port=55553, ssl=True)
ex = c.modules.use("exploit", "unix/ftp/vsftpd_234_backdoor")
pays = ex.payloads
print("cmd/unix/interact IN list?", "cmd/unix/interact" in pays)
print("contenant interact:", [p for p in pays if "interact" in p])
print("contenant bind:", [p for p in pays if "bind" in p][:6])
