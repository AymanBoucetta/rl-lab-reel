path = "/home/kali/rl-lab-reel/lab_controller.py"
src = open(path).read()
start = "    def reset(self):"
end_anchor = "    def get_observation"
i = src.find(start)
j = src.find(end_anchor, i)
new = '''    def reset(self):
        # Soft-reset : tuer les sessions msf existantes re-rend la cible
        # exploitable, sans restaurer le snapshot a chaque episode.
        try:
            for sid in list(self.client.sessions.list.keys()):
                try:
                    self.client.call("session.stop", [str(sid)])
                except Exception:
                    pass
        except Exception:
            pass
        time.sleep(1)
        self.known_flags = {name: False for name in self.known_flags}
        self.access_level = ACCESS_NONE
        self.session_id = None

'''
if i == -1 or j == -1:
    print("NOMATCH i=", i, "j=", j)
else:
    src = src[:i] + new + src[j:]
    open(path, "w").write(src)
    import py_compile
    try:
        py_compile.compile(path, doraise=True)
        print("PATCH OK + COMPILE OK")
    except Exception as e:
        print("COMPILE FAIL:", e)
