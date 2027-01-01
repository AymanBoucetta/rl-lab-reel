#!/bin/bash
# prepare_test_lab.sh — prepare le labo de TEST (6 cibles .11..16) a lancer sur Kali
#   1) demarre msfrpcd
#   2) applique le pare-feu "une faille par machine" (round-robin vsftpd/samba/ingreslock)
# Les cibles eteintes sont simplement ignorees (ECHEC affiche, sans gravite).
# Prerequis : sudo apt install -y sshpass
PASS="msfadmin"
RPC_PASS="labpass123"
SSH_OPTS="-oHostKeyAlgorithms=+ssh-rsa -oKexAlgorithms=+diffie-hellman-group1-sha1 -oCiphers=+aes128-cbc -oMACs=+hmac-sha1 -oStrictHostKeyChecking=no -oUserKnownHostsFile=/dev/null -oConnectTimeout=5"

declare -A PORTS
PORTS[192.168.56.11]="21 6200"    # vsftpd
PORTS[192.168.56.12]="139 445"    # samba
PORTS[192.168.56.13]="1524"       # ingreslock
PORTS[192.168.56.14]="21 6200"    # vsftpd
PORTS[192.168.56.15]="139 445"    # samba
PORTS[192.168.56.16]="1524"       # ingreslock

apply_fw () {
  local ip="$1"; shift
  local rules="iptables -F
iptables -A INPUT -i lo -j ACCEPT
iptables -A INPUT -m state --state ESTABLISHED,RELATED -j ACCEPT
iptables -A INPUT -p tcp --dport 22 -j ACCEPT
iptables -A INPUT -p icmp -j ACCEPT"
  local p
  for p in "$@"; do
    rules="$rules
iptables -A INPUT -p tcp --dport $p -j ACCEPT"
  done
  rules="$rules
iptables -P INPUT DROP"
  echo "[*] Pare-feu $ip  (ports: $*)"
  { echo "$PASS"; echo "$rules"; } | sshpass -p "$PASS" ssh $SSH_OPTS msfadmin@"$ip" "sudo -S sh" 2>/dev/null \
    && echo "    -> OK" || echo "    -> ECHEC (cible eteinte ou injoignable)"
}

echo "[*] (Re)demarrage de msfrpcd..."
pkill -f msfrpcd 2>/dev/null || true
sleep 1
msfrpcd -P "$RPC_PASS" -a 127.0.0.1 >/dev/null 2>&1 &
sleep 4
pgrep -f msfrpcd >/dev/null && echo "    -> msfrpcd OK" || echo "    -> ATTENTION msfrpcd KO"

for ip in 192.168.56.11 192.168.56.12 192.168.56.13 192.168.56.14 192.168.56.15 192.168.56.16; do
  apply_fw "$ip" ${PORTS[$ip]}
done
echo "[*] Labo de test pret."
