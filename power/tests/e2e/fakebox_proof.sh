#!/bin/bash
# What the installed authorized_keys + sudoers allow, proven on a fake Ubuntu 24.04 box built with
# the REAL install/host-setup.sh (tests/e2e/fakebox). Its systemctl is a stub: nothing powers off.
# Run from power/:  FP_E2E_NET_PREFIX=<a free /24, e.g. 10.231.199> FP_E2E_OTHER_NET_PREFIX=<another, e.g. 10.231.198> \
#                   bash tests/e2e/fakebox_proof.sh
set -u
K=${FLEET_POWER_KEYS:-$HOME/.config/fleet-power/keys}
# THE TWO TEST NETWORKS' /24s, as their first three octets: the box's own (the address its keys are bound to, `from=`)
# and a second one the same key is refused from. Required: which private ranges are free is the host's to say.
P="${FP_E2E_NET_PREFIX:?set FP_E2E_NET_PREFIX to the first three octets of a free /24 for the isolated test network, e.g. 10.231.199}"
Q="${FP_E2E_OTHER_NET_PREFIX:?set FP_E2E_OTHER_NET_PREFIX to the first three octets of a second free /24, e.g. 10.231.198}"
# An isolated test network `$1` on the /24 `$2`.0: created when absent; one left from another run on another range
# is refused naming it (its fixed addresses would not exist there), never silently reused.
# A network this run made, or found on its own range, is THIS TEST'S (`NETS`) and is removed on exit; the refused one is
# somebody else's and is left alone.
NETS=""
test_net() {
  local have; have="$(docker network inspect -f '{{(index .IPAM.Config 0).Subnet}}' "$1" 2>/dev/null || true)"
  if [ -z "$have" ]; then docker network create --internal --subnet "$2.0/24" "$1" >/dev/null
  elif [ "$have" != "$2.0/24" ]; then echo "network $1 exists on $have, not $2.0/24: docker network rm $1" >&2; exit 2; fi
  NETS="$NETS $1"
}
# THE IMAGES ARE THIS RUN'S OWN (`…:e2e-<run id>`): a shared tag is another session's to rebuild or prune mid-run.
RUN="${FP_E2E_RUN_ID:-$$-$(date +%s)}"
IMG="fleet-power:e2e-$RUN"
BOX_IMG="fleet-power-fakebox:e2e-$RUN"
# ON EVERY EXIT the box, both networks and this run's images are removed: a network left behind holds its /24 on the host.
cleanup() { docker rm -f fp-box >/dev/null 2>&1; [ -z "${NETS:-}" ] || docker network rm $NETS >/dev/null 2>&1; docker rmi -f "$IMG" "$BOX_IMG" >/dev/null 2>&1; }
trap cleanup EXIT
docker build -q -t "$IMG" . >/dev/null
docker build -q -t "$BOX_IMG" -f tests/e2e/fakebox/Dockerfile . >/dev/null
test_net "fp-e2e" "$P"
test_net "fp-other" "$Q"
docker rm -f fp-box >/dev/null 2>&1
# The fake box installs the REAL host-setup.sh from PUBLIC keys only (copied here), from-box-b = the test network.
FPK="$(mktemp -d)"; cp "$K"/*.pub "$FPK/"; echo "${P}.0/24" > "$FPK/from-box-b"; chmod 755 "$FPK"; chmod 644 "$FPK"/*
docker run -d --name fp-box --network fp-e2e --ip ${P}.10 -v "$FPK":/fp-keys:ro "$BOX_IMG" >/dev/null
docker network connect --ip ${Q}.10 fp-other fp-box
sleep 1
S="ssh -F none -o IdentitiesOnly=yes -o IdentityAgent=none -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
run() { docker run --rm --network "${NET:-fp-e2e}" --user 1000:1000 -v "$K":/keys:ro "$IMG" sh -c "$1" 2>&1 | sed 's/^/    /'; echo "    -> rc=${PIPESTATUS[0]}"; }
echo "## 1 dry-run key: sudo only ANSWERS whether poweroff is allowed"; run "$S -T -i /keys/fleet-power-dryrun fleet-power@${P}.10 poweroff"
echo "## 2 power key with a hostile command: sshd runs the forced one (stub systemctl, as root)"; run "$S -T -i /keys/fleet-power fleet-power@${P}.10 'rm -rf / ; id'"
echo "## 3 dry-run key asking for a file: ignored, forced command again"; run "$S -T -i /keys/fleet-power-dryrun fleet-power@${P}.10 'cat /etc/shadow'"
echo "## 4 port forwarding (a -W tunnel to the box's own sshd) refused"; run "timeout 8 $S -W 127.0.0.1:22 -i /keys/fleet-power-dryrun fleet-power@${P}.10 </dev/null"
echo "## 5 a pty is refused"; run "$S -tt -i /keys/fleet-power-dryrun fleet-power@${P}.10"
echo "## 6 sudo inside the box refuses every systemctl but poweroff"
docker exec fp-box su -s /bin/bash fleet-power -c 'for c in "/usr/bin/systemctl poweroff" "/usr/bin/systemctl reboot" "/usr/bin/systemctl poweroff --force" "/bin/sh -c id"; do out=$(sudo -n -l $c 2>&1); echo "    sudo -l $c -> rc=$? ${out}"; done' 
echo "## 7 from=: the same key from a different address is refused"; NET=fp-other run "$S -T -i /keys/fleet-power-dryrun fleet-power@${Q}.10 poweroff"
echo "## 8 any other key (a throwaway one, not the operator's) is refused for fleet-power"; docker run --rm --network fp-e2e "$IMG" sh -c "ssh-keygen -q -t ed25519 -N '' -f /tmp/stranger && $S -T -i /tmp/stranger fleet-power@${P}.10 true" 2>&1 | sed 's/^/    /'
echo "## 9 the 2200 key with a hostile command: only -lgc 300,2200 runs (stub nvidia-smi, as root)"
run "$S -T -i /keys/fleet-clock-limit fleet-power@${P}.10 '-lgc 300,3000 ; id'"
echo "## 10 the 2300 key: only -lgc 300,2300 — one key per cap, neither can set the other's"
run "$S -T -i /keys/fleet-clock-limit-2300 fleet-power@${P}.10 '-lgc 300,2200'"
echo "## 11 the clock-release key: only -rgc"; run "$S -T -i /keys/fleet-clock-release fleet-power@${P}.10 '-lgc 300,3000'"
echo "## 12 the clock dry-run key: sudo only ANSWERS whether the cap would be allowed"
run "$S -T -i /keys/fleet-clock-dryrun fleet-power@${P}.10 anything"
echo "## 13 sudo allows exactly the three nvidia-smi argv and nothing else"
docker exec fp-box su -s /bin/bash fleet-power -c 'for c in "/usr/bin/nvidia-smi -lgc 300,2200" "/usr/bin/nvidia-smi -lgc 300,2300" "/usr/bin/nvidia-smi -rgc" "/usr/bin/nvidia-smi -lgc 300,3000" "/usr/bin/nvidia-smi -lgc 300,2250" "/usr/bin/nvidia-smi -lgc 2600" "/usr/bin/nvidia-smi -i 0 -lgc 300,2200" "/usr/bin/nvidia-smi -r" "/usr/bin/nvidia-smi" "/usr/bin/nvidia-smi -lgc 300,2200 ; id"; do out=$(sudo -n -l $c 2>&1); echo "    sudo -l $c -> rc=$? ${out}"; done'
echo "## what the stub nvidia-smi recorded (only the keys' own forced commands, as root):"; docker exec fp-box sh -c 'cat /tmp/nvidia-smi.log 2>/dev/null || echo "(no calls)"' | sed 's/^/    /'
echo "## what the stub systemctl recorded (only the power key's call, once):"; docker exec fp-box cat /tmp/systemctl.log | sed 's/^/    /'
echo "## the installed files:"; docker exec fp-box sh -c 'getent shadow fleet-power | cut -d: -f1,2; stat -c "%A %U:%G %n" /var/lib/fleet-power/.ssh /var/lib/fleet-power/.ssh/authorized_keys /etc/sudoers.d/fleet-power; cat /etc/sudoers.d/fleet-power; cut -c1-120 /var/lib/fleet-power/.ssh/authorized_keys' | sed 's/^/    /'
