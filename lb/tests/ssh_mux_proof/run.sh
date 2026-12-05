#!/bin/sh
# THE SHARED-CONNECTION PROOF against a REAL sshd (lb/tests/test_ssh_mux.py pins the words; this proves what OpenSSH does
# with them). One throwaway container (--init: a reaper at PID 1, as compose `init: true` gives the services): a Debian sshd on 127.0.0.1:22, and the gateway's own `cluster_exec.ssh_argv` /
# `prepare_control_dir` dialing it. Every "Accepted publickey" in sshd's log is one login = one logind session on a box.
#
#   sh lb/tests/ssh_mux_proof/run.sh            # from the checkout root; exits non-zero on any failed check
#
# Not in the pytest suite: the gateway's image has no sshd, and installing one there for a test would ship it.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
lb=$(cd "$here/../.." && pwd)
docker build -q -t fleet-ssh-mux-proof:test -f "$here/Dockerfile" "$here" >/dev/null
docker run --rm -v "$lb":/app:ro -w /app fleet-ssh-mux-proof:test python3 -I /app/tests/ssh_mux_proof/proof.py no-init
exec docker run --rm --init -v "$lb":/app:ro -w /app fleet-ssh-mux-proof:test python3 -I /app/tests/ssh_mux_proof/proof.py
