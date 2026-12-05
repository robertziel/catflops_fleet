# The shared-connection proof's box and gateway in one: the gateway's own base (python:3.12-slim, its openssh-client)
# plus an sshd to dial. Built by run.sh beside it; nothing of it ships.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server openssh-client procps \
    && rm -rf /var/lib/apt/lists/* && mkdir -p /run/sshd && useradd -m -s /bin/bash box
# What importing vllm_lb.cluster_exec pulls in (lb/Dockerfile pins the same).
RUN pip install --no-cache-dir pyyaml==6.0.3 ruamel.yaml==0.18.17
