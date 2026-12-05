"""THE GATEWAY'S REQUIRED WIRING for a test's environment — what every lb/.env states beside LB_ALLOWED_HOSTS: its main
listener (LB_LISTEN), the hardware reports' key (LB_HW_SECRET) and its load balancers' endpoint range, publish address and display hosts (LB_ENDPOINT_*). No
default stands in for any of them (config.from_env refuses the boot naming the one missing), so a test that reads a
Config from an environment states them — this one set, so no test invents its own spelling."""

WIRING = {
    "LB_LISTEN": "0.0.0.0:8010",
    "LB_ENDPOINT_PORTS": "8020-8029",
    "LB_ENDPOINT_BIND": "127.0.0.1",
    "LB_ENDPOINT_URLS": "loopback=http://127.0.0.1,docker=http://vllm-lb",
    "LB_HW_SECRET": "s" * 40,          # the hardware reports' signing key (fleet_telemetry signs, hw verifies)
}

#: The same without LB_LISTEN — for an environment that states its own main listener (a subprocess on a free port).
ENDPOINT_WIRING = {k: v for k, v in WIRING.items() if k != "LB_LISTEN"}
