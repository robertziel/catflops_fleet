"""Run the server on stdio - the transport an MCP host launches a local server over.

    docker run --rm -i ... vllm-usage-mcp:latest

Nothing is listened on, nothing is published: the host owns the pipe. The server reads
USAGE_MCP_LB_URL, USAGE_MCP_STATE_DIR, USAGE_MCP_LIBRARY, USAGE_MCP_RECIPES (required) and USAGE_MCP_TIMEOUT_S
from the environment (see readonly.Sources) and nothing else - in particular no .env file and no credential.
A configuration it cannot run with is refused in one line, exit 78 (EX_CONFIG), as the gateway refuses its own.
"""
from __future__ import annotations

import sys

from .readonly import Sources

EX_CONFIG = 78


def main() -> int:
    try:
        sources = Sources.from_env()
    except ValueError as exc:
        print(f"usage-mcp: refused: {exc}", file=sys.stderr)
        return EX_CONFIG
    from .server import build
    build(sources).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
