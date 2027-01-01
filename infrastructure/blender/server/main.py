"""Entry point of the local tool service: a plain Python process (Blender's bundled interpreter in the container) that supervises the Blender workers."""

import argparse
from pathlib import Path
import os
import sys


sys.dont_write_bytecode = True
service_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(service_root))

from server.application import run


def main():
    parser = argparse.ArgumentParser(description="Local AIStudio Blender tools")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--host", default=os.environ.get("BLENDER_BIND", "127.0.0.1"))
    parser.add_argument("--allowed-hosts", default=os.environ.get("BLENDER_ALLOWED_HOSTS", "127.0.0.1,localhost"))
    arguments = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    workspace = Path(arguments.workspace).expanduser().resolve()
    if not workspace.is_dir():
        parser.error("--workspace must name an existing directory")
    if not 1024 <= arguments.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    allowed = [item.strip().lower() for item in arguments.allowed_hosts.split(",") if item.strip()]
    run(workspace, arguments.port, arguments.host, allowed)


if __name__ == "__main__":
    main()
