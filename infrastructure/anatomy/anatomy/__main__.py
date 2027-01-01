"""Entry point: `python -m anatomy` serves on ANATOMY_BIND:ANATOMY_PORT with one worker."""
import os

import uvicorn

from .app import app

if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("ANATOMY_BIND", "0.0.0.0"), port=int(os.environ.get("ANATOMY_PORT", "8767")),
                workers=1, log_level="warning", access_log=False, timeout_graceful_shutdown=10)
