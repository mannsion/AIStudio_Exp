"""Entry point: `python -m vision` serves on VISION_BIND:VISION_PORT with one worker."""
import os

import uvicorn

from .app import app

if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("VISION_BIND", "0.0.0.0"), port=int(os.environ.get("VISION_PORT", "8792")),
                workers=1, log_level="warning", access_log=False, timeout_graceful_shutdown=10)
