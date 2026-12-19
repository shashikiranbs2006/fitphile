"""ASGI entrypoint for Fitphile."""

import os
import uvicorn
from backend.main import app  # noqa: F401

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=False)
