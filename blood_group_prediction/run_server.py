"""
Single-command launcher for the Blood Group Prediction full-stack application.
Starts FastAPI with Uvicorn and opens the browser.
"""

import sys
import os
import webbrowser
import threading
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn


def open_browser():
    time.sleep(1.5)
    url = "http://127.0.0.1:8000"
    print(f"\nOpening browser at: {url}\n")
    webbrowser.open(url)


def main():
    print("=" * 75)
    print("BLOOD GROUP PREDICTION USING FINGERPRINTS — FULL-STACK WEB APPLICATION")
    print("Medi-Caps University, Indore | Dept. of Computer Science & Engineering")
    print("=" * 75)
    print("Starting FastAPI Backend Server on http://127.0.0.1:8000 ...")
    print("API Documentation available at: http://127.0.0.1:8000/docs")
    print("Press CTRL+C to stop the server.")
    print("=" * 75)

    threading.Thread(target=open_browser, daemon=True).start()

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
