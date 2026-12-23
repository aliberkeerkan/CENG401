"""Start Image Lab: the FastAPI backend and the Vite frontend together.

    cd backend
    python main.py              # backend on 127.0.0.1:8000, frontend on :5173
    python main.py --lan        # also reachable from phones on the same network
    python main.py --open       # also open the browser (it is not opened by default)

No need to activate the virtual environment first: if backend/.venv exists
and this script was started with another Python, it restarts itself with the
venv's Python, so the packages from requirements.txt are the ones used.
Ctrl+C stops both servers.

(The FastAPI app itself is app/main.py; this file only starts the processes.)
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
FRONTEND = BACKEND.parent / "frontend"
WINDOWS = os.name == "nt"
VENV_PYTHON = BACKEND / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
BACKEND_PORT = 8000
FRONTEND_PORT = 5173


def use_venv() -> None:
    """Restart this script with the venv's Python if we are not in it."""
    if not VENV_PYTHON.exists():
        return
    if Path(sys.prefix).resolve() == VENV_PYTHON.parent.parent.resolve():
        return  # already running inside the venv
    print(f"[main] Using the virtual environment: {VENV_PYTHON}")
    sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]))


def check_backend_packages() -> bool:
    missing = []
    for module in ("fastapi", "uvicorn", "numpy", "scipy", "cv2", "PIL", "dotenv"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        print(f"[main] Missing Python packages: {', '.join(missing)}")
        print("[main] Create the venv and install them once:")
        print("         python -m venv .venv")
        pip_python = r".venv\Scripts\python" if WINDOWS else ".venv/bin/python"
        print(f"         {pip_python} -m pip install -r requirements.txt")
        return False
    return True


def find_npm() -> str | None:
    return shutil.which("npm.cmd" if WINDOWS else "npm") or shutil.which("npm")


def start(cmd: list[str], cwd: Path) -> subprocess.Popen:
    # A separate process group, so Ctrl+C handling and stopping stay in our hands
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0
    return subprocess.Popen(cmd, cwd=cwd, creationflags=flags,
                            start_new_session=not WINDOWS)


def stop(proc: subprocess.Popen, name: str) -> None:
    """Stop a process and its children (uvicorn --reload and vite start some)."""
    if proc.poll() is not None:
        return
    print(f"[main] Stopping the {name}...")
    if WINDOWS:
        subprocess.call(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def wait_for_backend(timeout: float = 30) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{BACKEND_PORT}/health", timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the Image Lab backend and frontend.")
    parser.add_argument("--lan", action="store_true",
                        help="listen on all network interfaces (phones on the same Wi-Fi)")
    parser.add_argument("--open", action="store_true", help="open the browser once the servers are up")
    parser.add_argument("--no-browser", action="store_true", help=argparse.SUPPRESS)  # old flag, now the default
    args = parser.parse_args()

    use_venv()
    if not check_backend_packages():
        return 1
    npm = find_npm()
    if npm is None:
        print("[main] npm was not found. Install Node.js (https://nodejs.org) and run again.")
        return 1
    if not (FRONTEND / "node_modules").exists():
        print("[main] Installing the frontend packages (first run only)...")
        if subprocess.call([npm, "install"], cwd=FRONTEND) != 0:
            print("[main] npm install failed.")
            return 1

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    backend = start([sys.executable, "-m", "uvicorn", "app.main:app", "--reload",
                     "--host", host, "--port", str(BACKEND_PORT)], BACKEND)
    vite_args = ["run", "dev", "--", "--port", str(FRONTEND_PORT)] + (["--host"] if args.lan else [])
    frontend = start([npm, *vite_args], FRONTEND)
    procs = {"backend": backend, "frontend": frontend}

    # Closing the terminal or a plain kill sends SIGTERM (Windows: Ctrl+Break):
    # turn it into a normal exit so the finally block stops both servers too.
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit(0))

    try:
        if wait_for_backend():
            print(f"[main] Backend ready:  http://127.0.0.1:{BACKEND_PORT}/health")
        else:
            print("[main] The backend did not answer within 30 s; see its output above.")
        url = f"http://localhost:{FRONTEND_PORT}"
        print(f"[main] Frontend:       {url}")
        print("[main] Press Ctrl+C to stop both.")
        if args.open and not args.no_browser:
            time.sleep(1.5)  # give vite a moment
            webbrowser.open(url)
        while True:
            for name, proc in procs.items():
                if proc.poll() is not None:
                    print(f"[main] The {name} stopped (exit code {proc.returncode}).")
                    return proc.returncode or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        print()
        return 0
    finally:
        for name, proc in procs.items():
            stop(proc, name)


if __name__ == "__main__":
    sys.exit(main())
