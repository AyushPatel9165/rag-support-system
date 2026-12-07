"""
One-command demo script for the RAG customer support system.
Starts uvicorn in background, waits for readiness, runs demo calls,
prints results, then shuts down cleanly.
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:8000"
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wait_for_server(timeout: int = 90) -> bool:
    """Poll /health until the server responds with HTTP 200 or timeout expires."""
    print(f"Waiting for server (up to {timeout}s)...", flush=True)
    start = time.time()
    while time.time() - start < timeout:
        try:
            with _LOCAL_OPENER.open(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def post(path: str, payload: dict) -> dict:
    """Send a JSON POST request and return parsed JSON or error details."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _LOCAL_OPENER.open(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode()}
    except Exception as e:
        return {"error": str(e)}


def get(path: str) -> dict:
    """Send a GET request and return parsed JSON or error details."""
    try:
        with _LOCAL_OPENER.open(f"{BASE_URL}{path}", timeout=5) as r:
            return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}


def _format_sources(sources: list) -> list[str]:
    """Normalize source entries whether they are strings or dicts."""
    return [s["id"] if isinstance(s, dict) else str(s) for s in sources]


def main() -> None:
    """Start uvicorn, run in-scope and out-of-scope demo calls, and shut down."""
    print("=" * 72)
    print("  RAG CUSTOMER SUPPORT - AUTO DEMO")
    print("=" * 72)

    print("\n[1/5] Starting uvicorn (no reload, stdout suppressed)...")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "src.api:app",
            "--host", "127.0.0.1", "--port", "8000",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

    try:
        print("[2/5] Polling /health...")
        if not wait_for_server():
            print("FAILED: server never became ready.")
            return
        print("       READY.\n")

        print("[3/5] Health check ->", get("/health"), "\n")

        print("=" * 72)
        print("  CALL 1: Hinglish duplicate payment  (IN-SCOPE)")
        print("=" * 72)
        r1 = post("/resolve", {
            "complaint": "Mera payment do baar cut ho gaya but order confirm nahi hua"
        })
        print(f"  needs_human_review : {r1.get('needs_human_review')}")
        print(f"  confidence         : {r1.get('confidence')}")
        print(f"  latency_ms         : {r1.get('latency_ms')}")
        print(f"  sources            : {_format_sources(r1.get('sources', []))}")
        print("  --- answer ---")
        print(r1.get("answer", r1)[:800] if isinstance(r1.get("answer"), str) else r1)

        print()
        print("=" * 72)
        print("  CALL 2: Out-of-scope ('I want to buy a new car')  GUARDRAIL")
        print("=" * 72)
        r2 = post("/resolve", {"complaint": "I want to buy a new car"})
        print(f"  needs_human_review : {r2.get('needs_human_review')}")
        print(f"  confidence         : {r2.get('confidence')}")
        print(f"  latency_ms         : {r2.get('latency_ms')}")
        print(f"  sources            : {_format_sources(r2.get('sources', []))}")
        print("  --- answer ---")
        print(r2.get("answer", r2)[:400] if isinstance(r2.get("answer"), str) else r2)

        print()
        print("=" * 72)
        print("  DEMO COMPLETE")
        print("=" * 72)
        print("  Swagger UI (retry manually): http://127.0.0.1:8000/docs")

    finally:
        print("\nShutting down server...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("Done.")


if __name__ == "__main__":
    main()
