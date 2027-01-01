"""Small local web interface for the fraud ML pipeline.

Run with ``uv run fraud-ml-ui`` from the service directory. The server binds to
loopback by default so dataset paths and generated artifacts stay on the user's
machine.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from fraud_detection_ml_service.config import ServicePaths, default_service_root

REQUIRED_INPUTS = (
    "train_transaction.csv",
    "train_identity.csv",
    "test_transaction.csv",
    "test_identity.csv",
    "sample_submission.csv",
)
MAX_LOG_BYTES = 128_000

PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RiskWeave | Fraud ML Workbench</title>
  <style>
    :root { color-scheme: dark; --bg:#0b1220; --panel:#111c2e; --line:#26364c; --muted:#98a9bf; --text:#ecf3fb; --mint:#54e0bd; --blue:#82aaff; --amber:#f3bd6a; }
    * { box-sizing:border-box } body { margin:0; background:radial-gradient(ellipse at 85% -20%,#1d3850 0,transparent 42%),var(--bg); color:var(--text); font:15px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif }
    main { width:min(1120px,calc(100% - 36px)); margin:48px auto 72px } .eyebrow { color:var(--mint); text-transform:uppercase; letter-spacing:.14em; font-size:12px; font-weight:750 }
    h1 { font-size:clamp(34px,6vw,56px); line-height:1.04; letter-spacing:-.045em; margin:12px 0 } .intro { color:var(--muted); max-width:690px; margin:0 0 32px }
    .grid { display:grid; grid-template-columns:1.05fr .95fr; gap:18px } .card { background:linear-gradient(145deg,#142136,#101a2b); border:1px solid var(--line); border-radius:16px; padding:24px; box-shadow:0 18px 48px #02071138 }
    h2 { font-size:17px; margin:0 0 18px; letter-spacing:-.01em } label { display:block; font-size:13px; color:#c3d0df; margin:16px 0 7px } input { width:100%; border:1px solid #34465f; border-radius:9px; color:var(--text); background:#0b1423; padding:12px 13px; font:inherit; outline:none } input:focus { border-color:var(--mint); box-shadow:0 0 0 3px #54e0bd20 }
    .row { display:grid; grid-template-columns:1fr 1fr; gap:12px }.hint { color:var(--muted); font-size:12px; margin-top:6px } button { margin-top:22px; width:100%; border:0; border-radius:9px; color:#06251e; background:var(--mint); font-weight:800; font:inherit; padding:13px 16px; cursor:pointer } button:hover { filter:brightness(1.06) } button:disabled { opacity:.55; cursor:wait }
    .steps { display:grid; gap:10px; margin:0; padding:0; list-style:none } .steps li { display:flex; align-items:center; gap:11px; padding:11px 12px; border:1px solid #24344a; background:#0d1726; border-radius:9px; color:#cbd8e7 } .num { color:var(--blue); font-size:11px; font-weight:800; letter-spacing:.08em; width:24px }
    .status { margin-top:18px; padding:13px 14px; border:1px solid var(--line); border-radius:10px; display:flex; justify-content:space-between; gap:12px; align-items:center; color:var(--muted) } .pill { white-space:nowrap; border-radius:99px; padding:3px 10px; color:var(--amber); background:#f3bd6a18; font-size:12px; font-weight:750 }.pill.ready { color:var(--mint); background:#54e0bd18 }.pill.running { color:var(--blue); background:#82aaff18 }
    .output { margin-top:18px } pre { height:280px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; background:#08111e; border:1px solid #22334a; color:#bfd0e1; border-radius:10px; padding:14px; font:12px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace; margin:0 } .paths { color:var(--muted); font-size:12px; margin-top:14px; overflow-wrap:anywhere }
    .notice { margin-top:18px; padding:12px 14px; border-left:2px solid var(--amber); color:#c7d1df; background:#f3bd6a0b; font-size:13px } footer { margin-top:26px; color:#73869f; font-size:12px }
    @media(max-width:760px) { main { margin-top:30px } .grid { grid-template-columns:1fr } .card { padding:19px } }
  </style>
</head>
<body><main>
  <div class="eyebrow">RiskWeave AI | local workbench</div>
  <h1>Fraud model, end to end.</h1>
  <p class="intro">Run the existing pipeline from a small local dashboard. Your dataset and generated model artifacts stay in this checkout; this page does not upload them anywhere.</p>
  <div class="grid">
    <section class="card"><h2>Configure a run</h2>
      <form id="run-form">
        <label for="raw-dir">Dataset folder</label><input id="raw-dir" name="raw_dir" spellcheck="false" placeholder="data/raw/ieee_cis/original" required>
        <div class="hint">Folder containing the five IEEE-CIS CSV files. Use an absolute path or a path relative to the service folder.</div>
        <div class="row"><div><label for="rounds">Training rounds</label><input id="rounds" name="rounds" type="number" min="1" max="10000" value="1000"></div>
        <div><label for="limit">Prediction rows</label><input id="limit" name="prediction_limit" type="number" min="0" value="1000"><div class="hint">0 scores every test row.</div></div></div>
        <button id="start" type="submit">Run ETL, model training, and prediction</button>
      </form>
      <div class="status"><span id="status-text">Checking local setup...</span><span id="pill" class="pill">Loading</span></div>
    </section>
    <section class="card"><h2>What happens</h2><ol class="steps">
      <li><span class="num">01</span><span>Validate and join the CSV inputs; write a local ETL run.</span></li>
      <li><span class="num">02</span><span>Build chronological train, validation, and holdout features.</span></li>
      <li><span class="num">03</span><span>Train LightGBM and evaluate using validation data.</span></li>
      <li><span class="num">04</span><span>Score a test sample and write a predictions CSV.</span></li>
    </ol><div class="notice">The dataset is not included in Git. Get it through an authorized source, then point this form to its folder. A full training run may need several GB of free disk space and can take a while.</div></section>
  </div>
  <section class="card output"><h2>Run output</h2><pre id="log">No run started yet.</pre><div class="paths" id="paths"></div></section>
  <footer>Local-only interface | Python standard library | same pipeline as <code>fraud-ml pipeline</code></footer>
</main><script>
const form=document.querySelector('#run-form'), start=document.querySelector('#start'), log=document.querySelector('#log'), statusText=document.querySelector('#status-text'), pill=document.querySelector('#pill'), paths=document.querySelector('#paths');
async function refresh(){try{const raw=document.querySelector('#raw-dir');const r=await fetch('/api/status?raw_dir='+encodeURIComponent(raw.value));const s=await r.json();statusText.textContent=s.message;pill.className='pill '+(s.running?'running':s.ready?'ready':'');pill.textContent=s.running?'Running':s.ready?'Ready':'Needs data';start.disabled=s.running;raw.value ||= s.default_raw_dir;paths.textContent='Service: '+s.service_root+(s.prediction_path?' | Latest predictions: '+s.prediction_path:'');log.textContent=s.log||'No run started yet.';log.scrollTop=log.scrollHeight}catch(e){statusText.textContent='Dashboard status unavailable';}}
form.addEventListener('submit',async e=>{e.preventDefault();start.disabled=true;try{const payload=Object.fromEntries(new FormData(form));payload.rounds=Number(payload.rounds);payload.prediction_limit=Number(payload.prediction_limit);const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const result=await r.json();if(!r.ok)alert(result.message||result.error||'Could not start the run.');}catch(e){alert('Could not contact the local dashboard.');}await refresh();});
refresh();setInterval(refresh,1800);
</script></body></html>"""


class DashboardState:
    def __init__(self, paths: ServicePaths) -> None:
        self.paths = paths
        self.lock = threading.Lock()
        self.running = False
        self.process: subprocess.Popen[str] | None = None
        self.log_path = paths.data / "ui" / "latest_run.log"
        self.prediction_path: Path | None = None

    def status(self, raw_directory: str | None = None) -> dict[str, Any]:
        raw = Path(raw_directory).expanduser() if raw_directory else self.paths.raw
        if raw_directory and not raw.is_absolute():
            raw = self.paths.root / raw
        raw = raw.resolve()
        missing = [name for name in REQUIRED_INPUTS if not (raw / name).is_file()]
        message = (
            f"{len(REQUIRED_INPUTS) - len(missing)} of {len(REQUIRED_INPUTS)} required CSV files found"
            if missing
            else "All five required CSV files found. Ready to run."
        )
        if self.running:
            message = "Pipeline is running. This page refreshes logs automatically."
        try:
            log = self.log_path.read_text(encoding="utf-8", errors="replace")[-MAX_LOG_BYTES:]
        except OSError:
            log = ""
        return {
            "service_root": str(self.paths.root),
            "default_raw_dir": str(self.paths.raw),
            "ready": not missing,
            "missing_files": missing,
            "message": message,
            "running": self.running,
            "log": log,
            "prediction_path": str(self.prediction_path) if self.prediction_path else None,
        }

    def start(self, payload: dict[str, Any]) -> tuple[bool, str]:
        raw_value = payload.get("raw_dir")
        if not isinstance(raw_value, str) or not raw_value.strip():
            return False, "Choose the folder containing the five CSV files."
        raw_dir = Path(raw_value.strip()).expanduser()
        if not raw_dir.is_absolute():
            raw_dir = self.paths.root / raw_dir
        raw_dir = raw_dir.resolve()
        missing = [name for name in REQUIRED_INPUTS if not (raw_dir / name).is_file()]
        if missing:
            return False, "Dataset folder is missing: " + ", ".join(missing)
        try:
            rounds = int(payload.get("rounds", 1000))
            prediction_limit = int(payload.get("prediction_limit", 1000))
        except (TypeError, ValueError):
            return False, "Rounds and prediction rows must be whole numbers."
        if not 1 <= rounds <= 10_000:
            return False, "Training rounds must be between 1 and 10,000."
        if prediction_limit < 0:
            return False, "Prediction rows must be zero or greater."
        if not self.lock.acquire(blocking=False):
            return False, "A pipeline run is already active."
        self.running = True
        self.prediction_path = None
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = self.log_path.open("w", encoding="utf-8")
        except OSError as exc:
            self.running = False
            self.lock.release()
            return False, f"Cannot create the run log: {exc}"

        command = [
            sys.executable,
            "-m",
            "fraud_detection_ml_service.cli",
            "--service-root",
            str(self.paths.root),
            "pipeline",
            "--raw-dir",
            str(raw_dir),
            "--rounds",
            str(rounds),
            "--prediction-limit",
            str(prediction_limit),
        ]
        worker = threading.Thread(
            target=self._run,
            args=(command, log_handle, prediction_limit),
            name="fraud-ml-pipeline",
            daemon=True,
        )
        worker.start()
        return True, "Pipeline started."

    def _run(
        self,
        command: list[str],
        log_handle: Any,
        prediction_limit: int,
    ) -> None:
        try:
            log_handle.write("$ " + subprocess.list2cmdline(command) + "\n\n")
            log_handle.flush()
            self.process = subprocess.Popen(
                command,
                cwd=self.paths.root,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                },
            )
            exit_code = self.process.wait()
            log_handle.write(
                f"\nPipeline {'completed successfully' if exit_code == 0 else f'failed (exit code {exit_code})'}.\n"
            )
            if exit_code == 0:
                self.prediction_path = self.paths.predictions / "latest pipeline output (see run log)"
                candidates = sorted(
                    self.paths.predictions.glob("*_test_scores.csv"),
                    key=lambda item: item.stat().st_mtime,
                    reverse=True,
                )
                if candidates:
                    self.prediction_path = candidates[0]
        except OSError as exc:
            log_handle.write(f"\nCould not start pipeline: {exc}\n")
        finally:
            log_handle.close()
            self.process = None
            self.running = False
            self.lock.release()


class DashboardHandler(BaseHTTPRequestHandler):
    state: DashboardState

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            raw_directory = parse_qs(urlparse(self.path).query).get("raw_dir", [None])[0]
            self._json(200, self.state.status(raw_directory))
            return
        self._json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run":
            self._json(404, {"error": "Not found."})
            return
        origin = self.headers.get("Origin")
        if origin and origin not in (
            f"http://127.0.0.1:{self.server.server_port}",
            f"http://localhost:{self.server.server_port}",
        ):
            self._json(403, {"error": "Cross-origin requests are not accepted."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16_384:
                raise ValueError("Request body is empty or too large.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request must be a JSON object.")
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})
            return
        started, message = self.state.start(payload)
        self._json(202 if started else 400, {"started": started, "message": message})

    def _json(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string: str, *args: Any) -> None:
        print(f"[{datetime.now(timezone.utc).isoformat()}] {format_string % args}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Start the local RiskWeave fraud ML dashboard."
    )
    parser.add_argument(
        "--service-root",
        type=Path,
        default=default_service_root(),
        help="Service directory containing data/.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address; keep loopback for local use.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65_535:
        parser.error("port must be between 1 and 65535")
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("the dashboard only accepts loopback host addresses")
    paths = ServicePaths(args.service_root)
    handler = type("BoundDashboardHandler", (DashboardHandler,), {"state": DashboardState(paths)})
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"RiskWeave dashboard: http://{args.host}:{args.port}")
    print(f"Service directory: {paths.root}")
    print("Press Ctrl+C to stop the dashboard.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
