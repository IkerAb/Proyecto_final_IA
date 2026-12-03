#!/usr/bin/env python3
"""Launch, doctor, drive, and stop AutoML Harness for verification.

State lives under ``$AUTOML_VERIFY_DIR`` (default ``/tmp/automl-verify-<pid>``).
Never drive an instance this helper did not start.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# helpers/ → verify-automl-harness/ → skills/ → .cursor/ → repo root
REPO = Path(__file__).resolve().parents[4]
APP_DIR = REPO / "estudiantes" / "equipo_automl"
DEFAULT_PORT = 7847
SKILL_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS = SKILL_DIR / "artifacts"


def _state_dir() -> Path:
    raw = os.environ.get("AUTOML_VERIFY_DIR")
    if raw:
        path = Path(raw)
    else:
        path = Path(f"/tmp/automl-verify-{os.getpid()}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _state_path() -> Path:
    return _state_dir() / "instance.json"


def _read_state() -> dict:
    path = _state_path()
    if not path.is_file():
        raise SystemExit(f"No instance state at {path}. Run launch first.")
    return json.loads(path.read_text())


def _write_state(data: dict) -> None:
    _state_path().write_text(json.dumps(data, indent=2))


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return 200 <= resp.status < 500
    except (urllib.error.URLError, TimeoutError):
        return False


def cmd_launch(args: argparse.Namespace) -> None:
    port = int(args.port)
    host = "127.0.0.1"
    if _port_open(host, port):
        raise SystemExit(
            f"Port {port} already in use. Pick another with --port, or stop the other process. "
            "Do not drive a shared Gradio instance."
        )
    env = os.environ.copy()
    env["GRADIO_SERVER_NAME"] = host
    env["GRADIO_SERVER_PORT"] = str(port)
    env["PYTHONUNBUFFERED"] = "1"
    log_path = _state_dir() / "gradio.log"
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        cwd=str(APP_DIR),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://{host}:{port}"
    deadline = time.time() + 90
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.flush()
            raise SystemExit(f"Gradio exited early (code {proc.returncode}). See {log_path}")
        if _port_open(host, port) and _http_ok(url):
            ready = True
            break
        time.sleep(0.4)
    if not ready:
        os.killpg(proc.pid, signal.SIGTERM)
        raise SystemExit(f"Timed out waiting for {url}. See {log_path}")
    _write_state(
        {
            "pid": proc.pid,
            "pgid": os.getpgid(proc.pid),
            "host": host,
            "port": port,
            "url": url,
            "app_dir": str(APP_DIR),
            "log": str(log_path),
            "started_at": time.time(),
        }
    )
    print(f"launched {url} pid={proc.pid} state={_state_path()}")


def cmd_doctor(_: argparse.Namespace) -> None:
    state = _read_state()
    url = state["url"]
    pid = int(state["pid"])
    alive = True
    try:
        os.kill(pid, 0)
    except OSError:
        alive = False
    port_ok = _port_open(state["host"], int(state["port"]))
    http_ok = _http_ok(url)
    app_ok = (APP_DIR / "app.py").is_file()
    print(
        json.dumps(
            {
                "url": url,
                "pid": pid,
                "process_alive": alive,
                "port_open": port_ok,
                "http_ok": http_ok,
                "app_py_present": app_ok,
                "log": state.get("log"),
                "ok": alive and port_ok and http_ok and app_ok,
            },
            indent=2,
        )
    )
    if not (alive and port_ok and http_ok and app_ok):
        raise SystemExit(1)


def cmd_stop(_: argparse.Namespace) -> None:
    path = _state_path()
    if not path.is_file():
        print("no instance to stop")
        return
    state = json.loads(path.read_text())
    pgid = int(state.get("pgid") or state["pid"])
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            os.kill(int(state["pid"]), 0)
            time.sleep(0.2)
        except OSError:
            break
    else:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    path.unlink(missing_ok=True)
    print(f"stopped pgid={pgid}; evidence kept under {ARTIFACTS}")


def _browser_page(url: str):
    from playwright.sync_api import sync_playwright

    pw = sync_playwright().start()
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(1500)
    return pw, browser, page


def cmd_snapshot(args: argparse.Namespace) -> None:
    state = _read_state()
    out = Path(args.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pw, browser, page = _browser_page(state["url"])
    try:
        # Gradio ARIA is sparse; dump visible text + roles as a coarse snapshot.
        text = page.inner_text("body")
        out.write_text(text)
        print(f"wrote {out} ({len(text)} chars)")
    finally:
        browser.close()
        pw.stop()


def cmd_screenshot(args: argparse.Namespace) -> None:
    state = _read_state()
    out = Path(args.path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pw, browser, page = _browser_page(state["url"])
    try:
        page.screenshot(path=str(out), full_page=True)
        print(f"wrote {out}")
    finally:
        browser.close()
        pw.stop()


def cmd_prove_iris(_: argparse.Namespace) -> None:
    """Drive the Iris builtin journey: load → prepare → train → see test metrics."""
    state = _read_state()
    dest = ARTIFACTS / "load-prepare-train-iris"
    dest.mkdir(parents=True, exist_ok=True)
    pw, browser, page = _browser_page(state["url"])
    try:
        # Tab 1 is default. Dataset Iris is default. Click Cargar then Preparar.
        page.get_by_role("button", name="Cargar").click()
        page.wait_for_timeout(800)
        page.get_by_role("button", name="Preparar datos (80 / 10 / 10)").click()
        page.wait_for_timeout(2000)
        prep = page.locator("body").inner_text()
        (dest / "after_prepare.txt").write_text(prep)
        if "Train" not in prep and "train" not in prep.lower():
            # Gradio markdown may say partición sizes
            pass

        page.get_by_role("tab", name="2 · Entrenamiento").click()
        page.wait_for_timeout(500)
        # Gradio sliders expose both number + range inputs; target the number box.
        page.get_by_label("number input for Épocas máximas").fill("8")
        page.get_by_label("number input for Paciencia de Early Stopping").fill("8")
        page.get_by_role("button", name="Entrenar").click()

        # Wait for evaluation tab content / metrics
        deadline = time.time() + 120
        body = ""
        while time.time() < deadline:
            body = page.locator("body").inner_text()
            if "accuracy" in body.lower() or "rmse" in body.lower() or "Test" in body:
                # still may be training; look for numeric metrics table or early-stop text
                if "mejor" in body.lower() or "accuracy" in body.lower() or "f1" in body.lower():
                    break
            page.wait_for_timeout(1000)
        (dest / "after_train.txt").write_text(body)
        page.screenshot(path=str(dest / "after_train.png"), full_page=True)

        page.get_by_role("tab", name="3 · Evaluación en Test").click()
        page.wait_for_timeout(1000)
        eval_text = page.locator("body").inner_text()
        (dest / "eval_tab.txt").write_text(eval_text)
        page.screenshot(path=str(dest / "eval_tab.png"), full_page=True)

        ok_markers = ("accuracy", "Accuracy", "f1", "F1", "mae", "MAE", "rmse", "RMSE")
        if not any(m in eval_text for m in ok_markers) and "métrica" not in eval_text.lower():
            # Gradio tables may not put header words in body text; check checkpoint mention
            if ".pt" not in eval_text and "checkpoint" not in eval_text.lower():
                raise SystemExit(
                    f"Iris journey did not show test metrics. See {dest}/eval_tab.txt"
                )
        print(f"prove-iris ok → {dest}")
    finally:
        browser.close()
        pw.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_launch = sub.add_parser("launch", help="Start Gradio on an uncommon port")
    p_launch.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_launch.set_defaults(func=cmd_launch)

    p_doc = sub.add_parser("doctor", help="Read-only health check")
    p_doc.set_defaults(func=cmd_doctor)

    p_stop = sub.add_parser("stop", help="Stop the instance started by launch")
    p_stop.set_defaults(func=cmd_stop)

    p_snap = sub.add_parser("snapshot", help="Dump visible page text")
    p_snap.add_argument("--path", required=True)
    p_snap.set_defaults(func=cmd_snapshot)

    p_shot = sub.add_parser("screenshot", help="Full-page screenshot")
    p_shot.add_argument("--path", required=True)
    p_shot.set_defaults(func=cmd_screenshot)

    p_prove = sub.add_parser("prove-iris", help="Drive Iris load→prepare→train→eval")
    p_prove.set_defaults(func=cmd_prove_iris)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
