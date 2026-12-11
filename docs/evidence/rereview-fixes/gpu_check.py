"""The external re-review's GPU check (docs/evidence/rereview-fixes): the first start with
the performance pack alone, through the real server and its model manager, on HTTP.

usage:
  gpu_check.py first SCRATCH PORT     an empty models directory: install the performance
                                      pack, Triton's check and Measure from the manager (a
                                      fresh profile), then two 1024² performance images,
                                      each plan against its measured figures
  gpu_check.py inject SCRATCH PORT [--keep]
                                      the same server with ConvRot's compile failing
                                      (injected): the message when no other transformer is
                                      installed; --keep leaves the server running
  gpu_check.py measure SCRATCH        tools/calibrate.py by hand on the same directory, no
                                      --disk-dir, ConvRot's compile failing (findings 5 and 6
                                      on the GPU), into SCRATCH/profile-probe-fails.json
  gpu_check.py serve [--inject] ARGS  (internal) ``python -m zimage_consumer serve ARGS``
  gpu_check.py calibrate [--inject] ARGS  (internal) ``tools/calibrate.py ARGS``

SCRATCH holds models/, profile.json and outputs/; nothing else is written. One JSON object
per line on stdout. Paths are printed as SCRATCH and REPO, the user's name as ``user``."""

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
PROMPT = json.loads((REPO / "benchmarks" / "corpus.json").read_text(encoding="utf-8"))["prompts"]["hanfu"]
SCRUB = []


def scrub(value):
    text = json.dumps(value)
    for real, shown in SCRUB:
        text = text.replace(json.dumps(real)[1:-1], shown)
    return json.loads(text)


def say(**fields):
    print(json.dumps(scrub({"t": time.strftime("%H:%M:%S"), **fields})), flush=True)


def inject_compile_failure():
    """ConvRot's block fails to compile: inductor's compile_fx (which ``CompiledBlocks``'s
    backend calls, and calibrate.py's probe through it) raises."""
    import torch._inductor.compile_fx as compile_fx

    def failing(*args, **kwargs):
        raise RuntimeError("inductor: ConvRot's block failed to compile (injected)")

    compile_fx.compile_fx = failing


# ---- the server, on HTTP -----------------------------------------------------------------------


class Server:
    def __init__(self, scratch, port, inject=False):
        self.scratch, self.port = Path(scratch), port
        command = [sys.executable, str(Path(__file__).resolve()), "serve", *(["--inject"] if inject else []),
                   "--snapshot", str(self.scratch / "models" / "Z-Image-Turbo"),
                   "--machine", str(self.scratch / "profile.json"), "--out", str(self.scratch / "outputs"),
                   "--port", str(port)]
        self.log = open(self.scratch / f"server-{'inject' if inject else 'first'}.log", "a", encoding="utf-8")
        self.process = subprocess.Popen(command, cwd=REPO, stdout=self.log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONUNBUFFERED": "1"})
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            try:
                self.get("/api/info")
                return
            except OSError:
                if self.process.poll() is not None:
                    raise SystemExit(f"the server stopped: exit {self.process.returncode}")
                time.sleep(1)
        raise SystemExit("the server did not answer")

    def call(self, method, path, body=None, timeout=120):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request(method, path, json.dumps(body) if body is not None else None,
                               {"Content-Type": "application/json"} if body is not None else {})
            response = connection.getresponse()
            return response.status, json.loads(response.read() or b"null")
        finally:
            connection.close()

    def get(self, path):
        return self.call("GET", path)[1]

    def post(self, path, body):
        return self.call("POST", path, body)

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()

    # tasks of the model manager

    def task(self, path, body, timeout=3 * 3600):
        status, answer = self.post(path, body)
        if status != 200:
            say(step=path, status=status, answer=answer)
            raise SystemExit(f"{path}: {status} {answer}")
        task_id, started, last = answer["task"], time.monotonic(), None
        while time.monotonic() - started < timeout:
            state = self.get("/api/models")
            tasks = [state.get("current")] + list(state.get("recent") or [])
            found = next((t for t in tasks if t and t["id"] == task_id), None)
            if found and found["status"] not in ("queued", "running"):
                return found, state
            if found and (found["phase"], found.get("component")) != last:
                last = (found["phase"], found.get("component"))
                say(step=path, phase=found["phase"], component=found.get("component"),
                    done_GB=round((found.get("done_bytes") or 0) / 1e9, 2),
                    total_GB=round((found.get("total_bytes") or 0) / 1e9, 2))
            time.sleep(5)
        raise SystemExit(f"{path}: not done in {timeout} s")

    # images, through the page's event stream

    def image(self, request, timeout=3600):
        status, answer = self.post("/api/generate", request)
        if status != 200:
            return {"status": status, "answer": answer}
        job_id = answer["job"]
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        connection.request("GET", "/api/events")
        response = connection.getresponse()
        phases, started = [], time.monotonic()
        try:
            while time.monotonic() - started < timeout:
                line = response.fp.readline()
                if not line:
                    break
                if not line.startswith(b"data: "):
                    continue
                state = json.loads(line[6:])
                current = state.get("current")
                if current and current["id"] == job_id and (not phases or phases[-1] != current["phase"]):
                    phases.append(current["phase"])
                done = next((j for j in state.get("recent") or [] if j["id"] == job_id), None)
                if done is not None:
                    return {**done, "phases": phases}
        finally:
            connection.close()
        raise SystemExit("the image did not finish")


def plan_view(answer):
    """What a plan predicts, beside what an image measures."""
    if not answer.get("ok"):
        return {"ok": False, "reason": answer.get("reason"), "needs": answer.get("needs")}
    return {"ok": True, "profile": answer["profile"], "total_s": answer["total"], "range_s": answer["range"],
            "seconds": answer["seconds"], "memory": answer["memory"], "bound": answer["bound"],
            "minimum": answer.get("minimum")}


def result_view(job, outputs):
    """A finished job: the page's view, and the measured figures from its PNG's own text
    chunk (the page shows a checked subset of it, without the memory)."""
    from zimage_consumer.engine import read_metadata
    result = job.get("result") or {}
    metadata = result.get("metadata") or {}
    if result.get("file"):
        metadata = read_metadata(Path(outputs) / result["file"]) or metadata
    plan = job.get("plan") or {}
    return {"status": job["status"], "error": job.get("error"), "phases": job.get("phases"),
            "elapsed_s": job.get("elapsed"),
            "profile": metadata.get("profile"), "pixels": (metadata.get("pixels_sha256") or "")[:16],
            "seconds": metadata.get("seconds"), "predicted_s": metadata.get("predicted_seconds"),
            "memory": metadata.get("memory"), "convrot_fallback": plan.get("convrot_fallback")}


def request(seed, vram=5.5, ram=8.0):
    return {"prompt": PROMPT, "width": 1024, "height": 1024, "seed": seed, "vram_gib": vram, "ram_gib": ram,
            "mode": "performance"}


def models_view(state):
    components = {c["id"]: {"state": c["state"], "disk_GB": round(c["disk_bytes"] / 1e9, 2)}
                  for c in state.get("components", []) if c["state"] != "missing"}
    packs = {name: {k: pack.get(k) for k in ("ready", "restart", "convrot_failed", "plan")}
             for name, pack in (state.get("packs") or {}).items()}
    return {"installed": components, "packs": packs, "triton": state.get("triton"), "profile": state.get("profile"),
            "engine": state.get("engine")}


def wait_engine(server, timeout=900):
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        info = server.get("/api/info")
        if not info["setup"]:
            return info, round(time.monotonic() - started, 1)
        if info.get("error"):
            say(step="engine", error=info["error"])
        time.sleep(3)
    raise SystemExit("the engine was not built")


def first(scratch, port):
    scratch = Path(scratch)
    (scratch / "models").mkdir(parents=True, exist_ok=True)
    assert not any((scratch / "models").iterdir()) and not (scratch / "profile.json").exists(), "not a fresh start"
    server = Server(scratch, port)
    try:
        info = server.get("/api/info")
        state = server.get("/api/models")
        say(step="start", setup=info["setup"], modes=info.get("modes"),
            performance_pack=state["packs"]["performance"].get("plan"),
            plan=plan_view(server.post("/api/plan", request(42))[1]))
        for path, body in (("/api/models/install", {"target": "pack:performance"}), ("/api/models/triton", {}),
                           ("/api/models/calibrate", {})):
            task, state = server.task(path, body)
            say(step=path, status=task["status"], error=task["error"], elapsed_s=task["elapsed"],
                total_GB=round((task.get("total_bytes") or 0) / 1e9, 2), log=task["log"])
            if task["status"] != "done":
                raise SystemExit(f"{path} failed")
        say(step="installed", **models_view(state))
        profile = json.loads((scratch / "profile.json").read_text(encoding="utf-8"))
        measured = profile.get("measured", {})
        say(step="profile", disk_weights=measured.get("disk_weights"), disk_GBps=round(profile["disk_Bps"] / 1e9, 2),
            convrot_measured=measured.get("convrot"), convrot_error=measured.get("convrot_error"),
            convrot_block_a=profile.get("convrot_block_a"), compile_s=profile.get("compile_s"),
            compile_cached_s=profile.get("compile_cached_s"), context_MiB=profile["context_bytes"] // 2**20)
        info, waited = wait_engine(server)
        say(step="engine", setup=info["setup"], waited_s=waited, modes=info.get("modes"),
            convrot_available=info.get("convrot_available"), defaults=info.get("defaults"))
        for seed in (42, 7):
            plan = plan_view(server.post("/api/plan", request(seed))[1])
            say(step="plan", seed=seed, **plan)
            say(step="image", seed=seed, **result_view(server.image(request(seed)), scratch / "outputs"))
        say(step="models after", **models_view(server.get("/api/models")))
    finally:
        server.stop()


def inject(scratch, port, keep=False):
    scratch = Path(scratch)
    server = Server(scratch, port, inject=True)
    try:
        info, waited = wait_engine(server)
        say(step="engine (compile failing)", waited_s=waited, convrot_available=info.get("convrot_available"),
            modes=info.get("modes"))
        say(step="plan", **plan_view(server.post("/api/plan", request(42))[1]))
        say(step="image", **result_view(server.image(request(42)), scratch / "outputs"))
        say(step="plan after", **plan_view(server.post("/api/plan", request(42))[1]))
        info = server.get("/api/info")
        say(step="info after", modes=info.get("modes"), convrot_available=info.get("convrot_available"))
        say(step="models after", **models_view(server.get("/api/models")))
        if keep:
            say(step="kept", port=port, pid=server.process.pid)
            return
    except BaseException:
        server.stop()
        raise
    server.stop()


def measure(scratch):
    scratch = Path(scratch)
    profile = scratch / "profile-probe-fails.json"
    command = [sys.executable, str(Path(__file__).resolve()), "calibrate", "--inject",
               str(scratch / "models" / "Z-Image-Turbo"), str(profile)]
    started = time.monotonic()
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    lines = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
    saved = json.loads(profile.read_text(encoding="utf-8")) if profile.exists() else None
    measured = (saved or {}).get("measured", {})
    say(step="calibrate.py by hand, no --disk-dir, ConvRot's compile failing", exit=done.returncode,
        seconds=round(time.monotonic() - started, 1), output=lines[-14:], profile_written=saved is not None,
        disk_weights=measured.get("disk_weights"), convrot_error=measured.get("convrot_error"),
        convrot_block_a=(saved or {}).get("convrot_block_a"), compile_s=(saved or {}).get("compile_s"),
        disk_GBps=round(saved["disk_Bps"] / 1e9, 2) if saved else None)


def main():
    action, args = sys.argv[1], sys.argv[2:]
    if action in ("serve", "calibrate"):
        if args and args[0] == "--inject":
            inject_compile_failure()
            args = args[1:]
        if action == "serve":
            from zimage_consumer.__main__ import main as run
            run(["serve", *args])
        else:
            import importlib.util
            spec = importlib.util.spec_from_file_location("calibrate", REPO / "tools" / "calibrate.py")
            calibrate = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(calibrate)
            sys.argv = ["calibrate.py", *args]
            calibrate.main()
        return
    scratch = Path(args[0]).resolve()
    SCRUB.extend([(str(scratch), "SCRATCH"), (scratch.as_posix(), "SCRATCH"), (str(REPO), "REPO"),
                  (REPO.as_posix(), "REPO"), (os.environ.get("USERNAME") or os.environ.get("USER") or "\0", "user")])
    if action == "first":
        first(scratch, int(args[1]))
    elif action == "inject":
        inject(scratch, int(args[1]), keep="--keep" in args)
    elif action == "measure":
        measure(scratch)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
