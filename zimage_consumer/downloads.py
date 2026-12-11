"""The download manager: installs the registry's components from a server thread (docs/models.md).

One task runs at a time, in the order asked for: installing components (their
requirements first), verifying one, installing Triton, measuring this computer. The
page polls ``Manager.state()``; ``cancel`` stops the running task between two chunks
of a download or by stopping its subprocess.

Files on disk:
- every partial file is in this manager's own staging area, ``.zic-staging/<component>``
  inside the models directory, marked as its own; a download resumes from what is
  there (an HTTP range request), hashing the bytes already held first;
- a file reaches its final place (``os.replace``, same disk) only after its size and
  digest were checked; the file that completes a component (its index, or the marker
  of the tool that made it) is written last, so ``Registry.available`` never sees a
  component half installed;
- a file whose digest differs is removed, and only that partial file: nothing is ever
  removed outside the models directory, nor inside it outside the staging area,
  except a file this manager just wrote whose check failed;
- an installed file that Verify finds wrong is moved into the staging area
  (``.zic-staging/<component>/damaged/``) and the component recorded as damaged: it
  is no longer available, the planner stops using it, and Install repairs it,
  downloading or making again only what is missing;
- one process at a time installs a component: a lock file per component in the
  staging area (another server, or ``python -m zimage_consumer models install``,
  is refused until it is done);
- the staging directories of available components are removed at start and after
  every task (a server closed between an import and its clean-up left 6.2 GB);
- when a task is asked for, the disk must hold everything it and the tasks queued
  before it will write (less what partial files already hold) and ``models.KEEP_FREE``
  more, or the task is refused; the check runs again when it starts.

Once Triton is checked, ConvRot's compiled blocks are compiled (``precompile``, in a
subprocess, after the measure): the user's first image then loads the graph from the
inductor's cache instead of compiling it. The same task runs alone from the page or the
command line, after a failure or a cancel, or when PyTorch or Triton changed.

The conversions, the bf16 cast, the ConvRot import, the Triton test, the measure and the
compile do not run beside an image: the server sets ``Manager.exclusive`` (``App.exclusive``). The
RAM-heavy steps (conversions, cast, import) and the GPU ones also drop the engine's
runtime first: its pinned RAM cache cannot be paged out. The bf16 cast runs in a process
of its own (tools/cast_bf16.py), one tensor at a time, so that Cancel stops it at once.

Sources: Hugging Face repositories over plain HTTPS (``HF_ENDPOINT`` or
https://huggingface.co), and the conversion tools of ``tools/`` run as subprocesses.
"""

from collections import deque
import contextlib
from http.client import HTTPException
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from . import models, triton_setup
from .models import GB, STAGING, Registry, component, source_of

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
MARKER = ".z-image-consumer-staging"
CHUNK = 1 << 20
USER_AGENT = "z-image-consumer"


class Refused(Exception):
    """A task that cannot start (nothing written)."""


class NothingToDo(Refused):
    """An install asked for whose every component is installed already: not a failure, a
    result with no task (``models install`` goes on to the compile's readiness as after
    one that ran; the page answers it as any refusal)."""


class VerifyError(Exception):
    """A file whose size or digest is not the expected one (its partial file removed)."""


class Cancelled(Exception):
    """The user stopped the task; partial downloads are kept, to resume."""


class Task:
    ids = itertools.count(1)

    def __init__(self, kind, target, components=()):
        self.id = next(self.ids)
        self.kind = kind  # install, verify, triton, calibrate, compile
        self.target = target
        self.components = list(components)
        self.status = "queued"  # running, done, failed, cancelled
        self.component = None  # the one being worked on
        self.phase = None  # download, verify, convert, import, install, test
        self.file = None
        self.done_bytes = 0  # bytes downloaded or hashed in this task
        self.total_bytes = 0
        self.file_done = self.file_total = 0
        self.started = self.finished = None
        self.error = None
        self.estimate_s = None  # the compile's: its plan's seconds, once known
        self.compile_started = None  # when its compile phase began
        self.note = None  # what the page says of a task that ended well but not fully (a compile failed)
        self.checked = set()  # files whose bytes this task hashed (downloaded, cast, recorded)
        self.digests = {}  # path: SHA-256 of a file made here, hashed and checked in this task
        self.log = deque(maxlen=40)
        self.cancel = threading.Event()
        self._rate = deque(maxlen=20)  # (time, bytes received)
        self._received = 0

    def add(self, count, received=True):
        """``count`` bytes done. ``received=False``: bytes already on the disk (a partial
        file hashed before its download resumes): they count toward the progress, not
        toward the speed, so the time left is not taken from the speed of a hash."""
        self.done_bytes += count
        self.file_done += count
        if not received:
            return
        self._received += count
        now = time.monotonic()
        if not self._rate or now - self._rate[-1][0] >= 0.25:
            self._rate.append((now, self._received))

    def speed(self):
        if len(self._rate) < 2:
            return None
        (t0, b0), (t1, b1) = self._rate[0], self._rate[-1]
        return (b1 - b0) / (t1 - t0) if t1 > t0 else None

    def check(self):
        if self.cancel.is_set():
            raise Cancelled()

    def state(self):
        # A speed only while bytes come in (or a verify task hashes them): during a cast or
        # an import the last download's speed would give a time left that means nothing.
        counting = self.phase == "download" or (self.kind == "verify" and self.phase == "verify")
        speed = self.speed() if counting else None
        left = self.total_bytes - self.done_bytes
        return {"id": self.id, "kind": self.kind, "target": self.target, "components": self.components,
                "status": self.status, "component": self.component, "phase": self.phase, "file": self.file,
                "done_bytes": self.done_bytes, "total_bytes": self.total_bytes, "file_done": self.file_done,
                "file_total": self.file_total, "speed_Bps": round(speed) if speed else None,
                "eta_s": round(left / speed) if speed and left > 0 else None, "error": self.error,
                "estimate_s": self.estimate_s, "note": self.note,
                "compile_elapsed": (round((self.finished or time.monotonic()) - self.compile_started, 1)
                                    if self.compile_started else None),
                "log": list(self.log)[-8:],
                "elapsed": round((self.finished or time.monotonic()) - self.started, 1) if self.started else None}


class Manager:
    """Tasks on the models directory, one at a time on a worker thread."""

    def __init__(self, models_dir="models", endpoint=None, python=None, on_change=None, keep_free=models.KEEP_FREE,
                 timeout=60, retries=3, profile="profile.json"):
        # Absolute: the tools run with the repository as their working directory.
        self.registry = Registry(Path(models_dir).resolve())
        self.endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
        self.python = python or sys.executable
        self.on_change = on_change
        self.keep_free = keep_free
        self.timeout = timeout
        self.retries = retries
        self.profile = Path(profile).resolve()
        self.queue = deque()
        self.current = None
        self.recent = deque(maxlen=10)
        self.lock = threading.Condition()
        self.version = 0
        self._worker = None
        self.closed = False  # shutdown(): no task asked for any more
        self._summary = None  # the registry's summary: read again after every component, and when idle
        self._summary_at = 0.0
        self.triton_seconds = triton_setup.TEST_SECONDS
        # Set by the server (App.exclusive): a context manager that waits until no image is
        # being made and keeps new ones waiting meanwhile (drop=True: the engine's runtime
        # dropped too, its GPU memory and its pinned RAM cache). The conversions, the cast,
        # the import, the Triton test and the measure run inside it.
        self.exclusive = None
        try:
            self.clean_staging()
        except OSError:
            pass

    # ---- state ----

    def changed(self):
        with self.lock:
            self.version += 1
            self.lock.notify_all()
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                pass

    def summary(self, fresh=False, max_age=5.0):
        """The registry's summary. Read again when asked, or when no task runs and it is
        older than ``max_age`` (files may change outside the manager); reading it reads
        safetensors headers, not files."""
        stale = self.current is None and time.monotonic() - self._summary_at > max_age
        if fresh or stale or self._summary is None:
            self._summary = self.registry.summary()
            self._summary_at = time.monotonic()
        return self._summary

    def state(self):
        with self.lock:
            tasks = {"current": self.current.state() if self.current else None,
                     "queue": [t.state() for t in self.queue], "recent": [t.state() for t in self.recent]}
        return {**self.summary(), **tasks, "version": self.version,
                "triton": triton_setup.state(self.registry.records().get("triton")),
                "compile": self.compile_state(),
                "profile": self.profile.is_file(), "free_bytes": self.free_bytes()}

    def compile_state(self):
        """ConvRot's compiled blocks on this computer: ``compiled``, ``stale`` (PyTorch,
        Triton, the GPU or the inductor's cache changed since, or the last compile did not
        finish its check: ``precompile.state_reason``), ``missing``; ``reason`` says why it
        is not ``compiled``; ``ready`` and ``blockers``: ``compile_blockers``; ``needed``
        when it is ready and not compiled (the Models panel's Compile now, the scheduler);
        ``error`` of the last compile that failed."""
        from . import precompile
        state, reason = precompile.state_reason(self.compile_dir)
        blockers = self.compile_blockers()
        record = self.registry.records().get("compile") or {}
        return {"state": state, "reason": reason, "needed": not blockers and state != "compiled",
                "ready": not blockers, "blockers": blockers,
                "error": record.get("error") if state != "compiled" else None,
                "seconds": record.get("seconds") if state == "compiled" else None}

    @property
    def compile_dir(self):
        return self.registry.root / COMPILE_DIR

    def free_bytes(self):
        path = self.registry.root.resolve()
        while not path.exists() and path != path.parent:
            path = path.parent
        return shutil.disk_usage(path).free

    # ---- asking for tasks ----

    def install(self, target):
        """``target``: a component id or ``pack:exact`` / ``pack:performance``. Returns the
        task; raises ``Refused`` (nothing to do, not enough disk) or ValueError."""
        if not isinstance(target, str):
            raise ValueError("expected a component id or pack:NAME")
        if target.startswith("pack:"):
            name = target.removeprefix("pack:")
            if name not in models.PACKS:
                raise ValueError(f"unknown pack {name!r}")
            plan = self.registry.pack_plan(name)
        else:
            plan = self.registry.resolve([target])
        busy = self._pending_components()
        plan = [c for c in plan if c not in busy]
        if not plan:
            if busy:
                raise Refused("already being installed")
            raise NothingToDo("already installed")
        download = self.registry.plan_bytes(plan)[0]
        # The tasks before it write first: the disk must hold theirs and this one's.
        before = [c for c in self._pending_components(ordered=True) if not self.registry.available(c)]
        self._check_disk(plan, before)
        task = Task("install", target, plan)
        task.total_bytes = download
        return self._enqueue(task)

    def _check_disk(self, plan, before=(), reason=None, full=()):
        """Refused unless the disk holds what installing ``before`` then ``plan`` writes,
        less what their partial files hold, and ``keep_free`` more. ``reason``: why it is
        checked again, at the start of the message; ``full``: ids priced as a whole
        import (``Registry.install_bytes``)."""
        peak = self.registry.plan_bytes([*before, *plan], full=full)[2]
        free = self.free_bytes()
        if free < peak + self.keep_free:
            queued = f" after the {len(before)} component(s) already queued" if before else ""
            raise Refused(f"{reason + ': ' if reason else ''}{free / GB:.1f} GB free on the models' disk: installing "
                          f"{', '.join(plan)}{queued} needs {peak / GB:.1f} GB, and {self.keep_free / GB:.1f} GB "
                          "must stay free")

    def _check_disk_from(self, task, comp, reason=None, full=False):
        """The disk checked again, in the task, for ``comp`` as it is on the disk now and the
        components the task installs after it. ``full``: ``comp`` priced as a whole import."""
        later = task.components[task.components.index(comp.id) + 1:]
        self._check_disk([comp.id, *(c for c in later if not self.registry.available(c))], reason=reason,
                         full={comp.id} if full else ())

    def verify(self, id_):
        comp = component(id_)
        if not self.registry.available(comp.id):
            raise Refused(f"{comp.id} is not installed")
        task = Task("verify", comp.id, [comp.id])
        task.total_bytes = sum(self.registry.path(f).stat().st_size for f in comp.files
                               if not f.path.startswith(STAGING) and not f.git_blob)
        return self._enqueue(task)

    def install_triton(self):
        triton_setup.pin()  # ValueError: no pin for this PyTorch
        return self._enqueue(Task("triton", "triton"))

    def compile_blockers(self):
        """What the compile still needs, each said in a sentence: an empty list when it can
        run. Its image is a performance-mode image with ConvRot: ConvRot's transformer
        installed, Triton checked with this PyTorch, a text encoder the planner may use
        (without one the planner has no ConvRot inventory: ``budget.installed_inventories``)
        and this computer measured (the image is planned). The compile's one readiness:
        the scheduler, Compile now, the Models panel and the command line all ask it.
        Installing the text encoder last left the compile unscheduled, and the panel
        offered it (0.2.0's external review 6)."""
        try:
            convrot = self.registry.available("transformer-convrot")
        except ValueError:  # a registry without ConvRot (the tests' own components)
            return ["ConvRot's transformer is not one of this registry's components"]
        blockers = []
        if not convrot:
            blockers.append("ConvRot's transformer is not installed")
        if not self.registry.triton_ok():
            blockers.append("Triton is not checked with this PyTorch: install and check it first")
        if not self.registry.usable_kinds()["text"]:
            blockers.append("no text encoder is installed: the compile's image encodes a prompt")
        if not self.profile.is_file():
            blockers.append("this computer is not measured yet: the compile plans an image")
        return blockers

    def compile_ready(self):
        """Whether the compile can run (``compile_blockers`` names nothing)."""
        return not self.compile_blockers()

    def precompile(self):
        """Compile ConvRot's blocks for this GPU, PyTorch and Triton (``zimage_consumer.precompile``).
        A compile already queued or running is the task returned: one at a time, and the
        subprocess answers "already" when there is nothing to do. Refused with the first
        of ``compile_blockers``."""
        blockers = self.compile_blockers()
        if blockers:
            raise Refused(blockers[0])
        return self._enqueue(Task("compile", "transformer-convrot"), once=True)

    def _schedule_compile(self):
        """The compile queued, once, when it can run and the record does not say it is
        compiled here (``compile_state``'s ``needed``). Asked after every task but a
        compile's own (``_work``): whichever task brought the compile's last need queues
        it. Not after a compile that failed (``error``): the next task's end would try it
        again, a minute of the GPU each time, for a failure no install changes (the
        planner refusing ConvRot in the memory free, ...); the Models panel shows the error
        and offers Compile now. Returns the compile task, or None."""
        if self.closed:
            return None
        state = self.compile_state()
        if not state["needed"] or state["error"]:
            return None
        return self._enqueue(Task("compile", "transformer-convrot"), once=True)

    def calibrate(self):
        if "base" not in self.registry.installed():
            raise Refused("the base files are not installed")
        if self._calibration_weights() is None:
            raise Refused("no transformer installed: the measure reads one from the disk")
        return self._enqueue(Task("calibrate", str(self.profile)))

    def cancel(self, task_id=None):
        with self.lock:
            if self.current is not None and (task_id is None or self.current.id == task_id):
                self.current.cancel.set()
                return True
            for task in list(self.queue):
                if task_id is None or task.id == task_id:
                    self.queue.remove(task)
                    task.status = "cancelled"
                    self.recent.appendleft(task)
                    break
            else:
                return False
        self.changed()
        return True

    def _pending_components(self, ordered=False):
        """The components of the running and queued install tasks (in their order)."""
        with self.lock:
            tasks = ([self.current] if self.current else []) + list(self.queue)
        found = list(dict.fromkeys(c for t in tasks if t.kind == "install" for c in t.components))
        return found if ordered else set(found)

    def _enqueue(self, task, once=False):
        """``task`` queued. ``once``: a task of its kind already queued or running is
        returned instead."""
        with self.lock:
            if self.closed:
                raise Refused("the server is stopping")
            if once:
                for pending in ([self.current] if self.current else []) + list(self.queue):
                    if pending.kind == task.kind:
                        return pending
            self.queue.append(task)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, daemon=True, name="models")
                self._worker.start()
            self.lock.notify_all()
        self.changed()
        return task

    def shutdown(self, timeout=60):
        """Before the server exits: no new task, the queued ones cancelled, the running one
        stopped (its tool and every process it started: ``_run``) and its worker waited for,
        ``timeout`` seconds at most. A compile left running kept the GPU and wrote the
        shared cache after the server had exited (0.2.0's external review 5). Returns
        whether the worker has ended."""
        with self.lock:
            self.closed = True
            while self.queue:
                task = self.queue.popleft()
                task.status = "cancelled"
                self.recent.appendleft(task)
            if self.current is not None:
                self.current.cancel.set()
            worker = self._worker
            self.lock.notify_all()
        self.changed()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout)
            return not worker.is_alive()
        return True

    def wait(self, task, timeout=None):
        """Until ``task`` has finished (tests, the command line)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.lock:
            while task.status in ("queued", "running"):
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self.lock.wait(timeout=left if left is not None else 1.0)
        return True

    # ---- the worker ----

    def _work(self):
        while True:
            with self.lock:
                if not self.queue:
                    self._worker = None
                    return
                task = self.current = self.queue.popleft()
            task.status, task.started = "running", time.monotonic()
            self.changed()
            status, error_text = "done", None
            try:
                {"install": self._install_all, "verify": self._verify, "triton": self._triton,
                 "calibrate": self._calibrate, "compile": self._precompile}[task.kind](task)
            except (Cancelled, InterruptedError):
                status = "cancelled"
            except (Refused, VerifyError) as error:
                status, error_text = "failed", str(error)
            except Exception as error:  # the worker outlives any task
                status, error_text = "failed", f"{type(error).__name__}: {error}"
            try:
                self.clean_staging()
            except OSError as error:
                task.log.append(f"cleaning the staging area: {error}")
            try:
                self.summary(fresh=True)
            except Exception as error:  # the next state() reads it again
                self._summary = None
                task.log.append(f"reading the models' state: {type(error).__name__}: {error}")
            # The compile's readiness asked again after every task that ended, done, failed
            # or cancelled, whatever it installed, repaired or measured (a failed install
            # may have installed the compile's last need before its own failure), but a
            # compile's own: the task that brought the compile's last need queues it,
            # before it is seen finished. Only some tasks asked, and installing the text
            # encoder last left it unqueued (0.2.0's external reviews 5 and 6).
            if task.kind != "compile":
                try:
                    self._schedule_compile()
                except Exception as error:  # the Models panel still offers Compile now
                    task.log.append(f"the compile not queued: {type(error).__name__}: {error}")
            # The task ends in one step, under the lock: whoever sees it finished (wait(), the
            # page) also sees it among the recent tasks, with the models' state read again.
            with self.lock:
                task.status, task.finished, task.phase = status, time.monotonic(), None
                if error_text is not None:
                    task.error = error_text
                self.current = None
                self.recent.appendleft(task)
                self.lock.notify_all()
            self.changed()

    def _exclusive(self, task, drop=False):
        """Not beside an image; ``drop``: the engine's runtime dropped first (the GPU steps,
        and the RAM-heavy ones: the runtime's RAM cache is pinned, it cannot be paged out)."""
        if self.exclusive is None:
            return contextlib.nullcontext()
        return self.exclusive(task, drop)

    @contextlib.contextmanager
    def _lock(self, id_, wait=True):
        """One process at a time installs or repairs component ``id_``: a lock file in the
        staging area. Refused when another process holds it (``wait`` is for later: the
        lock is never waited for). Yields False instead of raising when ``wait`` is False."""
        staging = self.registry.root / STAGING
        staging.mkdir(parents=True, exist_ok=True)
        (staging / MARKER).touch()
        handle = open(staging / f"{id_}.lock", "a+b")
        try:
            held = _try_lock(handle)
            if not held and wait:
                raise Refused(f"{id_} is being installed by another z-image-consumer (another server, or "
                              "python -m zimage_consumer models): try again when it is done")
            try:
                yield held
            finally:
                if held:
                    _unlock(handle)
        finally:
            handle.close()

    def clean_staging(self):
        """Remove the staging directories of available components (a server closed after an
        import, before its clean-up, left Comfy-Org's 6.2 GB file there for good); not one
        another process is working on."""
        staging = self.registry.root / STAGING
        if not (staging / MARKER).exists():
            return
        with self.lock:
            busy = self._pending_components()
        for directory in staging.iterdir():
            if not directory.is_dir() or directory.name not in models.BY_ID or directory.name in busy:
                continue
            if not self.registry.available(directory.name):
                continue
            with self._lock(directory.name, wait=False) as held:
                if held:
                    self._remove_staging(component(directory.name))

    # ---- install ----

    def _install_all(self, task):
        left = [c for c in task.components if not self.registry.available(c)]
        if left:
            self._check_disk(left)  # files written since it was queued (other tasks, other programs)
        for id_ in task.components:
            task.check()
            if self.registry.available(id_):
                continue
            task.component = id_
            self.changed()
            with self._lock(id_):
                self._install(task, component(id_))
            self._summary = None  # read again at the next state()
            self.changed()

    def _install(self, task, comp):
        source = source_of(comp)
        local = self.registry.local_repair(comp) is not None  # a copy's own small files alone
        self._requirements(comp, self.registry.requires(comp))
        damaged = self.registry.damaged().get(comp.id)
        if damaged:  # a repair: the files Verify found wrong leave first, if still there
            self._quarantine(task, comp, damaged)
        if local and self._repair_local(task, comp):
            pass
        elif source.kind == "hub":
            if source.step == "cast_bf16":
                self._install_cast(task, comp, source)
            elif source.step == "import_comfy":
                # Priced as a local repair when it was asked for, perhaps: the import's
                # downloads and output need their room (re-review of 0.2.0, finding 3).
                self._check_disk_from(task, comp, reason=f"{comp.id}: the whole import runs", full=True)
                self._check_sources(task, comp, source.requires)
                self._install_import(task, comp, source)
            else:
                self._install_files(task, comp, source)
        elif source.kind == "convert":
            if local:  # priced as its config alone: the conversion needs its source and its room
                self._requirements(comp, source.requires)
                self._check_disk_from(task, comp, reason=f"{comp.id}: the whole conversion runs", full=True)
            self._check_sources(task, comp, source.requires)
            with self._exclusive(task, drop=True):  # a tool that holds GBs of weights in RAM
                task.phase = "convert"
                self._run(task, [self.python, str(TOOLS / source.tool), *self._arguments(source.args)])
        else:
            raise Refused(f"{comp.id}: no source")
        if not self.registry.complete(comp.id):
            raise VerifyError(f"{comp.id}: incomplete after its installation")
        made, stopped, now = {}, False, models._now()
        files = [f for f in comp.files if not f.path.startswith(STAGING)]
        for file in files:
            path = self.registry.path(file)
            digest = file.sha256 or task.digests.get(file.path)  # hashed earlier in this task
            if digest is None and not file.git_blob and not stopped:  # made here: its digest, for a later verify
                task.phase, task.file = "record", file.path
                task.file_done, task.file_total = 0, path.stat().st_size
                try:
                    digest = models.file_sha256(path, progress=lambda n: None, cancelled=task.cancel.is_set)
                    task.checked.add(file.path)
                except InterruptedError:  # installed all the same: recorded without the digests left
                    stopped = True
            made[file.path] = {"size": path.stat().st_size, "sha256": digest, "git_blob": file.git_blob,
                               **({"verified": now} if file.path in task.checked else {})}
        # Verified: only the files whose bytes this task checked. A file kept from before
        # (recorded as done in CONVERSION.json) was checked when it was put there, not now.
        everything = all(f.path in task.checked for f in files)
        self.registry.record(comp.id, installed=now, source=source.describe(), files=made, damaged=None,
                             verified=now if everything and not stopped else None)
        self._remove_staging(comp)
        if comp.id in ("base", "transformer-bf16", "text-encoder-bf16"):
            self._snapshot_complete()
        if stopped:
            raise Cancelled()

    def _requirements(self, comp, requires):
        missing = [r for r in requires if not self.registry.available(r)]
        if missing:
            raise Refused(f"{comp.id} needs {', '.join(missing)} first")

    def _check_sources(self, task, comp, ids, paths=None):
        """The installed files a conversion or an import reads (those of the components
        ``ids``; ``paths``: only these), hashed against their pinned digests before it runs.
        Their install checked them, but a byte may have changed in place since, at the same
        length, and the copy made from them would be recorded as made here and pass every
        Verify after (the third re-review of 0.2.0 found it for ConvRot's staged source).
        A file that differs is recorded as damaged and moved aside, as Verify does, and the
        task fails: Install repairs that component first."""
        for id_ in ids:
            required = component(id_)
            bad = {}
            for file in required.files:
                if file.path.startswith(STAGING) or not (file.sha256 or file.git_blob) or                         (paths is not None and file.path not in paths):
                    continue
                path = self.registry.path(file)
                if not path.is_file():
                    continue  # the requirement is available: what is not there is not read
                task.phase, task.file = "check", file.path
                task.file_done, task.file_total = 0, path.stat().st_size
                self.changed()

                def seen(count):
                    task.file_done += count

                if file.sha256:
                    actual = models.file_sha256(path, progress=seen, cancelled=task.cancel.is_set)
                    expected = file.sha256
                else:
                    actual, expected = models.git_blob_sha1(path), file.git_blob
                if actual != expected:
                    bad[file.path] = f"digest {actual[:12]}… differs from {expected[:12]}…"
            if bad:
                self.registry.record(required.id, damaged=bad, verified=None)
                with self._lock(required.id):
                    self._quarantine(task, required, bad)
                raise VerifyError("; ".join(f"{path}: {problem}" for path, problem in bad.items())
                                  + f". {required.id} is marked damaged and was not used for {comp.id}: "
                                  f"Install repairs it")

    def _arguments(self, args):
        return [a.format(snapshot=str(self.registry.snapshot), models=str(self.registry.root)) for a in args]

    def url(self, source, remote):
        return f"{self.endpoint}/{source.repo}/resolve/{quote(source.revision, safe='')}/{quote(remote)}"

    def _kept(self, task, comp, file):
        """Whether ``file``, in its final place at its size and recorded as done, is kept
        rather than made again. Its size is not enough: a file damaged in place keeps its
        length (a changed header left the component partial and Resume skipped it, review
        of 0.2.0, item 1). Its bytes are hashed against its pinned digest first; one that
        differs is moved aside as Verify moves a damaged file, and made again. A file with
        no pinned digest is kept unchecked (not called verified)."""
        final = self.registry.path(file)
        if not (final.is_file() and file.size is not None and final.stat().st_size == file.size
                and file.path in self._recorded_snapshot_files()):
            return False
        if not file.sha256 and not file.git_blob:
            return True
        task.phase, task.file = "check", file.path
        task.file_done, task.file_total = 0, file.size
        self.changed()

        def seen(count):
            task.file_done += count

        if file.sha256:
            actual, expected = models.file_sha256(final, progress=seen, cancelled=task.cancel.is_set), file.sha256
        else:
            actual, expected = models.git_blob_sha1(final), file.git_blob
        if actual == expected:
            task.checked.add(file.path)
            return True
        task.log.append(f"{file.path}: digest {actual[:12]}… differs from {expected[:12]}…: moved aside, made again")
        self._quarantine(task, comp, [file.path])
        return False

    def _to_make(self, task, comp, counted):
        """The files of ``comp`` to download (and cast) again: those not kept. Every file in
        place is hashed first (``_kept``), and one found damaged is moved aside; then the
        disk is checked again for what is actually to be made, before a byte is written.
        A damaged file costs nothing in the estimate made before the task: it was in place
        at its length and recorded as done (re-review of 0.2.0, finding 1: a Resume with
        exactly the reserve free downloaded the shard, and the cast of a bf16 shard needs
        its float32 source and its output together, 14.96 GB for the catalog's first)."""
        left = []
        for file in comp.download_files:
            if self._kept(task, comp, file):
                task.done_bytes += counted(file)  # its digest checked now (or none to check it against)
            else:
                left.append(file)
        if left:
            self._check_disk_from(task, comp, reason=f"{len(left)} file(s) of {comp.id} to make again")
        return left

    def _install_files(self, task, comp, source):
        """Files installed as they are downloaded (the index of a component last, as listed)."""
        for file in self._to_make(task, comp, lambda f: f.size):
            final = self.registry.path(file)
            part = self._part(comp, file)
            self._download(task, self.url(source, file.remote), part, file.size, file.remote_digest(), file.path)
            self._place(part, final, file.size)
            if file.remote_digest():  # its bytes checked against a known digest
                task.checked.add(file.path)
            self._snapshot_record(file, sha256=self._last_digest)

    def _install_cast(self, task, comp, source):
        """The float32 shards, one at a time: downloaded, checked, cast to bf16 with
        tools/fetch_weights.py's own conversion (in a process of its own, tools/cast_bf16.py:
        Cancel stops it, and its memory goes back to the system), the result checked against
        its pinned digest; the index rewritten for the bf16 shards last (as fetch_weights.py
        does)."""
        fetch = _fetch_weights()
        for file in self._to_make(task, comp, lambda f: f.remote_size):
            final = self.registry.path(file)
            part = self._part(comp, file)
            self._download(task, self.url(source, file.remote), part, file.remote_size, file.remote_digest(),
                           file.path)
            downloaded = self._last_digest
            task.phase, task.file = "convert", file.path
            self.changed()
            final.parent.mkdir(parents=True, exist_ok=True)
            written = final.with_name(final.name + ".zic-new")  # this manager's own output
            tensors = written.with_name(written.name + ".json")  # the cast's tensor records
            cast = {}
            try:
                if file.remote == models.TRANSFORMER_INDEX:
                    index = json.loads(part.read_text(encoding="utf-8"))
                    # The shards' tensors as recorded now (each shard's, once it is in place).
                    shapes = self._snapshot_manifest()["transformer_tensors"]
                    index.setdefault("metadata", {})["total_size"] = sum(
                        2 * _numel(t["shape"]) for t in shapes.values())
                    fetch.write_json_atomic(written, index, indent=2)
                else:
                    with self._exclusive(task, drop=True):  # GBs read and written: not beside an image
                        task.phase = "convert"
                        self._run(task, [self.python, str(TOOLS / "cast_bf16.py"), str(part), str(written),
                                         str(tensors)])
                    cast = json.loads(tensors.read_text(encoding="utf-8"))
                task.check()
                task.phase = "verify"
                actual = models.file_sha256(written, cancelled=task.cancel.is_set)
                if (file.sha256 and actual != file.sha256) or written.stat().st_size != file.size:
                    raise VerifyError(f"{file.path}: the bf16 cast gives {actual[:12]}… ({written.stat().st_size} "
                                      f"bytes), not the pinned {(file.sha256 or 'size')[:12]}… ({file.size} bytes); "
                                      "removed")
                os.replace(written, final)
                task.checked.add(file.path)
            finally:
                # Still there: the cast failed or was stopped. Its subprocess has exited by now
                # (``_run`` waits for it): its own temporaries go too, a shard's worth of GB
                # in the models directory (0.2.0's external review). The float32 download
                # stays in the staging area, for Resume.
                for leftover in (written, tensors, *(p.with_name(p.name + ".tmp") for p in (written, tensors))):
                    _unlink(leftover)
            self._remove_own(part)
            record = {"size": file.remote_size, "hub_sha256": file.remote_sha256,
                      "git_blob": file.remote_git_blob, "sha256": downloaded, "converted_sha256": actual,
                      "converted_size": file.size, "done": True}

            def merge(manifest, name=file.path.split("/", 1)[1], record=record, cast=cast):
                manifest["transformer_tensors"].update(cast)
                manifest["files"][name] = record

            self._update_manifest(merge)

    def _repair_local(self, task, comp):
        """A copy's own small files, when only they are to be written again
        (``Registry.local_repair``: removed, moved aside by a Verify, or changed):
        ``config.json``, the base snapshot's config of the component copied (ConvRot, and
        a DF11 or FP8 copy: third re-review of 0.2.0, P1), and ConvRot's index, written
        from the shards' headers as the import writes it. The shards and the marker must be
        there and match their records (the digests recorded at the install, or the
        marker's per-tensor digests), and a file written must match its own record when
        there is one. Otherwise False: the whole import or conversion runs again (for
        ConvRot 6.2 GB downloaded and 7 GB of RAM, for a 473-byte file; for a copy, its bf16
        source is needed), once the disk is checked again for it: the task was priced for
        this repair's own bytes.

        The digests it reads and the files it checks stay its own until it succeeds: a
        repair that gives up leaves the task's records as they were, and the files the
        import then writes are hashed and recorded as made (re-review of 0.2.0, finding 2:
        the digest of a damaged shard, read here, was recorded for the shard the import
        had just made again, and the next Verify moved that sound shard aside)."""
        made = [f for f in comp.files if not f.path.startswith(STAGING)]
        rewrite = self.registry.local_repair(comp)  # the files to write again
        if not rewrite:
            return False
        directory = self.registry.path(comp.directory)
        recorded = self.registry.records().get(comp.id, {}).get("files", {})
        tensors = models._marker_tensors(directory / models.MARKERS[comp.kind])
        shards = [f for f in made if f.path.endswith(".safetensors")]
        digests, checked = {}, set()  # the task's only once the repair succeeds

        def seen(count):
            task.file_done += count

        for file in made:
            if file in rewrite:
                continue
            path = self.registry.path(file)
            expected = (recorded.get(file.path) or {}).get("sha256")
            task.phase, task.file = "check", file.path
            task.file_done, task.file_total = 0, path.stat().st_size
            self.changed()
            if expected:
                actual = models.file_sha256(path, progress=seen, cancelled=task.cancel.is_set)
                ok = actual == expected
                digests[file.path] = actual
            elif file in shards:
                problem, unknown = models.tensor_digests(path, tensors, progress=seen, cancelled=task.cancel.is_set)
                ok = problem is None and not unknown
            else:  # nothing recorded to check it against (the marker is the shards' record)
                continue
            if not ok:
                task.log.append(f"{file.path} does not match its record: made again in full")
                return False
            checked.add(file.path)
        task.phase = "install"
        config = f"{models.SNAPSHOT}/{models.ROLES[comp.role]}/config.json"
        if any(self.registry.path(f).name == "config.json" for f in rewrite):
            self._check_sources(task, comp, ("base",), paths={config})  # the bytes copied
        for file in rewrite:
            path = self.registry.path(file)
            if path.name == "config.json":
                data = (self.registry.snapshot / models.ROLES[comp.role] / "config.json").read_bytes()
            else:
                data = models.int8_index_bytes(directory, [Path(s.path).name for s in shards])
            digest = hashlib.sha256(data).hexdigest()
            expected = (recorded.get(file.path) or {}).get("sha256")
            if expected and digest != expected:
                task.log.append(f"{file.path}: made again here it differs from its record: made again in full")
                return False
            written = path.with_name(path.name + ".zic-new")
            try:
                written.write_bytes(data)
                os.replace(written, path)
            finally:
                _unlink(written)
            digests[file.path] = digest
            if expected:
                checked.add(file.path)
            task.log.append(f"{file.path}: written again")
        task.digests.update(digests)
        task.checked |= checked
        return True

    def _install_import(self, task, comp, source):
        """Comfy-Org's ConvRot file and the Hub's transformer index into the staging area,
        then tools/import_comfy_int8.py writes our layout into the component's directory."""
        tongyi = models.BY_ID["base"].sources[0]
        self._staging(comp)
        for file in comp.download_files:
            final = self.registry.path(file)
            repo = source if file.remote == models.COMFY_FILE else tongyi
            if final.is_file() and final.stat().st_size == file.size:
                # Kept from an earlier task: its bytes are hashed against the pinned digest
                # first (third re-review of 0.2.0: a byte changed in the staged source was
                # imported, and the digests of what it gave recorded). One that differs is
                # removed and downloaded again, alone, once the disk is checked again for it.
                if self._staged_ok(task, file, final):
                    task.done_bytes += file.size
                    continue
                self._remove_own(final)
                self._check_disk_from(task, comp, reason=f"{file.path} to download again", full=True)
            part = final.with_name(final.name + ".part")
            self._download(task, self.url(repo, file.remote), part, file.size, file.remote_digest(), file.path)
            self._place(part, final, file.size)
        staged = self.registry.root / STAGING / comp.id
        config = staged / "snapshot" / "transformer" / "config.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.registry.snapshot / "transformer" / "config.json", config)
        output = self.registry.root / Path(comp.directory).parent
        with self._exclusive(task, drop=True):  # about 7 GB of RAM: not beside an image, nor its RAM cache
            task.phase = "import"
            self._run(task, [self.python, str(TOOLS / "import_comfy_int8.py"),
                             str(staged / Path(models.COMFY_FILE).name), str(staged / "snapshot"), str(output)])

    def _staged_ok(self, task, file, path):
        """Whether a download kept in the staging area (``path``, at its size) holds the bytes
        of its pinned digest; one that differs is logged."""
        kind, expected = file.remote_digest() or (None, None)
        if not expected:
            return True
        task.phase, task.file = "check", file.path
        task.file_done, task.file_total = 0, file.size
        self.changed()

        def seen(count):
            task.file_done += count

        if kind == "sha256":
            actual = models.file_sha256(path, progress=seen, cancelled=task.cancel.is_set)
        else:
            actual = models.git_blob_sha1(path)
        if actual == expected:
            return True
        task.log.append(f"{file.path}: digest {actual[:12]}… differs from {expected[:12]}…: downloaded again")
        return False

    # ---- one download ----

    def _part(self, comp, file):
        self._staging(comp)
        return models.part_path(self.registry.root, comp, file)

    def _staging(self, comp):
        directory = self.registry.root / STAGING / comp.id
        directory.mkdir(parents=True, exist_ok=True)
        (self.registry.root / STAGING / MARKER).touch()
        return directory

    def _download(self, task, url, part, size, digest, name):
        """``url`` into ``part``, resumed from what it holds; checked against ``size`` and
        ``digest`` ("sha256"/"git", hex). A wrong file is removed (VerifyError)."""
        self._staging_parent(part)
        part.parent.mkdir(parents=True, exist_ok=True)  # the import's index sits in snapshot/transformer
        task.phase, task.file = "download", name
        held = part.stat().st_size if part.is_file() else 0
        if size is not None and held > size:
            self._remove_own(part)
            held = 0
        task.file_done, task.file_total = 0, size or 0
        self.changed()
        kind, expected = digest if digest else (None, None)
        if kind == "git" and size is None:
            raise ValueError(f"{name}: a git blob id needs the size")

        def fresh():
            if kind == "git":
                hasher = hashlib.sha1(f"blob {size}\0".encode())
            else:
                hasher = hashlib.sha256()
            return hasher

        hasher = fresh()
        if held:  # the bytes already there count, and are hashed first
            task.phase = "resume"
            self.changed()
            with open(part, "rb") as handle:
                while block := handle.read(8 << 20):
                    hasher.update(block)
                    task.add(len(block), received=False)
                    task.check()
            task.phase = "download"
            self.changed()
        failures = 0
        while size is None or held < size:
            task.check()
            headers = {"User-Agent": USER_AGENT}
            if held:
                headers["Range"] = f"bytes={held}-"
            try:
                response = urlopen(Request(url, headers=headers), timeout=self.timeout)
            except HTTPError as error:
                if error.code == 416 and size is not None and held == size:
                    break
                if error.code in (401, 403, 404):
                    raise Refused(f"{name}: {url} answered {error.code} {error.reason}") from None
                failures = self._retry(task, failures, error)
                continue
            except (URLError, OSError, HTTPException) as error:
                failures = self._retry(task, failures, error)
                continue
            broken, before = None, held
            with response:
                if held and response.status != 206:  # the server ignored the range: from the start
                    task.done_bytes -= held
                    task.file_done = 0
                    held, hasher = 0, fresh()
                    mode = "wb"
                else:
                    mode = "ab" if held else "wb"
                with open(part, mode) as handle:
                    while True:
                        task.check()
                        try:
                            block = response.read(CHUNK)
                        except (OSError, HTTPException) as error:  # the connection broke: resume from here
                            broken = error
                            break
                        if not block:
                            break
                        handle.write(block)  # a full disk raises here: the task fails, the part stays
                        hasher.update(block)
                        held += len(block)
                        task.add(len(block))
                        if size is not None and held > size:
                            break
            if size is None or held >= size:
                break
            if held > before:  # it made progress: the retries count again from here
                failures = 0
            # The response ended before the file did: resume from what is there.
            failures = self._retry(task, failures, broken or ConnectionError("connection closed early"))
        if size is not None and held != size:
            self._remove_own(part)
            raise VerifyError(f"{name}: {held} bytes downloaded, {size} expected; the partial file was removed")
        actual = hasher.hexdigest()
        if expected and actual != expected:
            self._remove_own(part)
            raise VerifyError(f"{name}: {'SHA-256' if kind == 'sha256' else 'git blob id'} {actual[:16]}… differs "
                              f"from the expected {expected[:16]}…; the partial file was removed, try again")
        self._last_digest = actual if kind == "sha256" else None

    _last_digest = None

    def _retry(self, task, failures, error):
        failures += 1
        task.log.append(f"{type(error).__name__}: {error}")
        if failures > self.retries:
            raise Refused(f"download failed after {self.retries} retries: {error}")
        deadline = time.monotonic() + min(30, 2 ** failures)
        while time.monotonic() < deadline:
            task.check()
            time.sleep(0.1)
        return failures

    # ---- files on disk ----

    def _inside(self, path, directory):
        path, directory = Path(path).resolve(), Path(directory).resolve()
        return path == directory or directory in path.parents

    def _staging_parent(self, part):
        staging = self.registry.root / STAGING
        if not self._inside(part, staging) or not (staging / MARKER).exists():
            raise ValueError(f"{part}: not in this manager's staging area")

    def _remove_own(self, path):
        """Remove a partial file: only inside this manager's marked staging area."""
        self._staging_parent(path)
        Path(path).unlink(missing_ok=True)

    def _remove_staging(self, comp):
        staging = self.registry.root / STAGING
        directory = staging / comp.id
        if directory.is_dir() and (staging / MARKER).exists() and self._inside(directory, staging) \
                and directory != staging:
            shutil.rmtree(directory)

    def _place(self, part, final, size=None):
        """A checked file into its final place, inside the models directory. ``size``: what
        the file on disk must hold (the digest covers the bytes received, not the file: a
        second writer appending to the same partial file would not show in it)."""
        if not self._inside(final, self.registry.root):
            raise ValueError(f"{final}: outside the models directory")
        if size is not None and Path(part).stat().st_size != size:
            actual = Path(part).stat().st_size
            self._remove_own(part)
            raise VerifyError(f"{final.name}: {actual} bytes on the disk, {size} expected; the partial file was "
                              "removed, try again")
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, final)

    def _quarantine(self, task, comp, paths):
        """Move the files of ``comp`` that a Verify found wrong (``paths``, relative to the
        models directory) into ``.zic-staging/<id>/damaged/``: the component is no longer
        complete, and Install downloads or makes again only what is missing. The engine's
        runtime is dropped first: it may hold them open. Returns the paths moved."""
        moved = []
        with self._exclusive(task, drop=True):
            target = self._staging(comp) / "damaged"
            for name in paths:
                path = self.registry.root / name
                if name.startswith(STAGING) or not path.is_file() or not self._inside(path, self.registry.root):
                    continue
                target.mkdir(parents=True, exist_ok=True)
                destination = target / name.replace("/", "__")
                os.replace(path, destination)
                moved.append(name)
        return moved

    # ---- the snapshot's CONVERSION.json (tools/fetch_weights.py's record) ----

    def _snapshot_manifest(self):
        path = self.registry.snapshot / "CONVERSION.json"
        try:
            manifest = models.read_json(path)
        except (OSError, ValueError):
            manifest = None
        if not manifest or (manifest.get("repo"), manifest.get("revision")) != (models.TONGYI, models.TONGYI_REVISION):
            manifest = {"repo": models.TONGYI, "revision": models.TONGYI_REVISION,
                        "torch": triton_setup.torch_version(),
                        "platform": platform.system(), "cast": "Tensor.to(torch.bfloat16) on CPU",
                        "files": {}, "transformer_tensors": {}}
        manifest.setdefault("files", {})
        manifest.setdefault("transformer_tensors", {})
        return manifest

    def _recorded_snapshot_files(self):
        return self.registry.snapshot_done()

    def _update_manifest(self, change):
        """Read, change (``change(manifest)``, in place) and replace the snapshot's
        CONVERSION.json under a lock shared by every process on this models directory,
        reading it again once the lock is held. A cast holding the copy it read before its
        download wrote back over what another process had recorded meanwhile (0.2.0's
        external review)."""
        self.registry.snapshot.mkdir(parents=True, exist_ok=True)
        with models.file_lock(self.registry.root / ".zic-conversion.lock"):
            manifest = self._snapshot_manifest()
            change(manifest)
            models.write_json(self.registry.snapshot / "CONVERSION.json", manifest, indent=1)

    def _snapshot_record(self, file, sha256=None):
        if not file.path.startswith(models.SNAPSHOT + "/"):
            return

        def merge(manifest):
            manifest["files"][file.path.split("/", 1)[1]] = {
                "size": file.size, "hub_sha256": file.sha256, "git_blob": file.git_blob, "sha256": sha256,
                "done": True}

        self._update_manifest(merge)

    def _snapshot_complete(self):
        """Every file of the original installed: the record says so, as fetch_weights.py's does."""
        installed = self.registry.installed()
        if not {"base", "transformer-bf16", "text-encoder-bf16"} <= installed:
            return

        def merge(manifest):
            index = manifest["files"].get(models.TRANSFORMER_INDEX, {})
            if index.get("converted_sha256"):
                manifest["converted_index_sha256"] = index["converted_sha256"]

        self._update_manifest(merge)

    # ---- subprocesses ----

    def _run(self, task, command, timeout=None, on_line=None):
        """A tool, its output in the task's log; stopped on cancel, and after ``timeout``
        seconds (Refused). ``on_line(line)``: each line of its output, as it comes."""
        task.log.append("$ " + " ".join(Path(c).name if i < 2 else c for i, c in enumerate(command)))
        self.changed()
        environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        tree = ProcessTree(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace", env=environment)
        process = tree.process

        def read():
            # The reader closes the pipe: closed from the other thread while this one reads,
            # it blocks until every process holding its other end (a compiler started by
            # the tool) has exited.
            with process.stdout:
                for line in process.stdout:
                    task.log.append(line.rstrip())
                    if on_line is not None:
                        try:
                            on_line(line)
                        except Exception:
                            pass
                    self.changed()

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        deadline = None if timeout is None else time.monotonic() + timeout
        name = (command[2] if len(command) > 2 and command[1] == "-m" else
                Path(command[1]).name if len(command) > 1 else command[0])

        try:
            while process.poll() is None:
                if task.cancel.is_set():
                    raise Cancelled()
                if deadline is not None and time.monotonic() > deadline:
                    raise Refused(f"{name} did not finish in {timeout:g} s: stopped")
                time.sleep(0.2)
        finally:
            # However the tool ended (on its own, cancelled, out of time, this thread
            # stopped by an error): nothing it started outlives it (ProcessTree.stop).
            tree.stop()
            reader.join(timeout=5)  # a grandchild may hold the pipe: the reader ends with it
        if process.returncode:
            last = [line for line in task.log if line][-3:]
            raise Refused(f"{name} stopped (exit {process.returncode}): " + " | ".join(last))

    # ---- verify, triton, calibrate ----

    def _verify(self, task):
        task.component, task.phase = task.target, "verify"
        self.changed()
        result = self.registry.verify(task.target, progress=task.add, cancelled=task.cancel.is_set)
        bad = {path: problem for path, problem in result["files"].items() if problem}
        if bad:
            # Damaged: not used again until repaired. The files leave their place, so that
            # nothing reads them, and the component is recorded as damaged, so that it stays
            # unavailable even if a file could not be moved (Install moves it then).
            comp = component(task.target)
            self.registry.record(comp.id, damaged=bad, verified=None)
            task.phase = "quarantine"
            self.changed()
            try:
                with self._lock(comp.id):
                    moved = self._quarantine(task, comp, bad)
                where = (f"{len(moved)} file(s) moved to {STAGING}/{comp.id}/damaged" if moved
                         else "nothing could be moved")
            except (OSError, Refused) as error:
                where = f"not moved ({error})"
            raise VerifyError("; ".join(f"{path}: {problem}" for path, problem in bad.items())
                              + f". {comp.id} is marked damaged and no longer used ({where}): Install repairs it")
        if result["unchecked"]:
            raise VerifyError("cannot check " + ", ".join(Path(p).name for p in result["unchecked"]) +
                              ": no digest was recorded for them (nothing found wrong; not marked verified)")

    def _triton(self, task):
        requirement = triton_setup.pin()
        found = triton_setup.triton_version()
        record = {"torch": triton_setup.torch_version(), "checked": models._now()}
        try:
            if requirement and (found is None or f"{found[0]}=={found[1]}" != requirement):
                task.phase = "install"
                self._run(task, triton_setup.install_command(requirement, self.python))
            with self._exclusive(task, drop=True):
                task.phase = "test"
                self._run(task, triton_setup.test_command(self.python), timeout=self.triton_seconds)
        except Cancelled:
            raise
        except Exception as error:
            found = _triton_in(self.python)
            self.registry.record("triton", **record, triton=found, ok=False,
                                 error=f"{error} (without Triton the performance mode uses the FP8 transformer if installed, otherwise the exact weights)")
            raise
        self.registry.record("triton", **record, triton=_triton_in(self.python), ok=True, error=None)
        # The planner's ConvRot block: measured now when the machine is (tools/calibrate.py);
        # otherwise it is estimated from the bf16 block until the next measure.
        if self.profile.is_file() and self.registry.available("transformer-convrot"):
            with self._exclusive(task, drop=True):
                task.phase = "measure"
                try:
                    self._run(task, [self.python, str(TOOLS / "calibrate.py"), str(self.registry.snapshot),
                                     str(self.profile), "--convrot-only"], timeout=self.triton_seconds)
                except Refused as error:  # Triton works: only the estimate stays
                    task.log.append(f"ConvRot's block not measured: {error}")
        # Then the compile, a task of its own, queued when this one ends if it can run
        # (``_schedule_compile``). A failure leaves Triton checked and ConvRot usable: its
        # first image compiles, as before.

    def _precompile(self, task):
        """``python -m zimage_consumer.precompile``: one ConvRot image, then every size's
        token counts checked. Its result is recorded (``compile``), its failure raised."""
        task.phase = "compile"
        task.compile_started = time.monotonic()
        self.changed()

        def line(text):
            event = json.loads(text)
            if "estimate_s" in event:
                task.estimate_s = event["estimate_s"]
            if event.get("done") or event.get("error"):
                result.update(event)

        result = {}
        with self._exclusive(task, drop=True):
            task.phase = "compile"
            try:
                self._run(task, [self.python, "-m", "zimage_consumer.precompile", str(self.registry.snapshot),
                                 str(self.profile)], timeout=self.triton_seconds, on_line=line)
            except Refused as error:
                self.registry.record("compile", ok=False, error=result.get("error") or str(error),
                                     checked=models._now())
                raise Refused(result.get("error") or str(error)) from error
        if result.get("already"):
            # Nothing compiled: the earlier compile's time stays the one shown.
            task.note = "ConvRot is compiled already for this PyTorch, Triton, GPU and cache: nothing to do."
            self.registry.record("compile", ok=True, error=None, checked=models._now())
            return
        self.registry.record("compile", ok=True, error=None, seconds=result.get("seconds"), checked=models._now())

    def _calibration_weights(self):
        """A transformer to read for the disk's speed: the bf16 one, or any installed."""
        installed = self.registry.installed()
        for id_ in ("transformer-bf16", "transformer-fp8", "transformer-convrot", "transformer-df11"):
            if id_ in installed:
                return self.registry.root / component(id_).directory
        return None

    def _calibrate(self, task):
        task.phase = "measure"
        command = [self.python, str(TOOLS / "calibrate.py"), str(self.registry.snapshot), str(self.profile)]
        weights = self._calibration_weights()
        if weights != self.registry.snapshot / "transformer":
            command += ["--disk-dir", str(weights)]
        installed = self.registry.installed()
        if not {"transformer-bf16", "text-encoder-bf16"} <= installed:
            # Its real image runs on the snapshot's bf16 weights (tools/capture.py): without
            # them, the quick measure (DF11 alone runs the exact mode, and used to make the
            # measure fail: 0.2.0's external review).
            command.append("--quick")
        with self._exclusive(task, drop=True):
            task.phase = "measure"
            self._run(task, command)


_try_lock, _unlock = models.try_lock, models.unlock
COMPILE_DIR = ".zic-compile"  # beside the models, as the engine keeps it (Engine.compile_dir)


def _unlink(path, tries=50):
    """Remove a file this manager or its subprocess wrote, if there. Windows may refuse
    for a moment after a stopped process's handles close."""
    for attempt in range(tries):
        try:
            Path(path).unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.1)


def run_helper(command, timeout):
    """A helper command the model manager runs to read its output (nvidia-smi, another
    Python's pip): ``(status, stdout)``. Started as every process the manager starts, a
    ``ProcessTree``, and stopped as one however it ends (its exit, ``timeout`` seconds:
    ``subprocess.TimeoutExpired``, an error): a manager killed during a slow query left the
    query running outside any guard or job (0.2.0's external review 7). OSError when it
    cannot start (on POSIX the guard starts it: a status of 1 then)."""
    tree = ProcessTree(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                       text=True, encoding="utf-8", errors="replace")
    try:
        out, _ = tree.process.communicate(timeout=timeout)
    finally:
        tree.stop()
        tree.process.stdout.close()
    return tree.process.returncode, out


STOP_WAIT = 20.0  # seconds a stopped tool's processes have to exit on SIGTERM, before SIGKILL (POSIX)
KILL_WAIT = 5.0  # ... and the system, to end them once killed (SIGKILL, the job terminated)


class ProcessTree:
    """A tool started with ``subprocess.Popen(command, **options)``, and every process it
    starts: in a session (so a process group) of its own on POSIX, led by
    ``process_guard.py``, in a Job Object of its own that kills its processes when its
    last handle closes on Windows (the tool is started suspended, put in the job, then
    resumed: none of its children can start outside it). ``stop()`` ends them all.

    The one way the model manager starts a process (``Manager._run`` for its tools,
    ``run_helper`` for the commands it reads). A server that dies
    without its shutdown (killed outright, its console window closed) takes the tools'
    processes with it: on Windows the system closes the job's handle, on POSIX the guard
    sees its parent gone and ends them. ``process`` is the guard on POSIX: it exits only
    once every process under it or of its group has (process_guard.py), so waiting for it
    waits for them all, a descendant that left the group by ``setsid`` among them."""

    def __init__(self, command, **options):
        self.job = None
        self.grace = STOP_WAIT
        if os.name == "nt":
            self.job = _job()
            options["creationflags"] = options.get("creationflags", 0) | (_SUSPENDED if self.job else 0)
        else:
            # Led by a guard that ends them all when the tool exits, when it is stopped, and
            # when this process dies without stopping it (SIGKILL): process_guard.py.
            options["start_new_session"] = True
            command = [sys.executable, str(Path(__file__).with_name("process_guard.py")), str(os.getpid()),
                       str(self.grace), *command]
        self.process = subprocess.Popen(command, **options)
        if self.job is not None and not _enter_job(self.job, self.process):
            _close(self.job)  # not in it (a job that allows none): taskkill /T stops the tree
            self.job = None

    def stop(self):
        """Every process of the tree ended and waited for, the tool's own reaped. POSIX:
        SIGTERM to the group, and the guard waited for: it outlives that SIGTERM, ends
        whatever is left under it or in its group (SIGKILL after its grace) and exits last,
        so the tool alone was not taken for the whole: a descendant that ignores SIGTERM
        outlived a tool that exited at once (0.2.0's external review 6); SIGKILL to the
        group if the guard has not exited in its grace and the system's time. Windows: the
        job terminated, and waited for until none of its processes is left
        (``_job_empty``): the tool may be a launcher whose interpreter is its child (a
        venv's python.exe); ``taskkill /T`` when the job could not be made. Nothing to do
        when everything has exited."""
        if os.name == "nt":
            self._stop_windows()
            return
        import signal
        if self.process.poll() is not None:
            return  # the guard exits last: nothing of the tree is left
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            self.process.wait(timeout=self.grace + 2 * KILL_WAIT)  # the guard's grace, then its SIGKILL's
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(self.process.pid, signal.SIGKILL)  # a guard that hangs: its group at least
        except OSError:
            pass
        self.process.wait()

    def _stop_windows(self):
        if self.job is not None:
            import ctypes
            from ctypes import wintypes
            ctypes.windll.kernel32.TerminateJobObject(wintypes.HANDLE(self.job), 1)
            deadline = time.monotonic() + KILL_WAIT  # terminating is asked, not waited for
            while not _job_empty(self.job) and time.monotonic() < deadline:
                time.sleep(0.05)
            _close(self.job)
            self.job = None
        elif self.process.poll() is None:
            try:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)], capture_output=True,
                               timeout=30)
            except (OSError, subprocess.SubprocessError):
                pass
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


_SUSPENDED = 0x00000004  # CREATE_SUSPENDED
_KILL_ON_JOB_CLOSE = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE


def _job():
    """A new Job Object that kills its processes when its last handle closes; None when it
    cannot be made (the tree is then stopped with ``taskkill /T``)."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = Extended()
    limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        _close(job)
        return None
    return job


def _job_empty(job):
    """Whether no process of ``job`` is left (its accounting's ActiveProcesses is 0); True
    when it cannot be asked."""
    import ctypes
    from ctypes import wintypes

    class Accounting(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                    ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                    ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]

    accounting = Accounting()
    if not ctypes.windll.kernel32.QueryInformationJobObject(wintypes.HANDLE(job), 1, ctypes.byref(accounting),
                                                            ctypes.sizeof(accounting), None):
        return True
    return accounting.ActiveProcesses == 0


def _close(handle):
    import ctypes
    from ctypes import wintypes
    ctypes.windll.kernel32.CloseHandle(wintypes.HANDLE(handle))


def _enter_job(job, process):
    """The suspended ``process`` put in ``job``, then resumed (resumed in any case).
    Returns whether it is in the job."""
    import ctypes
    from ctypes import wintypes
    handle = wintypes.HANDLE(int(process._handle))
    try:
        return bool(ctypes.windll.kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), handle))
    finally:
        ctypes.windll.ntdll.NtResumeProcess(handle)


@contextlib.contextmanager
def stopped_on_exit(stop):
    """The one shutdown path of a process that runs a model manager (the server, ``models``
    on the command line): ``stop()`` (idempotent, ``Manager.shutdown`` in it) runs when the
    block is left, however (its end, an error, Ctrl+C), and the other ways a process is
    told to end lead there. POSIX: SIGTERM (a service stopped) and SIGHUP (its terminal
    closed) raise ``Terminated`` (a KeyboardInterrupt) in the main thread, which leaves
    the block; they killed the process before, leaving a compile running in its own
    session (0.2.0's external review 6). Windows: closing the console window, logging
    off or shutting down calls ``stop()`` from the system's handler thread before the
    process is ended (the Job Objects, ``ProcessTree``, are the backstop). Once the block
    is left, SIGTERM, SIGHUP and Ctrl+C are ignored until ``stop()`` returns: a second one
    raised in the middle of the shutdown and cut it short. The handlers are those of the
    main thread only, and restored after."""
    restore = []
    if threading.current_thread() is threading.main_thread():
        if os.name == "nt":
            restore.append(_console_handler(stop))
        else:
            import signal

            def terminated(number, frame):
                for name in ("SIGTERM", "SIGHUP"):  # a second one does not cut the shutdown short
                    signal.signal(getattr(signal, name), signal.SIG_IGN)
                raise Terminated(signal.Signals(number).name)

            for name in ("SIGTERM", "SIGHUP"):
                number = getattr(signal, name)
                previous = signal.signal(number, terminated)
                restore.append(lambda number=number, previous=previous: signal.signal(number, previous))
    try:
        yield
    finally:
        try:
            if threading.current_thread() is threading.main_thread():
                import signal
                for name in ("SIGTERM", "SIGHUP", "SIGINT"):
                    if hasattr(signal, name):
                        number = getattr(signal, name)
                        previous = signal.signal(number, signal.SIG_IGN)
                        restore.insert(0, lambda number=number, previous=previous: signal.signal(number, previous))
            stop()
        finally:
            for undo in restore:
                undo()


class Terminated(KeyboardInterrupt):
    """SIGTERM or SIGHUP received: the process ends as on Ctrl+C (``stopped_on_exit``)."""


def _console_handler(stop):
    """Windows: ``stop()`` called when the console window is closed, or on log-off or
    shut-down; Ctrl+C and Ctrl+Break are left to Python. Returns its removal."""
    import ctypes
    from ctypes import wintypes
    routine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

    @routine
    def handler(event):
        if event in (2, 5, 6):  # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
            stop()
        return False  # the next handler (the system ends the process)

    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, True)
    return lambda: ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, False)


def _triton_in(python):
    """The Triton version installed now (a subprocess may have just installed it)."""
    import importlib
    importlib.invalidate_caches()
    found = triton_setup.triton_version()
    return found[1] if found else None


def _numel(shape):
    count = 1
    for dimension in shape:
        count *= dimension
    return count


def _fetch_weights():
    """tools/fetch_weights.py, for its bf16 cast and its JSON writer."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fetch_weights", TOOLS / "fetch_weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
