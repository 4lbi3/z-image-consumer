"""The keeper of a tool's processes on POSIX (``downloads.ProcessTree``).

``python process_guard.py PARENT_PID GRACE COMMAND...`` runs COMMAND in the process group
this guard leads, and exits with its status once none of the processes COMMAND started is
left. The guard ends them all, SIGTERM then SIGKILL after GRACE seconds, when

- COMMAND has exited and left some behind;
- it is told to stop (SIGTERM, which ``ProcessTree.stop`` sends to the whole group: the
  guard does not die of it, it stays until the others are gone);
- PARENT_PID is no longer its parent: the server or ``models`` command that started it
  died, even by SIGKILL, which no handler sees.

"The others" are every descendant of the guard (on Linux the guard is their subreaper, so
one that left its parent, or its process group by ``setsid``, is still found under it) and
every member of its group, listed from /proc on Linux and by ``ps`` elsewhere, whether the
tool still runs or not. So no process the model manager started outlives the guard, and
the guard outlives none of them while it runs (0.2.0's external reviews 6 and 7). Windows
needs no guard: the tool's Job Object is closed by the system with its last handle.

Run as a file, not a module: the standard library only, and nothing of the package to import
in a process whose interpreter may not be the server's."""

import os
import signal
import subprocess
import sys
import time

POLL = 0.25  # seconds between two looks at the parent
KILL_WAIT = 5.0  # seconds SIGKILL has to take effect
LIST_WAIT = 5.0  # seconds ps has to list the processes (without /proc)


def main(argv):
    parent, grace, command = int(argv[0]), float(argv[1]), argv[2:]
    stopping = []
    signal.signal(signal.SIGTERM, lambda number, frame: stopping.append(number))
    _subreaper()
    child = subprocess.Popen(command)  # the guard's stdio and process group
    while child.poll() is None and not stopping and os.getppid() == parent:
        try:
            child.wait(timeout=POLL)
        except subprocess.TimeoutExpired:
            pass
    _end_all(child, grace)
    status = child.poll()
    return 1 if status is None else status if status >= 0 else 128 - status


def _subreaper():
    """Linux: the guard made the subreaper of its descendants, so that one whose parent
    exits is re-parented to the guard, not to init. Elsewhere nothing (the group only)."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    except (OSError, AttributeError):
        pass


def _end_all(child, grace):
    """Every process but the guard ended: SIGTERM, up to ``grace`` seconds, SIGKILL. The
    same however the tool ended, alive or not: a group member it left behind is found by
    the table (``_table``) even when the tool has exited. Without /proc the fallback only
    signalled the group while the tool ran, and a tool that exited before its grandchild
    left it running (0.2.0's external review 7)."""
    for number, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, KILL_WAIT)):
        others = _others(child)
        if others is None:  # no table at all: the group signalled, the guard spared (it ignores SIGTERM)
            if number == signal.SIGTERM:
                try:
                    os.killpg(0, signal.SIGTERM)
                except OSError:
                    pass
                deadline = time.monotonic() + grace
                while child.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
            if child.poll() is None:
                child.kill()
                child.wait()
            return
        if not others:
            return
        for pid in others:
            try:
                os.kill(pid, number)
            except OSError:
                pass
        deadline = time.monotonic() + wait
        while _others(child) and time.monotonic() < deadline:
            time.sleep(0.05)


def _table():
    """Every process as ``{pid: (state, parent, group)}``: from /proc (Linux), else from
    ``ps`` (macOS, the BSDs); None when neither can be read. A /proc that does not show the
    guard itself (unreadable here) counts as none, and so does one that cannot be listed
    (0.2.0's external review 8: a /proc whose listing raised PermissionError skipped ``ps``)."""
    table = {}
    try:
        names = os.listdir("/proc") if os.path.isdir("/proc") else []
    except OSError:
        names = []
    if names:
        for name in names:
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/stat", "rb") as stat:
                    fields = stat.read().rsplit(b")", 1)[1].split()
                table[int(name)] = (fields[0], int(fields[1]), int(fields[2]))  # state, parent, group
            except (OSError, IndexError, ValueError):
                continue
        if os.getpid() in table:
            return table
        table = {}
    try:
        # In a session of its own: the group's SIGTERM (ProcessTree.stop) does not end it
        # mid-listing; it is still the guard's child, left out below.
        listing = subprocess.Popen(["ps", "-A", "-o", "pid=,ppid=,pgid=,stat="], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        return None
    try:
        out, _ = listing.communicate(timeout=LIST_WAIT)
    except subprocess.TimeoutExpired:
        listing.kill()
        listing.wait()
        return None
    if listing.returncode != 0:
        return None
    for line in out.splitlines():
        try:
            pid, parent, group, state = line.split()[:4]
            pid, parent, group = int(pid), int(parent), int(group)
        except ValueError:
            continue
        if pid != listing.pid:  # ps itself: exited and reaped
            table[pid] = (state[:1], parent, group)
    return table if os.getpid() in table else None


def _others(child):
    """The processes still running, but the guard, of its group or under it (zombies of
    the guard reaped on the way: the tool by its Popen, the re-parented ones here); None
    when the processes cannot be listed (``_table``)."""
    me = os.getpid()
    child.poll()
    table = _table()
    if table is None:
        return None
    under, grew = {me}, True
    while grew:
        found = {pid for pid, (_, parent, _) in table.items() if parent in under} - under
        under |= found
        grew = bool(found)
    running = set()
    for pid, (state, parent, group) in table.items():
        if pid == me or not (pid in under or group == me):
            continue
        if state in (b"Z", b"X"):
            if parent == me and pid != child.pid:
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
            continue
        running.add(pid)
    return running


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
