"""The leader of a tool's process group on POSIX (``downloads.ProcessTree``).

``python process_guard.py PARENT_PID COMMAND...`` runs COMMAND in its own process group,
which this guard leads, and exits with its status. When PARENT_PID is no longer its parent
(the server or ``models`` command that started it died, even by SIGKILL, which no handler
sees), it ends the whole group: SIGTERM, then SIGKILL after ``GRACE`` seconds. So no process
the model manager started outlives it (0.2.0's external review 6). Windows needs no guard:
the tool's Job Object is closed by the system with its last handle.

Run as a file, not a module: the standard library only, and nothing of the package to import
in a process whose interpreter may not be the server's."""

import os
import signal
import subprocess
import sys
import time

GRACE = 5.0  # seconds the group has to exit on SIGTERM once its parent is gone
POLL = 0.25  # seconds between two looks at the parent


def main(argv):
    parent, command = int(argv[0]), argv[1:]
    child = subprocess.Popen(command)  # the guard's stdio and process group
    while True:
        try:
            status = child.wait(timeout=POLL)
            return status if status >= 0 else 128 - status
        except subprocess.TimeoutExpired:
            pass
        if os.getppid() != parent:  # orphaned: whoever started it is gone
            break
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the group's SIGTERM is for the others
    os.killpg(0, signal.SIGTERM)
    deadline = time.monotonic() + GRACE
    while child.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    os.killpg(0, signal.SIGKILL)  # this guard too: nothing of the group is left
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
