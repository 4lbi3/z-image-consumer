"""Start every timed run with the GPU at the same temperature.

On a laptop the heat left by one run slows the next, so two runs compare only if they
start alike; what happens to the temperature during a run is the machine's own limit and
is part of its time. ``reach(60)`` warms a colder GPU, in a process of its own, then waits
until it has cooled to the target. As a command: ``python tools/start_temperature.py 60``."""

import subprocess
import sys
import time

BURN = "import torch\na = torch.randn(4096, 4096, device='cuda')\nwhile True:\n    (a @ a).sum().item()\n"


def gpu_temperature():
    out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def reach(target, timeout=600):
    """Bring the GPU to ``target`` °C and return the temperature at the start (``target`` or a little less)."""
    deadline = time.monotonic() + timeout
    if gpu_temperature() < target:
        burner = subprocess.Popen([sys.executable, "-c", BURN])
        try:
            while gpu_temperature() < target + 5:  # the die cools at once when the load ends
                if burner.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"the GPU did not warm up to {target} °C")
                time.sleep(0.5)
        finally:
            burner.kill()
            burner.wait()
    while (now := gpu_temperature()) > target:
        if time.monotonic() > deadline:
            raise RuntimeError(f"the GPU did not cool to {target} °C: it is at {now}")
        time.sleep(0.5)
    return now


if __name__ == "__main__":
    print(reach(int(sys.argv[1]) if len(sys.argv) > 1 else 60))
