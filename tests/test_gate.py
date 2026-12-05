"""The gates: a missing case, one different pixel and a failed command each give a failure.

- ``tools/compare.py``: no tensor in common, a differing tensor, a different PNG, a missing
  RGB image, a tensor missing without a reason: each fails; the states the consumer runtime
  does not compute by design (and the text encoder states on a prompt-cache hit) do not.
- ``tools/compare_runs.py``: an expected item missing, refused when it should not be, or
  present when it should be refused, and an item nobody expected: each fails.
- ``tools/quality.py``: an image made with the exact profile and one pixel off fails.
- The matrix scripts: a command that fails stops the script with a non-zero status and no
  ``.done`` marker; when every command succeeds the marker is written (the positive
  control that shows the stub runner works).
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import compare  # noqa: E402
import compare_runs  # noqa: E402
import quality  # noqa: E402

SIG = {"shape": [1, 4], "dtype": "torch.bfloat16", "sha256": "aa"}


def manifest(tensors=("text.hidden_states.35", "text.hidden_states.36", "dit.out", "image.rgb8"),
             png="p" * 64, cached=None, changed=()):
    report = {"phases": [{"phase": "text", "prompt_cache": cached}]} if cached else {}
    return {"tensors": {name: dict(SIG, sha256="bb" if name in changed else "aa") for name in tensors},
            "png_sha256": png, "runtime_report": report}


class Compare(unittest.TestCase):
    def test_identical_passes(self):
        self.assertTrue(compare.check(manifest(), manifest())["ok"])

    def test_last_text_state_may_be_missing(self):
        candidate = manifest(tensors=("text.hidden_states.35", "dit.out", "image.rgb8"))
        self.assertTrue(compare.check(manifest(), candidate)["ok"])

    def test_zero_common_tensors_fails(self):
        result = compare.check(manifest(tensors=("a",)), manifest(tensors=("b",)), subset=True)
        self.assertFalse(result["ok"])
        self.assertIn("no tensor in common", result["problems"])

    def test_one_differing_tensor_fails(self):
        self.assertFalse(compare.check(manifest(), manifest(changed=("dit.out",)))["ok"])

    def test_different_png_fails(self):
        self.assertFalse(compare.check(manifest(), manifest(png="q" * 64))["ok"])

    def test_no_png_on_either_side_fails(self):
        self.assertFalse(compare.check(manifest(png=None), manifest(png=None))["ok"])

    def test_missing_rgb_fails_even_as_subset(self):
        candidate = manifest(tensors=("text.hidden_states.35", "dit.out"))
        self.assertFalse(compare.check(manifest(), candidate, subset=True)["ok"])

    def test_missing_tensor_fails(self):
        candidate = manifest(tensors=("text.hidden_states.35", "text.hidden_states.36", "image.rgb8"))
        self.assertFalse(compare.check(manifest(), candidate)["ok"])

    def test_extra_tensor_fails(self):
        candidate = manifest(tensors=("text.hidden_states.35", "text.hidden_states.36", "dit.out", "image.rgb8", "x"))
        self.assertFalse(compare.check(manifest(), candidate)["ok"])

    def test_text_states_missing_only_on_a_prompt_cache_hit(self):
        tensors = ("dit.out", "image.rgb8")
        self.assertFalse(compare.check(manifest(), manifest(tensors=tensors))["ok"])
        for cached in ("memory", "disk"):
            self.assertTrue(compare.check(manifest(), manifest(tensors=tensors, cached=cached))["ok"])
        # The prompt cache excuses the text states, nothing else.
        self.assertFalse(compare.check(manifest(), manifest(tensors=("image.rgb8",), cached="disk"))["ok"])

    def test_command_line_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name, data in (("a", manifest()), ("b", manifest()), ("c", manifest(png="q" * 64))):
                (tmp / name).mkdir()
                (tmp / name / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
            run = [sys.executable, str(ROOT / "tools" / "compare.py"), "--quiet"]
            self.assertEqual(subprocess.run(run + [str(tmp / "a"), str(tmp / "b")], capture_output=True).returncode, 0)
            self.assertEqual(subprocess.run(run + [str(tmp / "a"), str(tmp / "c")], capture_output=True).returncode, 1)


class Runs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.reference, self.candidate = self.tmp / "ref", self.tmp / "run"
        for item in ("a", "b", "c"):
            self.write(self.reference, item, manifest())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, root, item, data):
        (root / item).mkdir(parents=True)
        (root / item / "manifest.json").write_text(json.dumps(data), encoding="utf-8")

    def refuse(self, item):
        (self.candidate / item).mkdir(parents=True)
        (self.candidate / item / "refused.json").write_text("{}", encoding="utf-8")

    def ok(self, expect, refused=()):
        return all(row["ok"] for row in compare_runs.gate(self.reference, self.candidate, expect, refused))

    def test_complete_run_passes(self):
        self.write(self.candidate, "a", manifest())
        self.write(self.candidate, "b", manifest())
        self.assertTrue(self.ok(["a", "b"]))

    def test_one_of_two_fails(self):
        self.write(self.candidate, "a", manifest())
        self.assertFalse(self.ok(["a", "b"]))

    def test_one_pixel_off_fails(self):
        self.write(self.candidate, "a", manifest(changed=("image.rgb8",), png="q" * 64))
        self.assertFalse(self.ok(["a"]))

    def test_expected_refusal(self):
        self.write(self.candidate, "a", manifest())
        self.refuse("c")
        self.assertTrue(self.ok(["a"], ["c"]))
        self.assertFalse(self.ok(["a", "c"]))  # a refusal is not an image

    def test_refusal_that_did_not_happen_fails(self):
        self.write(self.candidate, "a", manifest())
        self.write(self.candidate, "c", manifest())
        self.assertFalse(self.ok(["a"], ["c"]))

    def test_missing_refusal_fails(self):
        self.write(self.candidate, "a", manifest())
        self.assertFalse(self.ok(["a"], ["c"]))

    def test_unexpected_item_fails(self):
        self.write(self.candidate, "a", manifest())
        self.write(self.candidate, "b", manifest())
        self.assertFalse(self.ok(["a"]))

    def test_empty_run_fails(self):
        self.candidate.mkdir()
        self.assertFalse(self.ok(["a"]))


class Quality(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.reference, self.candidate = self.tmp / "ref", self.tmp / "run"
        self.pixels = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def image(self, root, item, pixels, profile=None):
        (root / item).mkdir(parents=True)
        Image.fromarray(pixels).save(root / item / "image.png")
        plan = {"profile": profile} if profile else {}
        (root / item / "manifest.json").write_text(json.dumps({"plan": plan}), encoding="utf-8")

    def problems(self, expect, refused=()):
        rows = []
        for path in sorted(self.candidate.glob("*/image.png")):
            reference = self.reference / path.parent.name / "image.png"
            if reference.exists():
                a, b = quality.load(reference), quality.load(path)
                rows.append({"id": path.parent.name, "identical": bool((a == b).all())})
        return quality.gate(self.reference, self.candidate, rows, expect, refused)

    def test_exact_profile_one_pixel_off_fails(self):
        off = self.pixels.copy()
        off[3, 5, 1] ^= 1
        self.image(self.reference, "a", self.pixels)
        self.image(self.candidate, "a", off, {"dit": "bf16", "text": "bf16", "decode": "exact"})
        self.assertTrue(self.problems(["a"]))

    def test_fp8_profile_may_differ(self):
        off = self.pixels.copy()
        off[3, 5, 1] ^= 1
        self.image(self.reference, "a", self.pixels)
        self.image(self.candidate, "a", off, {"dit": "fp8", "text": "bf16", "decode": "exact"})
        self.assertEqual(self.problems(["a"]), [])

    def test_missing_and_unexpected_fail(self):
        self.image(self.reference, "a", self.pixels)
        self.image(self.candidate, "b", self.pixels)
        self.assertEqual(len(self.problems(["a"])), 2)

    def test_refusals(self):
        (self.candidate / "c").mkdir(parents=True)
        (self.candidate / "c" / "refused.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.problems([], ["c"]), [])
        self.assertTrue(self.problems(["c"]))


def find_bash():
    """bash, Git's on Windows (System32's bash.exe is WSL's, another file system)."""
    path = shutil.which("bash")
    if os.name == "nt" and (path is None or "system32" in path.lower()):
        git = shutil.which("git")
        candidate = Path(git).resolve().parents[1] / "bin" / "bash.exe" if git else None
        path = str(candidate) if candidate and candidate.exists() else None
    return path


BASH = find_bash()
STUB = """#!/usr/bin/env bash
# Stands in for python: prints item ids for the corpus query, fails when told to.
case "$*" in
  -c*) echo "a b" ;;
  *"$FAIL_ON"*) [ -n "$FAIL_ON" ] && { echo "stub failure: $*"; exit 1; } ;;
esac
exit 0
"""


@unittest.skipUnless(BASH, "needs bash")
class Matrices(unittest.TestCase):
    """Each script runs in a copy of the repository layout with a stub interpreter."""

    def run_script(self, name, fail_on, *args):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "tools").mkdir()
            (tmp / "logs").mkdir()
            shutil.copy(ROOT / "tools" / name, tmp / "tools" / name)
            stub = tmp / "stub"
            stub.write_bytes(STUB.encode())
            stub.chmod(0o755)
            env = dict(os.environ, PY="./stub", FAIL_ON=fail_on)
            done = subprocess.run([BASH, f"tools/{name}", *args], cwd=tmp, env=env, capture_output=True, text=True)
            markers = sorted(p.name for p in (tmp / "logs").glob("*.done"))
            return done.returncode, markers, done.stdout

    def check(self, name, marker, fail_on, *args):
        status, markers, _ = self.run_script(name, "", *args)
        self.assertEqual((status, markers), (0, [marker]), "positive control: every command succeeds")
        status, markers, _ = self.run_script(name, fail_on, *args)
        self.assertNotEqual(status, 0)
        self.assertEqual(markers, [])

    def test_exact_matrix(self):
        self.check("exact_matrix.sh", "ex-matrix.done", "runs/ex-v4.5-c6-hr --expect")

    def test_exact_matrix_capture_failure(self):
        self.check("exact_matrix.sh", "ex-matrix.done", "runs/ex-corpus --runtime")

    def test_budget_matrix(self):
        self.check("budget_matrix.sh", "bm-matrix.done", "runs/bm-v3.0-r12 --expect", "machine.json")

    def test_budget_matrix_refusal_gate(self):
        self.check("budget_matrix.sh", "bm-matrix.done", "--expect-refused hanfu-2048-s42", "machine.json")

    def test_perf_matrix(self):
        self.check("perf_matrix.sh", "pm-matrix.done", "quality.py runs/reference-highres", "machine.json")

    def test_perf_matrix_budget_report(self):
        self.check("perf_matrix.sh", "pm-matrix.done", "budget_report.py runs/pm-v5.5-r8", "machine.json")

    def test_decode_matrix(self):
        status, _, out = self.run_script("decode_matrix.sh", "")
        self.assertEqual((status, out.strip().splitlines()[-1]), (0, "done"))
        status, _, out = self.run_script("decode_matrix.sh", "--method planned --limit-gib 6 5 4.5 4 3 2 1.5")
        self.assertNotEqual(status, 0)
        self.assertNotIn("done", out.split())


if __name__ == "__main__":
    unittest.main()
