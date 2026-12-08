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

    def test_ssim_is_the_11x11_window(self):
        # The separable blur (docs/evidence/ram-peak) gives the 2-D window's values.
        import torch
        import torch.nn.functional as F
        rng = np.random.default_rng(1)
        a = rng.integers(0, 255, (48, 40, 3), dtype=np.uint8)
        b = np.clip(a.astype(np.int16) + rng.integers(-20, 20, a.shape), 0, 255).astype(np.uint8)

        def reference(a, b):
            def luma(x):
                x = torch.from_numpy(x.astype(np.float64))
                return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[None, None]
            x, y = luma(a), luma(b)
            coords = torch.arange(11, dtype=torch.float64) - 5
            g = torch.exp(-coords ** 2 / (2 * 1.5 ** 2))
            g = g / g.sum()
            window = (g[:, None] * g[None, :])[None, None]
            blur = lambda t: F.conv2d(t, window)  # noqa: E731
            c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
            mx, my = blur(x), blur(y)
            vx, vy, cxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
            return (((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))).mean().item()

        self.assertAlmostEqual(quality.ssim(a, b), reference(a, b), places=12)
        self.assertLess(quality.ssim(a, b), 1)
        self.assertAlmostEqual(quality.ssim(a, a), 1.0, places=12)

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
# Stands in for python: prints item ids for the corpus query, fails when told to; with
# FAKE_RSS, captures write manifests (fake_capture.py) and budget_report.py is the real one.
if [ -n "$FAIL_ON" ] && [[ "$*" == *"$FAIL_ON"* ]]; then echo "stub failure: $*"; exit 1; fi
case "$*" in
  -c*) echo "a b" ;;
  *tools/budget_report.py*) [ -n "$FAKE_RSS" ] && exec "$REAL_PY" "$@" ;;
  *tools/capture.py*) [ -n "$FAKE_RSS" ] && exec "$REAL_PY" fake_capture.py "$@" ;;
esac
exit 0
"""
FAKE_CAPTURE = """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]  # tools/capture.py SNAPSHOT CORPUS OUT ... --ram-gib R ... --items ID...
out, ram = Path(args[3]), float(args[args.index("--ram-gib") + 1])
for item in args[args.index("--items") + 1:]:
    (out / item).mkdir(parents=True, exist_ok=True)
    plan = {"seconds": {"total": 10.0, "total_range": [9.0, 11.0]}, "request": {"ram_GiB": ram},
            "memory": {"ram_peak_MiB": 1024}, "profile": None,
            "layout": {"resident_blocks": 0, "slots": 2, "cached_dit_blocks": 0, "cached_text_layers": 0}}
    rss = float(os.environ["FAKE_RSS"])
    manifest = {"item": {"id": item}, "seconds": {"total": 10.0}, "plan": plan, "runtime_report": {},
                "memory": {"process_peak_rss_GiB": rss}}
    if item == os.environ.get("FAKE_NO_PLAN"):  # an image over its budget, recorded without its plan
        manifest.pop("plan")
        manifest["memory"]["process_peak_rss_GiB"] = 9.0
    (out / item / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
"""
# Each script's success marker; a stale one is put in place before every run: a run that
# fails must not leave it, whatever step fails, the first included.
MARKERS = {"exact_matrix.sh": "ex-matrix.done", "budget_matrix.sh": "bm-matrix.done",
           "perf_matrix.sh": "pm-matrix.done", "phase3_campaign.sh": "p3-campaign.done"}


@unittest.skipUnless(BASH, "needs bash")
class Matrices(unittest.TestCase):
    """Each script runs in a copy of the repository layout with a stub interpreter."""

    def run_script(self, name, fail_on, *args, **extra_env):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "tools").mkdir()
            (tmp / "logs").mkdir()
            shutil.copy(ROOT / "tools" / name, tmp / "tools" / name)
            shutil.copy(ROOT / "tools" / "budget_report.py", tmp / "tools" / "budget_report.py")
            (tmp / "fake_capture.py").write_text(FAKE_CAPTURE, encoding="utf-8")
            if name in MARKERS:
                (tmp / "logs" / MARKERS[name]).write_text("done (an earlier run)")
            stub = tmp / "stub"
            stub.write_bytes(STUB.encode())
            stub.chmod(0o755)
            env = {**os.environ, "PY": "./stub", "FAIL_ON": fail_on, "REAL_PY": sys.executable, "FAKE_RSS": "", **extra_env}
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

    def check_ram_gate(self, name, marker):
        """Identical pixels (the comparisons pass) and a peak RSS of 9 GiB at a 4 GiB budget:
        the script must fail; at 3 GiB it passes (the positive control)."""
        status, markers, _ = self.run_script(name, "", "machine.json", FAKE_RSS="3", CONFIGS="5.5:4")
        self.assertEqual((status, markers), (0, [marker]), "positive control: RSS within the budget")
        status, markers, _ = self.run_script(name, "", "machine.json", FAKE_RSS="9", CONFIGS="5.5:4")
        self.assertNotEqual(status, 0)
        self.assertEqual(markers, [])

    def test_an_image_without_a_plan_fails(self):
        for name in ("budget_matrix.sh", "perf_matrix.sh"):
            with self.subTest(name=name):
                status, markers, _ = self.run_script(name, "", "machine.json", FAKE_RSS="3", CONFIGS="5.5:4",
                                                     FAKE_NO_PLAN="hanfu-1024-s42")
                self.assertNotEqual(status, 0)
                self.assertEqual(markers, [])

    def test_no_interpreter_leaves_no_marker(self):
        for name in ("exact_matrix.sh", "budget_matrix.sh", "perf_matrix.sh"):
            with self.subTest(name=name):
                status, markers, _ = self.run_script(name, "", "machine.json", PY="./missing")
                self.assertNotEqual(status, 0)
                self.assertEqual(markers, [])

    def test_budget_matrix_ram_over_budget_fails(self):
        self.check_ram_gate("budget_matrix.sh", "bm-matrix.done")

    def test_perf_matrix_ram_over_budget_fails(self):
        self.check_ram_gate("perf_matrix.sh", "pm-matrix.done")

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



@unittest.skipUnless(BASH, "needs bash")
class ResearchScripts(unittest.TestCase):
    """The research scripts work in their own checkout whatever the caller's directory, and
    stop when their interpreter is missing: a sentinel where the caller stands survives."""

    SCRIPTS = (("phase1_pilot.sh", "PILOT_DONE", "runs/pilot/sentinel"),
               ("phase1_corpus.sh", "CORPUS_DONE", "runs/pilot/multi/sentinel"),
               ("phase3_campaign.sh", None, "runs/p3-corpus/sentinel"))

    def run_from_elsewhere(self, name, py=None, fail_on=""):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            clone, caller = tmp / "clone", tmp / "caller"
            (clone / "tools").mkdir(parents=True)
            shutil.copy(ROOT / "tools" / name, clone / "tools" / name)
            (clone / "tools" / "capture.py").write_text("")
            (clone / "logs").mkdir()
            if name in MARKERS:
                (clone / "logs" / MARKERS[name]).write_text("done (an earlier run)")
            sentinels = []
            for _, _, relative in self.SCRIPTS:
                sentinel = caller / relative
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text("keep")
                sentinels.append(sentinel)
            env = {**os.environ, "FAIL_ON": fail_on}
            env.pop("PY", None)
            if py:
                stub = tmp / "stub"
                stub.write_bytes(STUB.encode())
                stub.chmod(0o755)
                env["PY"] = stub.as_posix()
            script = (clone / "tools" / name).as_posix()
            done = subprocess.run([BASH, script], cwd=caller, env=env, capture_output=True, text=True)
            survived = all(sentinel.exists() for sentinel in sentinels)
            markers = sorted(p.name for p in (clone / "logs").glob("*.done")) if (clone / "logs").exists() else []
            return done.returncode, done.stdout, survived, markers

    def test_no_interpreter_stops_and_deletes_nothing_of_the_caller(self):
        for name, _, _ in self.SCRIPTS:
            with self.subTest(name=name):
                status, out, survived, markers = self.run_from_elsewhere(name)
                self.assertNotEqual(status, 0)
                self.assertTrue(survived)
                self.assertEqual(markers, [])
                self.assertNotIn("DONE", out)

    def test_with_an_interpreter_works_in_its_own_checkout(self):
        for name, done_line, _ in self.SCRIPTS:
            with self.subTest(name=name):
                status, out, survived, markers = self.run_from_elsewhere(name, py=True)
                self.assertEqual(status, 0, out)
                self.assertTrue(survived)
                if done_line:
                    self.assertEqual(out.strip().splitlines()[-1], done_line)
                else:
                    self.assertEqual(markers, ["p3-campaign.done"])

    def test_a_failed_comparison_stops(self):
        for name, fail_on in (("phase1_pilot.sh", "runs/pilot/hybrid/hanfu-1024-s42"),
                              ("phase1_corpus.sh", "runs/pilot/multi/hanfu-1024-s42 --quiet"),
                              ("phase3_campaign.sh", "runs/p3-mixed-c3 --expect")):
            with self.subTest(name=name):
                status, out, survived, markers = self.run_from_elsewhere(name, py=True, fail_on=fail_on)
                self.assertNotEqual(status, 0)
                self.assertNotIn("DONE", out)
                self.assertEqual(markers, [])


if __name__ == "__main__":
    unittest.main()
