"""The 0.2.0 request panel (docs/ui.md): what the page shows of this computer, its element
ids, and the planner-only preview (``tools/ui_preview.py``) used to look at it and to take
the README's screenshots without a GPU."""

import glob
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock
import urllib.parse

from zimage_consumer import server

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "zimage_consumer" / "ui" / "index.html").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT / "tools"))
import ui_preview  # noqa: E402


def script():
    return PAGE[PAGE.index("<script>"):PAGE.index("</script>")]


def function(name):
    """The source of the page's function ``name``, from ``function`` to its closing brace."""
    text = script()
    start = re.search(rf"(?:async )?function {name}\(", text).start()
    depth = 0
    for end in range(text.index("{", text.index(")", start)), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[start:end + 1]
    raise AssertionError(f"{name}: no closing brace")


class Page(unittest.TestCase):
    def test_every_id_the_script_reads_is_in_the_page(self):
        markup = PAGE[:PAGE.index("<script>")]
        ids = set(re.findall(r'\bid="([\w-]+)"', markup))
        used = set(re.findall(r'\$\("([\w-]+)"\)', script()))
        self.assertTrue(used)
        self.assertEqual(used - ids, set())

    def test_the_computer_is_named_only_in_a_tooltip(self):
        # The machine profile is named after the computer (calibrate.py): screenshots of the
        # page must not carry it. It may be a title (a tooltip), never text on the page.
        uses = [line.strip() for line in script().splitlines() if "info.machine" in line]
        self.assertTrue(uses)
        for line in uses:
            self.assertRegex(line, r"^\w+\.title = info\.machine \?", line)

    def test_the_advanced_settings_hold_the_details(self):
        # The main panel: prompt, mode, size, the budget line, the estimate and Generate.
        # The seed, the custom size, the budget's presets and sliders and the plan are in
        # Advanced settings, collapsed by default.
        body = PAGE[PAGE.index('<div class="adv-body" id="advanced" hidden>'):PAGE.index('<div class="go">')]
        for name in ('id="seed"', 'id="newSeed"', 'id="width"', 'id="height"', 'id="presets"', 'id="vram"', 'id="ram"',
                     'id="plan"', 'id="machine"'):
            self.assertIn(name, body)
        main = PAGE[PAGE.index('<aside class="side">'):PAGE.index('<div class="adv-body"')]
        for name in ('id="prompt"', 'id="mode"', 'id="sizes"', 'id="budgetLine"', 'id="advToggle"'):
            self.assertIn(name, main)
        footer = PAGE[PAGE.index('<div class="go">'):PAGE.index("</aside>")]
        self.assertIn('id="estimate"', footer)
        self.assertIn('id="generate"', footer)


class Budgets(unittest.TestCase):
    """A limit the user set is never raised without being asked (0.2.0's Codex review): the
    budgets saved by the page before the presets, a preset answered after a later edit, and the
    plan shown once the warm-up is over. The page's script is not run here (no JavaScript
    engine in the tests): these read the statements that keep each rule."""

    def test_budgets_saved_without_a_preset_stay_custom(self):
        # The page before 0.2.0 saved {vram, ram} and no preset: taken as Balanced, a saved
        # 3 / 4 GiB became 4 / 6 GiB at the next start.
        text = script()
        load = text.index('const stored = JSON.parse(localStorage.getItem("zic.settings") || "{}") || {};')
        migrate = text.index('if (!("preset" in stored) && Number.isFinite(stored.vram) && Number.isFinite(stored.ram)) '
                             'stored.preset = "custom";')
        merge = re.search(r"const settings = Object\.assign\(\{[^}]*\}, stored\);", text)
        self.assertIsNotNone(merge)
        self.assertLess(load, migrate)
        self.assertLess(migrate, merge.start())

    def test_start_never_raises_a_custom_budget(self):
        # Only Fastest and Balanced are read again at start; a budget without values takes
        # Balanced's; any other keeps its values, at most the sliders' ends.
        body = re.sub(r"\s+", " ", function("start"))
        self.assertIn('if (settings.preset === "fastest" || settings.preset === "balanced") '
                      "Object.assign(settings, presetBudget(settings.preset)); "
                      "else if (settings.vram === null || settings.ram === null) "
                      "Object.assign(settings, presetBudget(DEFAULT_PRESET));", body)
        self.assertIn("else if (!info.setup) // Custom (and Lightest) keep their values: lowered to what the sliders "
                      "reach, never raised Object.assign(settings, { vram: Math.min(settings.vram, +vram.max), "
                      "ram: Math.min(settings.ram, +ram.max) });", body)
        self.assertEqual(body.count("presetBudget("), 2)

    def test_setup_mode_neither_lowers_nor_saves_a_budget(self):
        # External review 5, P2-7: in setup mode the totals are server.SETUP_DEFAULTS (6 / 16
        # GiB), placeholders. A saved 10 / 24 GiB was lowered to them and saved at once: the
        # profile measured, the page loaded again with 6 / 16. Clamped and saved only with
        # the measured totals (the page loads again when the engine starts).
        body = re.sub(r"\s+", " ", function("start"))
        self.assertIn("else if (!info.setup) // Custom", body)
        self.assertIn("if (!info.setup) save();", body)
        self.assertEqual(body.count("save()"), 1)
        self.assertIn("if (previous && previous.engine === false && state.engine) { location.reload(); return; }",
                      function("onState"))
        self.assertEqual((server.SETUP_DEFAULTS["device_total_gib"], server.SETUP_DEFAULTS["ram_total_gib"]), (6.0, 16.0))

    def test_a_later_budget_edit_drops_a_pending_preset(self):
        # Fastest, then the RAM slider lowered while /api/defaults answers: the answer must
        # not put Fastest's larger budget back.
        choose = function("choosePreset")
        self.assertRegex(choose, r"^async function choosePreset\(name\) \{\s+const seq = \+\+presetSeq;")
        asked = choose.index('await api("/api/defaults")')
        stale = choose.index("if (seq !== presetSeq) return;")
        self.assertLess(asked, stale)
        self.assertLess(stale, choose.index("info.defaults = defaults;"))
        self.assertLess(stale, choose.index("change({ preset: name, ...presetBudget(name) });"))
        change = function("change")
        bump = change.index('if ("vram" in patch || "ram" in patch || "preset" in patch) presetSeq++;')
        self.assertLess(bump, change.index("Object.assign(settings, patch)"))
        # Every edit of the budget goes through change(): no other code writes the values,
        # but the start and the Lightest preset's own rounding.
        text = script()
        self.assertEqual(re.findall(r"settings\.(?:vram|ram) = (?!=)", text), [])
        writers = {name for name in re.findall(r"^\s*(?:async )?function (\w+)\(", text, re.M)
                   if "Object.assign(settings" in function(name)}
        self.assertEqual(writers, {"change", "followLightest", "start"})
        for slider in ("vram", "ram"):
            self.assertIn(f'$("{slider}").addEventListener("input", (e) => change({{ {slider}: ', text)

    def test_the_end_of_the_warm_up_plans_again(self):
        # A page opened during the warm-up got a plan with the graph's start priced (or one
        # that avoided ConvRot): once the warm-up is over the estimate is planned again.
        self.assertIn("if (previous ? previous.warming && !state.warming : !state.warming) schedulePlan();",
                      function("onState"))


class Submission(unittest.TestCase):
    """External review 5, P1-2: Lightest chosen and Generate pressed at once sent the previous
    budget (the preset's name changes at the click, its limits come with later plans). Generate
    sends only the settings of the plan on screen, once no preset is still setting them. Read
    from the script's text here; run by Node in ``PageScript``."""

    def test_a_plan_is_for_the_preset_size_mode_and_budgets(self):
        key = function("planKey")
        for name in ("preset", "width", "height", "mode", "vram", "ram"):
            self.assertIn(f"settings.{name}", key)
        self.assertIn("return Boolean(plan) && plan.key === planKey() && presetBusy !== presetSeq;",
                      function("planCurrent"))

    def test_generate_sends_only_the_current_plan(self):
        # The button and Ctrl+Enter both call generate().
        self.assertRegex(function("generate"), r'^async function generate\(\) \{\s+'
                                               r'if \(\$\("generate"\)\.disabled \|\| !planCurrent\(\)\) return;')
        self.assertIn('$("generate").onclick = generate;', script())
        self.assertIn("if (e.key === \"Enter\" && (e.ctrlKey || e.metaKey) && $(\"models\").hidden) "
                      "{ e.preventDefault(); generate(); }", script())
        estimate = function("renderEstimate")
        self.assertIn('if (!current) { box.className = "estimate waiting"; box.textContent = "Planning…"; '
                      "generate.disabled = true; return; }", estimate)
        self.assertLess(estimate.index("const current = planCurrent();"), estimate.index("generate.disabled = false;"))

    def test_a_preset_waits_from_its_click(self):
        choose = function("choosePreset")
        busy = choose.index("presetBusy = seq; renderEstimate();")
        self.assertLess(choose.index('if (name === "custom")'), busy)
        self.assertLess(busy, choose.index('await api("/api/defaults")'))
        self.assertLess(busy, choose.index('} else change({ preset: name });'))
        self.assertIn("if (replan) { renderEstimate(); schedulePlan(); }", function("change"))

    def test_lightest_is_planned_once_it_has_set_both_limits(self):
        update = re.sub(r"\s+", " ", function("updatePlan"))
        self.assertIn("const seq = ++planSeq, key = planKey();", update)
        follow = update.index('if (settings.preset === "lightest" && followLightest()) { render(); renderEstimate(); return; }')
        self.assertLess(follow, update.index("plan = answer; plan.key = key;"))

    def test_a_ceiling_is_rounded_down(self):
        # P3-1: 4.03 GiB free offered "Use 4.1 GiB of VRAM", refused again.
        fix = function("fixFor")
        self.assertIn("const ceiling = need < asked[which];", fix)
        self.assertIn("(ceiling ? Math.floor(need / step + 1e-9) : Math.ceil(need / step))", fix)
        self.assertIn("if (ceiling && value > need) value = +fmt(value - step);", fix)
        self.assertIn("fixFor(plan, settings)", function("renderEstimate"))


def node():
    """Node, to run the page's script: $ZIC_NODE, the PATH, or nvm's (the VAST has it there)."""
    found = os.environ.get("ZIC_NODE") or shutil.which("node")
    if found:
        return found
    for pattern in ("/opt/nvm/versions/node/*/bin/node", os.path.expanduser("~/.nvm/versions/node/*/bin/node")):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]
    return None


class PageScript(unittest.TestCase):
    """The page's script run by Node (``tests/page_harness.js``: a small fake DOM, a fake
    server whose answers are held and released), for what its text alone cannot show. Skipped
    without Node; ``Submission`` and ``Budgets`` read the same rules from the text."""

    @classmethod
    def setUpClass(cls):
        cls.node = node()
        if cls.node is None:
            raise unittest.SkipTest("no Node to run the page's script")

    def scenario(self, name):
        done = subprocess.run([self.node, str(ROOT / "tests" / "page_harness.js"),
                               str(ROOT / "zimage_consumer" / "ui" / "index.html"), name],
                              capture_output=True, text=True, timeout=60, encoding="utf-8")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return json.loads(done.stdout)

    def assertWaited(self, steps):
        for step in steps:
            self.assertTrue(step["disabled"], step)
            self.assertEqual(step["estimate"], "Planning…", step)

    def test_lightest_answered_late(self):
        # From Custom 5.5 / 14 GiB. Lightest's minimum here: 2.03 GiB of VRAM, 3.2 of RAM, so
        # 2.1 (its first plan), then 3.5 (its second), then a third plan that moves nothing.
        seen = self.scenario("lightest")
        loaded, *waiting, ready = seen["steps"]
        self.assertFalse(loaded["disabled"])
        self.assertEqual((loaded["vram"], loaded["ram"]), (5.5, 14))
        self.assertEqual([s["label"] for s in waiting], ["clicked", "asked", "answer 1", "answer 2"])
        self.assertWaited(waiting)
        self.assertEqual((waiting[2]["vram"], waiting[2]["ram"]), (2.1, 14))  # one limit set, not both
        self.assertFalse(ready["disabled"])
        self.assertEqual(seen["early"], [])  # the button and Ctrl+Enter, at every step: nothing sent
        self.assertEqual([(p["vram_gib"], p["ram_gib"]) for p in seen["sent"]], [(2.1, 3.5)])

    def test_fastest_answered_late(self):
        seen = self.scenario("fastest")
        loaded, *waiting, ready = seen["steps"]
        self.assertEqual([s["label"] for s in waiting], ["clicked", "defaults"])
        self.assertWaited(waiting)
        self.assertEqual((waiting[0]["vram"], waiting[0]["ram"]), (3, 4))  # the free memory not read yet
        self.assertFalse(ready["disabled"])
        self.assertEqual(seen["early"], [])
        self.assertEqual([(p["vram_gib"], p["ram_gib"]) for p in seen["sent"]], [(5.5, 7.5)])

    def test_the_vram_fix(self):
        seen = self.scenario("fix")
        self.assertEqual(seen["ceiling"]["label"], "Use 4.0 GiB of VRAM")  # 4.03 GiB free
        self.assertEqual(seen["exact_ceiling"]["value"], 4.1)  # 4.1 GiB free: 4.1 is not above it
        self.assertEqual(seen["minimum"]["label"], "Use 4.1 GiB of VRAM")  # 4.03 GiB needed
        self.assertIsNone(seen["below_least"])  # free, less than this size needs (2.03): no fix
        self.assertIsNone(seen["above_slider"])

    def test_setup_mode_keeps_a_saved_budget(self):
        seen = self.scenario("setup")
        self.assertTrue(seen["unchanged"], seen["stored"])
        self.assertEqual(seen["budget"], {"preset": "custom", "vram": 10, "ram": 24})
        # Measured (12 / 32 GiB): the same budget kept, and now saved as Custom.
        seen = self.scenario("measured")
        self.assertEqual(seen["budget"], {"preset": "custom", "vram": 10, "ram": 24})
        self.assertEqual((seen["stored"]["preset"], seen["stored"]["vram"], seen["stored"]["ram"]), ("custom", 10, 24))


class Preview(unittest.TestCase):
    """The preview plans as the real engine does, from the tests' inventories, without CUDA."""

    def setUp(self):
        self.engine = ui_preview.preview_engine(vram_free_gib=5.7, ram_available_gib=8.5, ram_total_gib=15.7)
        self.addCleanup(shutil.rmtree, self.engine.root, True)
        app = ui_preview.PreviewApp(self.engine, self.engine.root / "outputs")
        self.httpd = server.Server(("127.0.0.1", 0), server.Handler)
        self.port = self.httpd.server_address[1]
        patch = mock.patch.multiple(server.Handler, app=app, hosts={f"127.0.0.1:{self.port}"})
        patch.start()
        self.addCleanup(patch.stop)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            connection.request(method, path, None if body is None else json.dumps(body),
                               {} if body is None else {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_info_names_the_profile_not_this_computer(self):
        status, info = self.ask("GET", "/api/info")
        self.assertEqual(status, 200)
        self.assertEqual(info["machine"], "laptop")
        self.assertEqual(info["device"], ui_preview.PreviewApp.device)
        self.assertEqual(info["defaults"], {"vram_gib": 5.5, "ram_gib": 7.5, "device_total_gib": 6.0,
                                            "ram_total_gib": 15.7, "ram_available_gib": 8.5})

    def test_plans_in_both_modes(self):
        for mode in ("exact", "performance"):
            status, answer = self.ask("POST", "/api/plan", {"prompt": "a red fox in fresh snow", "width": 1024,
                                                            "height": 1024, "vram_gib": 4.0, "ram_gib": 6.0,
                                                            "mode": mode})
            self.assertEqual(status, 200)
            self.assertTrue(answer["ok"], answer.get("reason"))
            self.assertEqual(answer["exact"], mode == "exact")
            self.assertIn("vram", answer["minimum"])
            self.assertIn("ram", answer["minimum"])
        self.assertEqual(answer["profile"]["dit"], "convrot")
        self.assertGreater(answer["seconds"]["compile"], 0)  # nothing compiled in the preview

    def test_compiled_prices_the_installed_graph(self):
        # --compiled: the graph is in the inductor's cache under the key the planner looks
        # for (budget.COMPILED_GRAPH), so the first image pays the cached price, not a compile.
        request = {"prompt": "a red fox in fresh snow", "width": 1024, "height": 1024, "vram_gib": 4.0, "ram_gib": 6.0,
                   "mode": "performance"}
        machine = self.engine.machine
        compiled = ui_preview.preview_engine(vram_free_gib=5.7, ram_available_gib=8.5, ram_total_gib=15.7,
                                             compiled=True)
        self.addCleanup(shutil.rmtree, compiled.root, True)
        cold = ui_preview.PreviewApp(self.engine, self.engine.root / "outputs").plan(request)
        warm = ui_preview.PreviewApp(compiled, compiled.root / "outputs").plan(request)
        self.assertEqual(cold["profile"]["dit"], "convrot")
        self.assertEqual(warm["profile"]["dit"], "convrot")
        self.assertAlmostEqual(cold["seconds"]["compile"], machine.compile_s + machine.compile_start_s, places=1)
        self.assertAlmostEqual(warm["seconds"]["compile"], machine.compile_cached_s + machine.compile_start_s, places=1)
        self.assertLess(warm["seconds"]["compile"], cold["seconds"]["compile"])

    def test_images_are_refused(self):
        status, answer = self.ask("POST", "/api/generate", {"prompt": "a cat", "width": 512, "height": 512, "seed": 1,
                                                            "vram_gib": 4.0, "ram_gib": 6.0, "mode": "exact"})
        self.assertEqual(status, 409)
        self.assertIn("planner preview", answer["error"])

    def test_no_cuda(self):
        # In a process of its own: another test of this one may have initialized CUDA.
        code = "\n".join([
            "import sys, torch",
            f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'tools')!r}]",
            "import ui_preview",
            "engine = ui_preview.preview_engine()",
            "app = ui_preview.PreviewApp(engine, engine.root / 'outputs')",
            "app.info(); engine.defaults()",
            "app.plan({'prompt': 'a cat', 'width': 512, 'height': 512, 'vram_gib': 4.0, 'ram_gib': 6.0, "
            "'mode': 'performance'})",
            "print('cuda', torch.cuda.is_initialized())"])
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn("cuda False", done.stdout)


class PreviewState(unittest.TestCase):
    """``GET /preview/state?settings=JSON`` writes the settings into an inline script: they
    come from the URL, so a link must not be able to close the script and run its own in the
    preview's origin (which serves the image history)."""

    def setUp(self):
        self.engine = ui_preview.preview_engine(vram_free_gib=5.7, ram_available_gib=8.5, ram_total_gib=15.7)
        self.addCleanup(shutil.rmtree, self.engine.root, True)
        app = ui_preview.PreviewApp(self.engine, self.engine.root / "outputs")
        self.httpd = server.Server(("127.0.0.1", 0), ui_preview.PreviewHandler)
        self.port = self.httpd.server_address[1]
        patch = mock.patch.multiple(ui_preview.PreviewHandler, app=app, hosts={f"127.0.0.1:{self.port}"})
        patch.start()
        self.addCleanup(patch.stop)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def page(self, settings):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            query = urllib.parse.urlencode({"settings": json.dumps(settings, ensure_ascii=False), "advanced": "1"})
            connection.request("GET", f"/preview/state?{query}")
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def test_settings_cannot_end_the_script(self):
        settings = {"prompt": "</script><script>alert(document.domain)</script><!-- & \u2028\u2029 é", "width": 512}
        status, page = self.page(settings)
        self.assertEqual(status, 200)
        self.assertEqual(page.count("<script>"), 1)
        self.assertEqual(page.count("</script>"), 1)
        self.assertTrue(page.endswith("</script>"))
        for text in ("<!--", "alert(document.domain)</", "&", "\u2028", "\u2029"):
            self.assertNotIn(text, page)
        # The page still stores the same settings: the escapes are a JSON string literal's.
        head = "localStorage.setItem('zic.settings', "
        literal = page[page.index(head) + len(head):page.index(");localStorage")]
        self.assertEqual(json.loads(json.loads(literal)), settings)
        self.assertIn("localStorage.setItem('zic.advanced', '1');", page)

    def test_delay_holds_the_plan_and_the_free_memory(self):
        # --delay: to watch the page wait for a late answer (external review 5, P1-2).
        ui_preview.PreviewHandler.app.delay = 0.4
        for method, path, body in (("GET", "/api/defaults", None),
                                   ("POST", "/api/plan", {"prompt": "a cat", "width": 512, "height": 512,
                                                          "vram_gib": 4.0, "ram_gib": 6.0, "mode": "exact"})):
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
            try:
                began = time.monotonic()
                connection.request(method, path, None if body is None else json.dumps(body),
                                   {} if body is None else {"Content-Type": "application/json"})
                response = connection.getresponse()
                response.read()
                self.assertEqual(response.status, 200, path)
                self.assertGreaterEqual(time.monotonic() - began, 0.4, path)
            finally:
                connection.close()


if __name__ == "__main__":
    unittest.main()
