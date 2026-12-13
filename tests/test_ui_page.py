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
        # A preset it does not know (the fresh review of round 2) is read the same way.
        load = text.index('const stored = isObject(fromTab.settings) ? fromTab.settings : readObject(shared, "zic.settings");')
        migrate = text.index('if (!PRESETS[stored.preset]) stored.preset = Number.isFinite(stored.vram) && '
                             'Number.isFinite(stored.ram) ? "custom" : DEFAULT_PRESET;')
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
        self.assertIn("if (previous && previous.engine === false && state.engine) { reloadPage(); return; }",
                      function("onState"))
        self.assertEqual((server.SETUP_DEFAULTS["device_total_gib"], server.SETUP_DEFAULTS["ram_total_gib"]), (6.0, 16.0))

    def test_a_later_budget_edit_drops_a_pending_preset(self):
        # Fastest, then the RAM slider lowered (Custom) while /api/defaults answers: the
        # answer must not put Fastest's larger budget back.
        choose = function("choosePreset")
        asked = choose.index('await ask("/api/defaults")')
        stale = choose.index("if (!mine()) return;")
        self.assertLess(asked, stale)
        self.assertLess(stale, choose.index("change(presetBudget(name));"))
        # Every edit of the settings goes through change(), but the start's, before the
        # first plan: no other code writes them.
        text = script()
        # The saved preset is checked on what was read, before the settings exist.
        self.assertEqual(re.findall(r"settings\.(?:prompt|width|height|mode|preset|vram|ram) = (?!=)", text), [])
        self.assertIn('if (!PRESETS[stored.preset]) stored.preset = Number.isFinite(stored.vram) && '
                      'Number.isFinite(stored.ram) ? "custom" : DEFAULT_PRESET;', text)
        writers = {name for name in re.findall(r"^\s*(?:async )?function (\w+)\(", text, re.M)
                   if "Object.assign(settings" in function(name)}
        self.assertEqual(writers, {"change", "start"})
        for slider in ("vram", "ram"):
            self.assertIn(f'$("{slider}").addEventListener("input", (e) => change({{ {slider}: ', text)

    def test_the_end_of_the_warm_up_plans_again(self):
        # A page opened during the warm-up got a plan with the graph's start priced (or one
        # that avoided ConvRot): once the warm-up is over the estimate is planned again.
        self.assertIn("if (previous ? previous.warming && !state.warming : !state.warming) schedulePlan();",
                      function("onState"))


class Submission(unittest.TestCase):
    """Generate's one rule (external reviews 5 and 6): the button and Ctrl+Enter send the
    inputs only when the plan applied last answers exactly them and nothing is on its way.
    Every input is a new revision (change); an answer asked for an older one is dropped before
    it touches anything. Read from the script's text here; run by Node in ``PageScript``."""

    def test_one_rule_for_both_ways(self):
        self.assertIn("return Boolean(plan) && plan.rev === inputsRev && asking === 0 && planTimer === null && !imageMissing();",
                      function("planCurrent"))
        self.assertIn("return planCurrent() && plan.ok;", function("canGenerate"))
        self.assertRegex(function("generate"),
                         r'^async function generate\(\) \{\s+if \(!commitFields\(\)\) return;[^\n]*\n\s+if \(!canGenerate\(\)\) return;')
        self.assertIn('$("generate").onclick = generate;', script())
        self.assertIn("if (e.key === \"Enter\" && (e.ctrlKey || e.metaKey) && $(\"models\").hidden) "
                      "{ e.preventDefault(); generate(); }", script())
        self.assertIn('$("generate").disabled = !canGenerate();', function("renderEstimate"))
        # The old special cases are gone, not layered under the rule.
        for old in ("planKey", "presetSeq", "presetBusy", "planAfter", "fasterSeq"):
            self.assertNotIn(old, script())

    def test_every_input_is_a_revision(self):
        change = function("change")
        self.assertIn("if (replan) { inputsRev++; lightestRounds = 0; faster = null; }", change)
        self.assertIn("if (replan) schedulePlan(delay);", change)
        self.assertEqual(script().count("inputsRev++"), 1)
        # The only keys that do not replan, decided in change() from the patch: the seed and its
        # checkbox (no plan depends on them), the other tabs' sizes, and the image tab's own while
        # another is open. No caller passes a flag.
        self.assertIn('const UNPLANNED = ["seed", "newSeed", "sizes"], IMAGE_ONLY = ["image", "madeFrom", "strength"];', script())
        self.assertIn("const replan = Object.keys(patch).some((k) => !UNPLANNED.includes(k) && (fromImage() || !IMAGE_ONLY.includes(k)));", change)
        self.assertEqual(re.findall(r"change\([^;]*, (?:true|false)\)", script()), [])
        self.assertIn('$("prompt").addEventListener("input", (e) => change({ prompt: e.target.value }));', script())
        choose = function("choosePreset")
        self.assertLess(choose.index("change({ preset: name });"), choose.index('if (name === "custom"'))
        self.assertIn("change(patch, 0);", function("followLightest"))

    def test_only_change_writes_the_controls(self):
        # External review 7, P1: render() wrote the saved width, height and seed back into their
        # fields, over what was being typed, before Generate read them. The controls are written
        # by showControls() alone, from change() (the keys it was given) and once at the start.
        text = script()
        self.assertEqual(re.findall(r"\.(?:value|checked) = ", text), [])
        self.assertIn("if (control[property] !== value) control[property] = value;", function("showControls"))
        self.assertNotIn("showControls", function("render"))
        self.assertNotIn("control", function("render"))
        callers = {name for name in re.findall(r"^\s*(?:async )?function (\w+)\(", text, re.M)
                   if "showControls(" in function(name) and name != "showControls"}
        self.assertEqual(callers, {"change", "start"})
        self.assertIn("showControls(patch, texts);", function("change"))
        # Generate reads every field, and an invalid one stops it.
        self.assertIn('const FIELDS = ["prompt", "width", "height", "seed"];', text)
        self.assertIn("for (const id of FIELDS) if (!commitField(id))", function("commitFields"))
        self.assertIn("if (value === null) { toast(FIELD_ERRORS[id]); return false; }", function("commitField"))

    def test_only_a_click_labels_a_preset_that_follows_the_free_memory(self):
        # External review 7, round 2 (P2-A): "Use these settings" and a failed read labelled a
        # budget Fastest or Balanced when it equalled theirs (presetOf), and the next load read
        # the free memory for that label and raised the budget. Their label comes from a click
        # (choosePreset) alone, and the first visit's default (DEFAULT_PRESET); the page's other
        # budgets are Custom (or Lightest's own).
        text = re.sub(r"//[^\n]*", "", script())  # the code, not its comments
        self.assertNotIn("presetOf", text)
        self.assertEqual(re.findall(r'preset: "(?:fastest|balanced)"', text), [])
        self.assertEqual(re.findall(r"preset: (?!name\b|DEFAULT_PRESET\b|\"custom\"|\"lightest\")[^\s,}]+", text), [])
        self.assertIn("change({ preset: name });", function("choosePreset"))
        self.assertIn('if (mine()) { change({ preset: "custom" });', function("choosePreset"))

    def test_a_reload_takes_each_field_on_its_own(self):
        # External review 7, round 2 (P2-B): reloadPage() took the fields with commitFields(),
        # which stops at the first one not valid: a seed typed after a width not valid was lost.
        # Each is taken on its own; one not valid is kept as typed for this tab and shown again.
        # The fresh reviews of round 2: every tab loads again on the same event, and another
        # tab's save could land between this tab's and its new page's read; what was typed while
        # the reload was on its way, or before an F5, was lost. The fields are taken as the page
        # is left (pagehide), into this tab's own copy, which every save() keeps too, and a load
        # of this tab takes that copy first.
        # External review 8 (P2-2): an answer's save() while the tab was hidden wrote the copy
        # without the texts keepTab() had kept. save() is the copy's one writer, with the texts.
        keep = function("keepTab")
        self.assertNotIn("commitFields", keep)
        self.assertIn("for (const id of FIELDS) if (fieldValue(id) !== null) commitField(id);", keep)
        self.assertNotIn("writeStore", keep)
        self.assertIn("for (const id of FIELDS) if (fieldValue(id) === null) texts[id] = $(id).value;", function("save"))
        self.assertIn("writeStore(tab, TAB, JSON.stringify({ settings, texts }));", function("save"))
        self.assertEqual(script().count("writeStore(tab, TAB,"), 1)
        self.assertIn('addEventListener("pagehide", keepTab);', script())
        # A tab discarded or killed while hidden gets no pagehide (the third fresh review).
        self.assertIn('document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") keepTab(); });',
                      script())
        self.assertEqual(function("reloadPage"), "function reloadPage() { location.reload(); }")
        self.assertIn("showControls(settings, keptTexts);", script())
        self.assertIn('const stored = isObject(fromTab.settings) ? fromTab.settings : readObject(shared, "zic.settings");',
                      script())

    def test_the_storage_is_read_and_written_in_one_place(self):
        # The fresh review of round 2: a write the browser refused (its storage full) threw out of
        # change() after the settings had changed and before the new revision, so the old plan
        # still answered and Generate sent an unplanned prompt; a damaged value stopped the page.
        text = re.sub(r"//[^\n]*", "", script())
        self.assertEqual(re.findall(r"(?:localStorage|sessionStorage)\.", text), [])
        self.assertIn("try { if (text === null) store().removeItem(key); else store().setItem(key, text); }\n  catch (error)",
                      function("writeStore"))
        self.assertIn("try { return store().getItem(key); } catch (error) { return null; }", function("readStore"))
        self.assertIn("return isObject(value) ? value : {};", function("readObject"))
        self.assertIn('writeStore(shared, "zic.settings", JSON.stringify(settings));', function("save"))
        self.assertIn("markField(key, fieldValue(key) !== null);", function("showControls"))

    def test_a_replaced_budget_drops_a_preset_read(self):
        # External review 7, P2-1: only choosePreset advanced presetRead, so "Use these settings"
        # left a Fastest read on its way entitled to raise the budget it restored. Every budget
        # replaced goes through change(), which alone advances budgetRev.
        self.assertEqual(script().count("budgetRev++"), 1)
        self.assertIn('if (["preset", "vram", "ram"].some((k) => k in patch)) budgetRev++;', function("change"))
        choose = re.sub(r"\s+", " ", function("choosePreset"))
        self.assertIn("const read = budgetRev, mine = () => read === budgetRev;", choose)
        self.assertLess(choose.index("change({ preset: name });"), choose.index("const read = budgetRev"))
        self.assertIn('if (name === "custom" || name === "lightest" || !info) return;', choose)

    def test_an_older_answer_touches_nothing(self):
        update = re.sub(r"\s+", " ", function("updatePlan"))
        self.assertIn("const asked = planAsked = new AbortController(), rev = inputsRev, madeFrom = settings.madeFrom;", update)
        drop = update.index("if (asked !== planAsked || rev !== inputsRev) return;")
        self.assertLess(drop, update.index("minimum = answer.minimum"))
        self.assertIn('answer = await ask("/api/plan", request(), asked.signal);', update)
        self.assertIn("asking++; renderEstimate();", function("ask"))
        self.assertIn("finally { asking--; renderEstimate(); }", function("ask"))

    def test_a_ceiling_is_rounded_down(self):
        # P3-1: 4.03 GiB free offered "Use 4.1 GiB of VRAM", refused again.
        fix = function("fixFor")
        self.assertIn("const ceiling = need < asked[which];", fix)
        self.assertIn("(ceiling ? Math.floor(need / step + 1e-9) : Math.ceil(need / step))", fix)
        self.assertIn("if (ceiling && value > need) value = +fmt(value - step);", fix)
        self.assertIn("fixFor(plan, settings)", function("renderEstimate"))

    def test_the_compile_line_says_why(self):
        # External review 6, P3-3: every stale compile read "PyTorch or Triton changed".
        self.assertIn('const ksub = el("div", "sub", compileNote(k));', script())
        self.assertIn('typeof k.reason === "string" && k.reason ?', function("compileNote"))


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
                              capture_output=True, text=True, timeout=300, encoding="utf-8")
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return json.loads(done.stdout)

    def test_every_input_answered_late_or_crossed(self):
        # Every input of the page (tests/page_harness.js, INPUT_ROWS) x its answers late, or
        # crossed (an answer for older inputs inside the pause before the next plan, the rest
        # newest first), or late and the page loaded again with more memory free (round 2,
        # P2-A) x both ways of generating, tried at every step. Every request sent must be what
        # the plan on screen answered, with nothing on its way; an older answer may move
        # nothing; once every answer has come, both ways send the input's request. Loaded
        # again, Fastest clicked reads the free memory again; every other budget stays.
        seen = self.scenario("inputs")
        self.assertEqual(len(seen["cases"]), 3 * len(seen["wants"]))
        for case in seen["cases"]:
            want = dict(seen["wants"][case["row"]])
            with self.subTest(row=case["row"], timing=case["timing"]):
                for post in case["during"] + case["sent"]:
                    self.assertEqual(post["wrong"], [], post)
                self.assertEqual([s for s in case["steps"] if s.get("wrong")], [])
                if not want.pop("sent", True):
                    self.assertEqual(case["sent"], [])
                    continue
                self.assertEqual([p["way"] for p in case["sent"]], ["button", "keys"], case["steps"])
                prompt, preset = want.pop("prompt", None), want.pop("preset", None)
                if preset:
                    self.assertEqual(case["budget"]["preset"], preset)
                if case["timing"] == "reloaded" and preset == "fastest":
                    want.update(vram_gib=seen["more"]["vram_gib"], ram_gib=seen["more"]["ram_gib"])
                if prompt and case["timing"] == "late":  # crossed: the prompt typed again after it
                    self.assertEqual(case["prompt"], prompt)
                for post in case["sent"]:
                    self.assertEqual(post["prompt"], case["prompt"])
                    for key, value in want.items():
                        self.assertEqual(post[key], value, (key, post))

    def test_what_is_typed_is_sent_or_stops_generate(self):
        # External review 7, P1: a seed typed (or a width) and not left, the page drawn again
        # (a plan's answer, a Models poll, an image done), then Generate: the old value was sent.
        # Every edit x every redraw x answers held or not, each way of generating first in
        # turn: nothing typed is drawn over, every request sent carries what was typed, and a
        # field that is not valid sends nothing (it is said and marked).
        seen = self.scenario("typed")
        self.assertEqual(len(seen["cases"]), len(seen["edits"]) * 3 * 2)
        for case in seen["cases"]:
            want = seen["edits"][case["edit"]]
            with self.subTest(edit=case["edit"], redraw=case["redraw"], timing=case["timing"], first=case["first"]):
                self.assertEqual(case["overwritten"], [])
                for post in case["posts"]:
                    self.assertEqual(post["wrong"], [], post)
                if case["invalid"]:
                    self.assertEqual(case["posts"], [])
                    self.assertTrue(case["marked"])
                    self.assertTrue(case["toast"].startswith(f"The {case['invalid']} is "), case["toast"])
                    continue
                self.assertEqual([p["way"] for p in case["sent"]], ["button", "keys"])
                for post in case["sent"]:
                    for key, value in want.get("every", {}).items():
                        self.assertEqual(post[key], value, (key, post))
                for key, value in want.get("first", {}).items():
                    self.assertEqual(case["posts"][0][key], value, (key, case["posts"][0]))
                if case["newSeed"]:  # a new seed for each image
                    seeds = [p["seed"] for p in case["posts"]]
                    self.assertEqual(len(set(seeds)), len(seeds), seeds)

    def test_generate_waits_for_the_input_image_chosen_last(self):
        # External review of 0.3.0, P1-1: a photo picked and Generate pressed at once sent the
        # image before it, an older upload that ended last replaced the newer one, and the
        # start's check of a lost image removed one just chosen. P2-2: "Use these settings" of a
        # result made from A kept B. Every way the input image and the tab change (IMAGE_ROWS) x
        # the order of the answers, or a reload after or before them, x both ways of generating, tried at
        # every step: every request sent is the one the plan on screen answered, of the image
        # chosen last in the image tab and of none in the text tab, or none is sent.
        seen = self.scenario("images")
        self.assertEqual(len(seen["cases"]), 5 * len(seen["wants"]))
        for case in seen["cases"]:
            want = dict(seen["wants"][case["row"]])
            none = want.pop("none")
            with self.subTest(row=case["row"], timing=case["timing"]):
                for post in case["during"] + case["sent"]:
                    self.assertEqual(post["wrong"], [], post)
                if case["cut"]:  # external review of 034d0bb, P1: the image before came back
                    self.assertEqual((case["sent"], case["button"]), ([], None))
                    self.assertIn("hoose th", case["estimate"])
                    continue
                self.assertEqual(case["button"], seen["buttons"][case["row"]])
                if not want.pop("sent", True):
                    self.assertEqual(case["sent"], [])
                    self.assertIn(seen["says"][case["row"]], case["estimate"])
                    continue
                self.assertEqual([p["way"] for p in case["sent"]], ["button", "keys"], case["steps"])
                for post in case["sent"]:
                    self.assertEqual({key: post.get(key) for key in want}, want)
                    self.assertEqual([key for key in none if key in post], [])
        toasts = {case["row"]: case["toast"] for case in seen["cases"] if case["timing"] == "late"}
        self.assertEqual(toasts["an upload that fails"], "cannot read the input image")
        self.assertIn("64 MB", toasts["a file too large"])
        self.assertIn("no longer on the server", toasts["an image the server lost"])
        # A button about the image only when the image is why the settings were refused.
        self.assertEqual(seen["other"], {"estimate": "no answer", "button": False})

    def test_the_tabs(self):
        # Image to image has its own tab: the text tab shows and waits for nothing of the input
        # image, the image tab with no image plans and sends nothing.
        seen = self.scenario("tabs")
        text, image = [["Text to image", "true", 0], ["Image to image", "false", -1]], \
                      [["Text to image", "false", -1], ["Image to image", "true", 0]]
        self.assertEqual((seen["text"]["tabs"], seen["text"]["input"], seen["text"]["disabled"]), (text, False, False))
        empty = seen["empty"]
        self.assertEqual((empty["tabs"], empty["input"], empty["drop"], empty["preview"]), (image, True, True, False))
        self.assertEqual((empty["estimate"], empty["disabled"], empty["plans"]), ("Choose the image to start from.", True, 0))
        self.assertEqual((seen["image"]["drop"], seen["image"]["preview"], seen["image"]["disabled"]), (False, True, False))
        self.assertEqual(seen["pending"], {"waiting": True, "free": True, "during": 2, "after": 4, "plans": 0, "wrong": [],
                                           "image": "B", "sizes": '{"text":["1024","1024"],"image":[512,768]}', "width": 1024})
        self.assertEqual(seen["plan"], {"free": True, "estimate": "Estimated time"})
        self.assertEqual((seen["reloaded"]["tabs"], seen["reloaded"]["sent"], seen["reloaded"]["estimate"]),
                         (image, [], "Choose the image to start from."))
        self.assertIsNone(seen["full"])
        # The page before the tabs saved an image and no tab.
        self.assertEqual(seen["saved"], {"an image, no tab": ["image", False, False], "no image, no tab": ["text", True, False],
                                         "a tab unknown": ["text", True, False], "sizes damaged": ["text", True, False]})

    def test_generate_does_not_wait_for_the_comparison(self):
        # External review 7, P2-11: the rule covers what can change the request or its
        # admission. The comparison with Fastest only offers a shortcut: held throughout, it
        # does not hold Generate, and its answer changes nothing sent.
        seen = self.scenario("comparison")
        self.assertGreaterEqual(seen["comparisons"], 1)
        for sent in (seen["sent"], seen["after"]):
            self.assertEqual([p["way"] for p in sent], ["button", "keys"])
            for post in sent:
                self.assertEqual(post["wrong"], [], post)
                self.assertEqual((post["prompt"], post["vram_gib"], post["ram_gib"]), ("a grey wolf at dusk", 4, 6))
        self.assertEqual(seen["budget"], {"preset": "balanced", "vram": 4, "ram": 6})

    def test_the_budget_waits_for_the_page_to_start(self):
        # External review 8 (P2-1): a slider moved while /api/info was on its way was replaced by
        # start() (both budgets Balanced's, under Custom: 6 GiB of RAM sent after 4 chosen). The
        # sliders and the presets are disabled until start() has set the budget. Each, tried
        # while /api/info is held, on a fresh page and with a budget saved: nothing is read or
        # changed, the budget is start()'s own, and a slider moved after is the budget sent.
        seen = self.scenario("early")
        self.assertEqual(len(seen["cases"]), 14)
        first = {c["saved"]: c["budget"] for c in seen["cases"] if c["action"] == "nothing"}
        self.assertEqual(first, {"none": {"preset": "balanced", "vram": 4, "ram": 6},
                                 "custom": {"preset": "custom", "vram": 3, "ram": 4}})
        for case in seen["cases"]:
            with self.subTest(saved=case["saved"], action=case["action"]):
                self.assertTrue(case["disabled"])
                self.assertTrue(case["enabled"])
                self.assertEqual(case["readsBefore"], 0)
                self.assertEqual(case["budget"], first[case["saved"]])
                self.assertEqual([p["way"] for p in case["sent"]], ["button", "keys"])
                self.assertEqual([p["way"] for p in case["after"]], ["button", "keys"])
                for post in case["sent"] + case["after"]:
                    self.assertEqual(post["wrong"], [], post)
                for post in case["after"]:
                    self.assertEqual(post["ram_gib"], 4)

    def test_an_answer_saved_while_hidden_keeps_the_texts(self):
        # External review 8 (P2-2): Fastest's read held, a width 770 typed, the tab hidden (its
        # texts kept), then the read's save() wrote this tab's copy without them: discarded and
        # loaded again, Ctrl+Enter sent 1024. Each answer that saves (a preset's read,
        # Lightest's plan) arrives between the hide and the discard: the texts come back marked,
        # a valid field typed with them is kept, and nothing is sent.
        seen = self.scenario("background")
        self.assertEqual(len(seen["cases"]), 9)
        for case in seen["cases"]:
            with self.subTest(action=case["action"], fill=case["fill"]):
                self.assertGreaterEqual(case["answers"], 1)
                self.assertEqual(case["sent"], [])
                for field, text in case["typed"].items():
                    self.assertEqual(case["shown"][field], text)
                self.assertEqual(sorted(case["marked"]), sorted(f for f, t in case["typed"].items() if t in ("770", "7x")))

    def test_a_reload_keeps_what_this_tab_typed(self):
        # The page loads again when its events come back or the engine starts. A width and a
        # seed typed and not left were lost (the saved 1024 and 42 sent), and another tab's
        # settings saved since were taken. reloadPage() takes the fields and saves this tab's.
        # Round 2 (P2-B): fields valid and not valid in any order, loaded once or twice: each
        # comes back as typed, the ones not valid marked; nothing is sent until they are put
        # right, then every field as typed.
        # The fresh reviews of round 2: another tab's settings (Fastest, another prompt, size
        # and seed) saved before the reload, or between this page left and its new page; fields
        # typed while the reload is on its way; the user's own F5. A field not valid comes back
        # in Advanced settings, opened.
        seen = self.scenario("reload")
        self.assertEqual(len(seen["cases"]), len(seen["mixes"]) * 4 * 3)
        for case in seen["cases"]:
            mix = seen["mixes"][case["mix"]]
            with self.subTest(mix=case["mix"], trigger=case["trigger"], other=case["other"]):
                self.assertEqual(case["loads"], 0 if case["trigger"] in ("F5", "discarded") else 2 if mix.get("twice") else 1)
                typed = {"prompt": "a grey wolf at dusk", "width": "1024", "height": "1024", "seed": "42",
                         **dict(mix["fill"]), **dict(mix.get("during", []))}
                self.assertEqual(case["shown"], typed)
                invalid = [id for id, _ in mix.get("fix", [])]
                self.assertEqual(case["marked"], invalid)
                self.assertEqual(case["budget"], {"preset": "custom", "vram": 3, "ram": 4})
                if invalid:
                    self.assertEqual(case["blocked"], [])
                    self.assertTrue(case["advancedOpen"])
                typed.update(dict(mix.get("fix", [])))
                self.assertEqual([p["way"] for p in case["sent"]], ["button", "keys"])
                for post in case["sent"]:
                    self.assertEqual(post["wrong"], [], post)
                    self.assertEqual((post["prompt"], post["width"], post["height"], post["seed"]),
                                     (typed["prompt"], int(typed["width"]), int(typed["height"]), typed["seed"]))

    def test_failed_answers(self):
        seen = self.scenario("failures")
        # Fastest chosen twice from Custom 3 / 4, the last read failed: the label said Fastest
        # over the Custom budget. The budget on screen stays, as Custom (round 2, P2-A: Fastest
        # and Balanced follow the free memory, so only a click gives their label).
        self.assertEqual(seen["crossed"]["budget"], {"preset": "custom", "vram": 3, "ram": 4})
        self.assertEqual(seen["balanced"]["budget"], {"preset": "custom", "vram": 4, "ram": 6})
        # Custom on Fastest's very budget, Balanced's read failed, the page loaded again with
        # more memory free: labelled Fastest, it was raised to 10.5 GiB of RAM.
        self.assertEqual(seen["reloaded"]["budget"], {"preset": "custom", "vram": 5.5, "ram": 7.5})
        for post in seen["reloaded"]["sent"]:
            self.assertEqual((post["vram_gib"], post["ram_gib"]), (5.5, 7.5))
        # The browser refuses every write to its storage: the prompt typed is still planned
        # (refused at 2.5 GiB), nothing is sent, nothing throws, and the page still loads again.
        self.assertEqual((seen["full"]["sent"], seen["full"]["thrown"], seen["full"]["loadsAgain"]), ([], None, 1))
        self.assertIn("Does not fit", seen["full"]["estimate"])
        for case in (seen["crossed"], seen["balanced"], seen["reloaded"]):
            self.assertEqual([p["way"] for p in case["sent"]], ["button", "keys"])
            for post in case["sent"]:
                self.assertEqual(post["wrong"], [], post)
        # The new-seed box on, seed 7 typed, the request refused: 7 comes back, and is sent next.
        refused = seen["refused"]
        self.assertEqual((refused["seed"], refused["toast"], refused["posts"]), ("7", "the queue is full", 0))
        self.assertEqual(refused["then"], [{"seed": "7", "wrong": []}])

    def test_damaged_saved_settings(self):
        # The fresh review of round 2: a saved value that is not an object stopped the page; a
        # preset it does not know took Balanced's name and raised the budget saved.
        seen = self.scenario("stored")
        for name in ("a number", "not JSON", "a list", "an unknown preset without a budget"):
            self.assertEqual(seen[name]["budget"], {"preset": "balanced", "vram": 4, "ram": 6}, name)
        self.assertEqual(seen["an unknown preset"], {"budget": {"preset": "custom", "vram": 3, "ram": 4}, "posts": 2})

    def test_a_models_task_plans_again(self):
        # Polls: busy, busy, idle (+1), idle, the engine's modes (+1), the compile (+1).
        counts = self.scenario("models")["counts"]
        self.assertEqual([b - a for a, b in zip(counts, counts[1:])], [0, 1, 0, 1, 1])

    def test_a_restarted_server_loads_the_page_again(self):
        self.assertEqual(self.scenario("restart"), {"before": 0, "after": 1})

    def test_the_compile_reason(self):
        seen = self.scenario("compile")
        self.assertTrue(seen["cleared"].startswith("The inductor's cache was cleared since the compile: compile again"))
        self.assertTrue(seen["unchecked"].startswith("The compile's check of every size did not finish: compile again"))
        self.assertTrue(seen["none"].startswith("PyTorch or Triton changed since the last compile: compile again"))
        self.assertTrue(seen["missing"].startswith("Not compiled yet"))
        self.assertTrue(seen["compiled"].startswith("ConvRot's blocks are compiled for this GPU"))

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
