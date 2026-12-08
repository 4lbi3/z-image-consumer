"""The 0.2.0 request panel (docs/ui.md): what the page shows of this computer, its element
ids, and the planner-only preview (``tools/ui_preview.py``) used to look at it and to take
the README's screenshots without a GPU."""

import http.client
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import unittest
from unittest import mock

from zimage_consumer import server

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "zimage_consumer" / "ui" / "index.html").read_text(encoding="utf-8")
sys.path.insert(0, str(ROOT / "tools"))
import ui_preview  # noqa: E402


def script():
    return PAGE[PAGE.index("<script>"):PAGE.index("</script>")]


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


if __name__ == "__main__":
    unittest.main()
