"""The negative controls themselves (``tools/negative_controls.py``): each one's snippet must be
in its file exactly once, or the runner skips it ("SNIPPET NOT FOUND") and the regression it
puts back goes unchecked; and the README's count of them is theirs. (0.2.0's Codex review:
PC6's snippet had become two, and the README said 153 controls of 176.)"""

import os
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import negative_controls  # noqa: E402


class Snippets(unittest.TestCase):
    def test_every_snippet_is_in_its_file_once(self):
        wrong = []
        for name, file, old, new, tests in negative_controls.MUTATIONS:
            text = (ROOT / file).read_text(encoding="utf-8")
            olds, news = ([old], [new]) if isinstance(old, str) else (old, new)
            self.assertEqual(len(olds), len(news), name)
            wrong += [f"{name}: {text.count(o)} times in {file}" for o in olds if text.count(o) != 1]
        self.assertEqual(wrong, [])

    def test_names_are_unique(self):
        names = [m[0] for m in negative_controls.MUTATIONS]
        self.assertEqual(sorted(n for n in set(names) if names.count(n) > 1), [])


class Count(unittest.TestCase):
    def test_the_readme_counts_the_controls(self):
        # The README is not in the negative controls' copy of the tree: checked in the tree only.
        readme = ROOT / "README.md"
        if not readme.is_file():
            self.skipTest("no README.md (the negative controls' copy)")
        found = re.search(r"(\d+) negative controls \((\d+) on Windows\)", readme.read_text(encoding="utf-8"))
        self.assertIsNotNone(found, "README.md: 'N negative controls (M on Windows)'")
        # Each platform's own: R5 and ONLY["nt"] on Windows, ONLY["posix"] elsewhere.
        r5 = sum(1 for m in negative_controls.MUTATIONS if m[0].startswith("R5 SO_REUSEADDR"))
        only = negative_controls.ONLY
        common = len(negative_controls.MUTATIONS) - r5 - len(only["nt" if os.name == "nt" else "posix"])
        self.assertEqual((int(found[1]), int(found[2])), (common + len(only["posix"]), common + len(only["nt"]) + 1),
                         "README.md's count of negative controls: update it to the lists'")


if __name__ == "__main__":
    unittest.main()
