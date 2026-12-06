"""The planner's inputs without the weights: the sizes of the units of the converted
snapshot (``data/inventory.json``, from ``budget.Inventory.from_snapshot``) and the
laptop's calibrated profile (``data/laptop-machine.json``, ``logs/laptop-calibrated3.json``
without its raw measurements). Regenerate the inventory when the snapshot's layout changes:

    inv = budget.Inventory.from_snapshot("models/Z-Image-Turbo")
    {"text": [asdict(u) for u in inv.text], ..., "vae_config": inv.vae_config}
"""

import json
from pathlib import Path

from zimage_consumer import budget

DATA = Path(__file__).resolve().parent / "data"


def inventory():
    data = json.loads((DATA / "inventory.json").read_text(encoding="utf-8"))

    def items(rows):
        return [budget.Item(**row) for row in rows]

    return budget.Inventory(items(data["text"]), items(data["dit"]), items(data["refiners"]),
                            budget.Item(**data["base"]), budget.Item(**data["vae"]), data["vae_config"])


def laptop():
    return budget.Machine.load(DATA / "laptop-machine.json")


def vast():
    """The VAST's calibrated profile (``logs/vast-calibrated5.json`` without its raw measurements)."""
    return budget.Machine.load(DATA / "vast-machine.json")
