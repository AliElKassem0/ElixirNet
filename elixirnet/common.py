"""Paths, arena constants and class-name helpers shared across the pipeline."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DETECTION_DATASET = DATA_DIR / "Clash-Royale-Detection-Dataset" / "images" / "part2"
REPLAY_DATASET = DATA_DIR / "Clash-Royale-Replay-Dataset"
YOLO_DIR = DATA_DIR / "yolo"
DECISION_DIR = DATA_DIR / "decision"
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "cr_v1" / "weights" / "best.pt"

GRID_W, GRID_H = 18, 32

NON_UNIT = {"clock", "emote", "text", "elixir", "selected",
            "evolution-symbol", "bar", "bar-level", "dirt"}


def is_unit(name: str) -> bool:
    """False for towers, health bars and HUD elements."""
    return not (name in NON_UNIT or "tower" in name or "-bar" in name)


def frame_index(path: Path) -> int:
    m = re.search(r"\d+", path.stem)
    return int(m.group()) if m else -1


def read_class_names(yaml_file: Path) -> dict[int, str]:
    """Parse the `  <id>: <name>` entries of a YOLO/KataCR config, skipping padding ids."""
    names = {}
    for line in yaml_file.read_text().splitlines():
        m = re.match(r"\s+(\d+):\s*(\S+)", line)
        if m and not m.group(2).startswith("pad"):
            names[int(m.group(1))] = m.group(2)
    return names


def load_class_names(search_dir: Path) -> dict[int, str]:
    candidates = [search_dir / "cr.yaml",
                  search_dir / "ClashRoyale_detection.yaml",
                  YOLO_DIR / "cr.yaml"]
    for path in candidates:
        if path.exists():
            names = read_class_names(path)
            if names:
                return names
    raise FileNotFoundError(f"No class-name config found in {search_dir} or {YOLO_DIR}")
