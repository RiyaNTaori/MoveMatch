"""Helpers for the AIST Dance Video Database filename convention.

Example: gBR_sBM_c01_d04_mBR3_ch03.mp4
  g = genre, s = situation, c = camera, d = dancer(s), m = music, ch = choreography.
Showcase/cypher/battle clips use a shorter form such as sBT_c02_v5.mp4.
"""

from __future__ import annotations

from pathlib import Path

GENRES = {
    "BR": "Break", "PO": "Pop", "LO": "Lock", "MH": "Middle Hip-hop",
    "LH": "LA-style Hip-hop", "HO": "House", "WA": "Waack", "KR": "Krump",
    "JS": "Street Jazz", "JB": "Ballet Jazz",
}
SITUATIONS = {
    "BM": "Basic", "FM": "Advanced", "MM": "Moving camera", "GR": "Group",
    "SH": "Showcase", "CY": "Cypher", "BT": "Battle",
}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_aist_name(path: str | Path) -> dict:
    info = {"genre": "", "situation": "", "camera": "", "dancers": "", "music": "", "choreo": ""}
    dancers = []
    for part in Path(path).stem.split("_"):
        if part.startswith("ch") and part[2:].isdigit():
            info["choreo"] = part
        elif part.startswith("g") and part[1:] in GENRES:
            info["genre"] = GENRES[part[1:]]
        elif part.startswith("s") and part[1:] in SITUATIONS:
            info["situation"] = SITUATIONS[part[1:]]
        elif part.startswith("c") and part[1:].isdigit():
            info["camera"] = part
        elif part.startswith("d") and part[1:].isdigit():
            dancers.append(part)
        elif part.startswith("m") and len(part) > 1:
            info["music"] = part
    info["dancers"] = "+".join(dancers)
    return info


def find_videos(root: str | Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
