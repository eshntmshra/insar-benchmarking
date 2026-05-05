"""
Shared reader/writer for tab-separated interferogram pair manifests.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass(frozen=True)
class PairEntry:
    primary_path: str
    secondary_path: str
    output_name: str


def read_pairs_manifest(pairs_file: str) -> List[PairEntry]:
    """Read tab-separated pairs file: f1<TAB>f2<TAB>output_name."""
    entries: List[PairEntry] = []
    path = Path(pairs_file)
    with path.open("r") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) != 3:
                raise ValueError(
                    f"Invalid pairs row at line {line_num}: expected 3 tab-separated fields"
                )
            entries.append(PairEntry(parts[0], parts[1], parts[2]))
    return entries


def write_pairs_manifest(pairs: Iterable[PairEntry], pairs_file: str) -> None:
    path = Path(pairs_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for pair in pairs:
            f.write(f"{pair.primary_path}\t{pair.secondary_path}\t{pair.output_name}\n")
