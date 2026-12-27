"""Append-only CSV ledgers. A row, once written, is never changed or removed."""

from __future__ import annotations

import csv
from pathlib import Path

FILES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # name: (columns, key)
    "core_decisions": (
        ("session", "execute_on", "decided_at_utc", "rules", "close", "vol", "target",
         "changed", "vix", "vix_source", "code_sha"),
        ("session",)),
    "core_nav": (
        ("session", "nav", "hold_nav", "weight_close", "traded", "open", "close", "dividend"),
        ("session",)),
    "washout_signals": (
        ("session", "execute_on", "exit_on", "ticker", "z", "sigma", "vix", "controls", "rules"),
        ("session", "ticker")),
    "washout_results": (
        ("session", "ticker", "status", "entry_open", "exit_close", "net", "control_net",
         "qqq", "vs_controls", "vs_qqq"),
        ("session", "ticker")),
}


class Ledger:
    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def read(self, name: str) -> list[dict[str, str]]:
        path = self.folder / f"{name}.csv"
        if not path.exists():
            return []
        columns, _ = FILES[name]
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if tuple(reader.fieldnames or ()) != columns:
                raise ValueError(f"{name}.csv has unexpected columns")
            return list(reader)

    def append(self, name: str, row: dict) -> None:
        columns, key = FILES[name]
        if set(row) != set(columns):
            raise ValueError(f"{name}: wrong fields {sorted(set(row) ^ set(columns))}")
        ident = tuple(str(row[k]) for k in key)
        if any(tuple(old[k] for k in key) == ident for old in self.read(name)):
            raise ValueError(f"{name}: {ident} is already recorded")
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{name}.csv"
        fresh = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
            if fresh:
                writer.writeheader()
            writer.writerow({k: "" if v is None else v for k, v in row.items()})
