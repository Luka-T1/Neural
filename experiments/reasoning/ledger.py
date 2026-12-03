"""Dnevnik zaključaka: šta je organizam „tvrdio“, kada i na osnovu čega.

Organizam piše samo iz svog unutrašnjeg stanja (evidence). Posmatrač može da doda svoju belešku (observer),
odvojeno, da bi se kasnije proverilo da li je tvrdnja bila tačna. Pune hipoteze i testovi dolaze u F5;
u F0 se beleže pojave i nestanci trajnih anomalija.
"""
from __future__ import annotations

import json
from pathlib import Path


class ConclusionLedger:
    def __init__(self, path=None):
        self.rows = []
        self.path = Path(path) if path else None

    def record(self, t_s, kind, claim, evidence: dict, status="predlog", observer: dict | None = None):
        row = {"t_s": round(float(t_s), 2), "kind": kind, "claim": claim, "evidence": evidence, "status": status}
        if observer is not None:
            row["observer"] = observer
        self.rows.append(row)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row
