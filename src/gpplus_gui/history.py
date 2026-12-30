"""Undo / redo for the builder: snapshots of the model spec, restored in place.

``History.record(spec)`` keeps a snapshot when the spec changed since the last one (call it after every change;
identical snapshots are skipped, and changes closer together than ``merge_s`` seconds become one step, so typing
a number is one undo). ``undo(spec)`` / ``redo(spec)`` copy an older / newer snapshot back into the *same* spec
objects (``apply``), so every widget bound to them updates without rebuilding the page.

The data table is not part of the history (only the settings are).
"""

from __future__ import annotations

import dataclasses
import json
import time
from typing import Optional


def snapshot(spec) -> str:
    return json.dumps(spec.to_dict(), sort_keys=True, default=str)


def apply(target, source) -> None:
    """Copy ``source``'s fields into ``target`` (same dataclass type), recursing into nested dataclasses so the
    objects widgets are bound to stay the same."""
    for f in dataclasses.fields(target):
        new = getattr(source, f.name)
        old = getattr(target, f.name)
        if dataclasses.is_dataclass(old) and dataclasses.is_dataclass(new) and type(old) is type(new):
            apply(old, new)
        elif isinstance(old, list) and isinstance(new, list):
            old[:] = new  # same list object
        elif isinstance(old, dict) and isinstance(new, dict):
            old.clear()
            old.update(new)
        else:
            setattr(target, f.name, new)


class History:
    def __init__(self, limit: int = 100, merge_s: float = 1.0):
        self.limit, self.merge_s = limit, merge_s
        self.past: list[str] = []
        self.future: list[str] = []
        self._last_t = 0.0

    def record(self, spec, now: Optional[float] = None) -> bool:
        """Keep a snapshot if the spec changed. Returns True when a step was added or merged."""
        snap = snapshot(spec)
        if self.past and self.past[-1] == snap:
            return False
        now = time.monotonic() if now is None else now
        if self.past and len(self.past) > 1 and now - self._last_t < self.merge_s:
            self.past[-1] = snap  # quick edits in a row: one step
        else:
            self.past.append(snap)
            del self.past[:-self.limit]
        self._last_t = now
        self.future.clear()
        return True

    def can_undo(self) -> bool:
        return len(self.past) > 1

    def can_redo(self) -> bool:
        return bool(self.future)

    def _restore(self, spec, snap: str) -> None:
        from .spec import ModelSpec

        apply(spec, ModelSpec.from_dict(json.loads(snap)))

    def undo(self, spec) -> bool:
        if not self.can_undo():
            return False
        self.future.append(self.past.pop())
        self._restore(spec, self.past[-1])
        self._last_t = 0.0
        return True

    def redo(self, spec) -> bool:
        if not self.future:
            return False
        snap = self.future.pop()
        self.past.append(snap)
        self._restore(spec, snap)
        self._last_t = 0.0
        return True
