"""Number inputs that commit their value only when you leave the field or press Enter.

A plain ``ui.number(...).bind_value(obj, attr, forward=...)`` writes every keystroke into the model and
copies the model back into the field. Clearing the field with backspace then turns the empty value into
the default (``int(v or 2)``), and the binding puts that default straight back into the box, so the field
can never be left empty long enough to type a new number.

``number_field`` keeps what you type in the box until you blur it or press Enter. Only then is the value
checked (empty goes back to the last good value, out-of-range values are clamped, integer fields are
rounded) and written to the model. While the field has focus the model does not overwrite it.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional

from nicegui import ui


def clean_number(raw: Any, last: Any, *, lo: Optional[float] = None, hi: Optional[float] = None,
                 integer: bool = False) -> Any:
    """The value to commit for what was typed: ``last`` when empty or not a finite number,
    otherwise ``raw`` clamped to [lo, hi] and rounded when ``integer``."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return last
    if not math.isfinite(value):
        return last
    if lo is not None and math.isfinite(lo):
        value = max(value, lo)
    if hi is not None and math.isfinite(hi):
        value = min(value, hi)
    if integer:
        value = int(round(value))
        if lo is not None and math.isfinite(lo) and value < lo:
            value = int(math.ceil(lo))
        if hi is not None and math.isfinite(hi) and value > hi:
            value = int(math.floor(hi))
    return value


def number_field(label: str, *, bind: Optional[tuple[Any, str]] = None, value: Any = None,
                 integer: bool = False, clamp: Optional[Callable[[Any], Any]] = None,
                 on_commit: Optional[Callable[[Any], None]] = None, **kwargs: Any) -> ui.number:
    """A ``ui.number`` that commits on blur or Enter.

    :param bind: ``(obj, attr)`` to read the start value from, write committed values to, and follow
        when it changes elsewhere (not while the field has focus).
    :param value: start value when there is no ``bind``.
    :param integer: round committed values to ``int``.
    :param clamp: extra fix-up applied to the committed value (e.g. an upper bound that depends on
        other settings).
    :param on_commit: called with the new value after a commit that changed it.
    The other keyword arguments go to ``ui.number`` (min, max, step, format, ...).
    """
    if bind is not None:
        value = getattr(*bind)
    field = ui.number(label, value=value, **kwargs)
    state = {"focused": False, "last": value}

    def commit() -> None:
        new = clean_number(field.value, state["last"], lo=field.min, hi=field.max, integer=integer)
        if clamp is not None and new is not None:
            new = clamp(new)
        field.value = new
        field.sanitize()  # redraw with the field's format, even when the value did not change
        if new != state["last"]:
            state["last"] = new
            if bind is not None:
                setattr(*bind, new)
            if on_commit is not None:
                on_commit(new)

    def on_focus() -> None:
        state["focused"] = True

    def on_blur() -> None:
        state["focused"] = False
        commit()

    field.on("focus", on_focus)
    field.on("blur", on_blur)
    field.on("keydown.enter", commit)

    if bind is not None:
        def from_model(v: Any) -> Any:
            if state["focused"]:
                return field.value  # leave what is being typed alone
            state["last"] = v
            return v
        field.bind_value_from(*bind, backward=from_model)
    return field
