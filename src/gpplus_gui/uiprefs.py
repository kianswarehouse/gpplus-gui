"""Window layout: the choices under Settings > Layout, and the panel sizes the app remembers.

Saved in ``~/.gpplus_gui/ui.json``. Sizes are in pixels so a panel keeps its size on a laptop and on a
large monitor. Every default is the look the app had before these options existed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .paths import CONFIG_DIR

PATH = CONFIG_DIR / "ui.json"

CODE_WIDTHS = {"S": 480, "M": 680, "L": 920}  # the code drawer's width choices (px)
CONSOLE_BAR = 38  # size of the folded console: just its title bar (px)

# Choices of the Layout settings: value -> label (the first one is the default).
CHOICES = {
    "console_start": {"folded": "Folded (one line, click to open)", "open": "Open", "remember": "As I left it"},
    "console_side": {"bottom": "Below the views", "right": "Right of the views"},
    "step_style": {"stepper": "Vertical sections: open several, Open editor shows the view",
                   "linked": "Vertical stepper: one section at a time, the view follows it",
                   "tabs": "One row: sections, then step tabs"},
    "substep_style": {"dropdowns": "Dropdowns stacked vertically (open several)",
                      "tabs": "Tabs in one row (one at a time)"},
    "chips": {"full": "Full text", "compact": "Icons only (text on hover)", "hidden": "Hidden"},
    "code_mode": {"auto": "Beside the views on wide windows, over them below 1600 px", "beside": "Always beside",
                  "over": "Always over the views"},
    "density": {"comfortable": "Comfortable", "compact": "Compact (less padding)"},
}
TEXT_SIZES = (90, 100, 110, 120)  # percent


@dataclass
class UiPrefs:
    # remembered as you work
    builder_width: int = 460  # left builder panel (px)
    console_height: int = 180  # console size when open (px): height below the views, width at their right
    console_open: bool = True
    code_width: str = "M"  # key of CODE_WIDTHS
    show_order_open: bool = False  # Training view: the "Show and order" panel (its button toggles it too)
    open_sections: str = "data"  # builder sections left open (comma-separated SECTIONS keys; "stepper" style)
    dark: bool = False  # night mode (sun / moon button in the header, Settings > Layout)
    dismissed_notice: str = ""  # GUI version whose early-development notice was closed
    show_start: bool = True  # the start page when the app opens (View > Start page any time)
    open_steps: str = "data.load"  # sub-sections left open ("section.step", comma-separated; "dropdowns" style)
    # Settings > Layout
    console_start: str = "folded"  # the console starts as a one-line bar, so the plots get the height
    console_side: str = "bottom"
    step_style: str = "stepper"
    substep_style: str = "dropdowns"  # a section's steps (Load, Variables, ...): stacked dropdowns or tabs in a row
    show_bar: bool = True  # the experiment bar above the builder
    chips: str = "full"  # the bar's data / kernel / trainer chips
    code_mode: str = "auto"
    density: str = "comfortable"
    text_size: int = 100  # percent
    plot_outlines: bool = True  # light grey outline around each plot in the Training view
    color_all_folds: bool = False  # all folds ticked: a colour pair each (default: one blue / red scheme)

    @classmethod
    def load(cls, path: Path = PATH) -> "UiPrefs":
        p = cls()
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            names = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in names:
                    kind = type(getattr(p, k))
                    setattr(p, k, v if kind is bool and isinstance(v, bool) else kind(v))
        except (OSError, ValueError, TypeError):
            pass
        return p.checked()

    def checked(self) -> "UiPrefs":
        """Clamp sizes and replace unknown choices by their defaults."""
        default = UiPrefs()
        self.builder_width = int(min(max(self.builder_width, 320), 1200))
        self.console_height = int(min(max(self.console_height, 80), 1200))
        if self.code_width not in CODE_WIDTHS:
            self.code_width = default.code_width
        for name, options in CHOICES.items():
            if getattr(self, name) not in options:
                setattr(self, name, getattr(default, name))
        if self.text_size not in TEXT_SIZES:
            self.text_size = default.text_size
        return self

    def save(self, path: Path = PATH) -> None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except OSError:
            pass

    def update(self, **changes) -> None:
        """Change some values and save, if anything changed."""
        if any(getattr(self, k) != v for k, v in changes.items()):
            for k, v in changes.items():
                setattr(self, k, v)
            self.save()

    def layout(self) -> dict:
        """The Settings > Layout choices (what the Settings dialog edits and Reset puts back)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name in LAYOUT_FIELDS}

    def reset_layout(self) -> None:
        """Every layout choice and remembered size back to its default."""
        for f in fields(self):
            setattr(self, f.name, getattr(UiPrefs(), f.name))

    def console_starts_open(self) -> bool:
        return {"open": True, "folded": False}.get(self.console_start, self.console_open)

    def code_breakpoint(self) -> int:
        """Quasar drawer breakpoint: below this window width the code panel slides over the views."""
        return {"beside": 0, "over": 100000}.get(self.code_mode, 1600)


LAYOUT_FIELDS = ("dark", "console_start", "console_side", "step_style", "substep_style", "show_bar", "chips", "code_mode", "density",
                 "text_size", "show_order_open", "builder_width", "code_width", "plot_outlines",
                 "color_all_folds")
