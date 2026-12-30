"""The Studies page: queue datasets x models, run them one by one, compare in one table.

Left: the study (name, splits, output folder), its datasets and its models, and the job queue.
Right: Results (median RRMSE / NIS per dataset and model, best per dataset in bold, mean time
and time per restart), Every fit (one row per fit) and Console (the running job's output).

The study being edited is kept in ``~/.gpplus_gui/study_draft.json``, so it survives a restart.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .paths import CONFIG_DIR
from typing import Callable

from nicegui import ui

from . import help as H
from . import benchmark as bm
from . import filepicker
from . import study as S
from .external_models import EXTERNAL_MODELS, is_installed
from .numfield import number_field

DRAFT = CONFIG_DIR / "study_draft.json"
DEFAULT_OUT = str(Path.home() / "gpplus_gui_projects" / "studies")


def _fmt(v, f=".4f") -> str:
    return "-" if v is None else format(v, f)


def load_draft() -> S.Study:
    try:
        return S.Study.load(DRAFT)
    except (OSError, ValueError, TypeError):
        return S.Study(name="my_study", output_dir=DEFAULT_OUT)


class StudyPage:
    def __init__(self, runner: S.StudyRunner, current_spec: Callable[[], object]):
        """``current_spec()`` returns the builder's ModelSpec (for "add the builder's data / model")."""
        self.runner = runner
        self.current_spec = current_spec
        self.study = load_draft()
        self.jobs: list[S.StudyJob] = list(runner.jobs) or self._finished_jobs()  # results survive a page reload

    def _finished_jobs(self) -> list[S.StudyJob]:
        """The draft study's jobs that already finished (their scores are on disk), so a new page shows them."""
        try:
            out_dir = Path(self.study.output_dir) / S._safe(self.study.name)
            jobs = self.study.jobs()
        except Exception:  # noqa: BLE001
            return []
        done = []
        for job in jobs:
            folder = job.folder(out_dir)
            if (folder / "done.json").exists():
                job.rows, job.status = S.read_rows(folder / "scores.jsonl"), "skipped"
                done.append(job)
        return jobs if done else []

    # ------------------------------------------------------------------ layout
    def build(self) -> None:
        with ui.splitter(value=38, limits=(26, 60)).classes("w-full").style("height: calc(100vh - var(--gp-top) - var(--gp-foot, 0px))") as split:
            with split.before:
                with ui.scroll_area().classes("w-full h-full"):
                    with ui.column().classes("w-full p-3 gap-2"):
                        self.study_panel()
                        self.datasets_panel()
                        self.models_panel()
                        self.paper_panel()
                        self.run_panel()
                        self.queue_panel()
            with split.after:
                with ui.column().classes("w-full h-full gap-0"):
                    with ui.tabs().classes("w-full").props("dense inline-label no-caps align=left") as tabs:
                        ui.tab("results", label="Results", icon="leaderboard")
                        ui.tab("fits", label="Every fit", icon="table_rows")
                        ui.tab("console", label="Console", icon="terminal")
                    with ui.tab_panels(tabs, value="results").classes("w-full grow").style("overflow: auto") \
                            .props("keep-alive"):
                        with ui.tab_panel("results").classes("p-2"):
                            self.results_panel()
                        with ui.tab_panel("fits").classes("p-2"):
                            self.fits_panel()
                        with ui.tab_panel("console").classes("p-2 h-full"):
                            self.console = ui.log(max_lines=6000).classes("w-full text-xs gp-soft") \
                                .style("height: calc(100vh - var(--gp-top) - var(--gp-foot, 0px) - 60px)")
        ui.timer(0.5, self.tick)

    def save_draft(self) -> None:
        try:
            DRAFT.parent.mkdir(parents=True, exist_ok=True)
            self.study.save(DRAFT)
        except OSError:
            pass

    def changed(self) -> None:
        self.save_draft()
        self.queue_panel.refresh()

    # ------------------------------------------------------------------ study
    def study_panel(self) -> None:
        st = self.study
        ui.label("Studies").classes("text-lg font-semibold")
        ui.label("Run every model on every dataset with the same splits, transforms and scores, one fit at a "
                 "time, and compare them in one table. Each job's script, log and scores are kept in the output "
                 "folder; finished jobs are skipped when you run the study again.").classes("text-xs text-grey-7")
        H.in_progress("studies")
        H.how_to("studies")
        with ui.row().classes("items-center gap-2"):
            ui.button("Set up a comparison study...", icon="auto_awesome", on_click=self.comparison_wizard) \
                .props("unelevated dense no-caps color=primary") \
                .tooltip("Pick kernels, restarts, optimizers and losses to try on the Builder's setup, plus baseline "
                         "models; the study gets one model per combination")
            ui.label("or add datasets and models one by one below").classes("text-xs text-grey-7")
        H.planned("comparison")
        with ui.row().classes("gap-3 items-end w-full"):
            ui.input("Study name", on_change=lambda _: self.changed()).bind_value(st, "name") \
                .props("dense").classes("w-44")
            number_field("Random splits", bind=(st, "repeats"), min=1, max=100, step=1, format="%d", integer=True,
                         on_commit=lambda _: self.changed()).props("dense").classes("w-28") \
                .tooltip("Test splits per dataset (seeds below, counting up). Datasets with a train/test label "
                         "column run their folds instead.")
            number_field("First split seed", bind=(st, "seed"), min=0, step=1, format="%d", integer=True,
                         on_commit=lambda _: self.changed()).props("dense").classes("w-28")
            number_field("Timeout per job (s)", bind=(st, "timeout_s"), min=10, step=60, format="%g",
                         on_commit=lambda _: self.changed()).props("dense").classes("w-36")
        with ui.row().classes("gap-1 items-center w-full no-wrap"):
            out_in = ui.input("Output folder", on_change=lambda _: self.changed()).bind_value(st, "output_dir") \
                .props("dense").classes("grow").tooltip("Results go to <output folder>/<study name>/")
            ui.button(icon="folder_open", on_click=filepicker.browse_into(out_in, "folder", "folder")) \
                .props("flat dense round").tooltip("Choose the output folder")
        with ui.row().classes("gap-2 items-center w-full"):
            self.study_path = ui.input("Study file (.study.json)").props("dense").classes("grow")
            ui.button("Browse...", icon="search",
                      on_click=filepicker.browse_into(self.study_path, "open", "study", start=lambda: st.output_dir)) \
                .props("flat dense no-caps").tooltip("Pick a study file (or the Windows file dialog)")
            ui.button("Open", icon="folder_open", on_click=self.open_study).props("flat dense no-caps")
            ui.button("Save", icon="save", on_click=self.save_study).props("flat dense no-caps")

    def open_study(self) -> None:
        path = (self.study_path.value or "").strip().strip('"')
        try:
            self.study = S.Study.load(path)
        except (OSError, ValueError, TypeError) as exc:
            ui.notify(f"Cannot open {path}: {exc}", type="negative")
            return
        self.save_draft()
        ui.navigate.reload()

    def save_study(self) -> None:
        path = (self.study_path.value or "").strip().strip('"')
        if not path:
            path = str(Path(self.study.output_dir) / f"{S._safe(self.study.name)}.study.json")
            self.study_path.set_value(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.study.save(path)
        ui.notify(f"Saved {path}")

    # ------------------------------------------------------------------ datasets
    @ui.refreshable
    def datasets_panel(self) -> None:
        ui.separator()
        ui.label(f"Datasets ({len(self.study.datasets)})").classes("font-medium")
        for i, d in enumerate(self.study.datasets):
            with ui.row().classes("items-center gap-2 w-full no-wrap"):
                ui.icon("dataset", size="18px").classes("text-grey-7")
                ui.label(d.name).classes("text-sm font-medium")
                src = d.project or f"{d.path}  (y = {d.output})"
                ui.label(src).classes("text-xs text-grey-7 ellipsis grow min-w-0").tooltip(src)  # min-w-0: long paths shrink
                ui.button(icon="close", on_click=lambda i=i: self.remove("datasets", i)).props("flat dense round size=sm")
        with ui.expansion("Add a dataset", icon="add").props("dense").classes("w-full text-sm"):
            ui.button("Add the Builder's data (roles, transforms, split)", icon="input",
                      on_click=self.add_builder_dataset).props("flat dense no-caps")
            with ui.row().classes("gap-2 items-end w-full"):
                ui.button("Generated test problems...", icon="auto_awesome", on_click=self.problems_dialog) \
                    .props("flat dense no-caps") \
                    .tooltip("A benchmark of built-in test functions: problems x training sizes x noise levels x "
                             "seeds, each with a fixed test set")
                ui.button("From an experiment (.gpexp)...", icon="science",
                          on_click=lambda: self.pick_experiment("dataset")).props("flat dense no-caps") \
                    .tooltip("The experiment's data with its roles, transforms and split")
            ui.label("or a data file: every other numeric column is an input, text columns are categorical") \
                .classes("text-xs text-grey-7")
            with ui.row().classes("gap-2 items-end w-full"):
                name = ui.input("Name").props("dense").classes("w-28")
                path = ui.input("CSV / Excel / .gpplus.json path").props("dense").classes("grow")
                ui.button(icon="folder_open", on_click=filepicker.browse_into(path, "open", "study_data")) \
                    .props("flat dense round").tooltip("Pick the file")
                out = ui.input("Output column").props("dense").classes("w-28")
                ui.button(icon="add", on_click=lambda: self.add_file_dataset(name.value, path.value, out.value)) \
                    .props("flat dense round")

    def problems_dialog(self) -> None:
        """Add generated test problems as datasets (comparison.problem_grid): a benchmark without any repository."""
        from . import comparison as C
        from . import synthetic

        pick = {"problems": [], "sizes": "20, 50, 100", "noises": "0, 0.05", "seeds": 1, "n_test": 500, "dims": 4}
        with ui.dialog() as dialog, ui.card().style("width: min(46rem, 94vw); max-width: 94vw; max-height: 90vh"):
            ui.label("Generated test problems").classes("text-base font-medium")
            ui.label("Every combination becomes a dataset with its own training rows and a fixed test set (same "
                     "for every model), so the study compares models across problems, data sizes and noise levels: "
                     "a benchmark that needs no outside repository.").classes("text-xs text-grey-7")
            count = ui.label().classes("text-sm font-medium")

            def numbers(text, cast):
                out = []
                for x in str(text).replace(",", " ").split():
                    try:
                        out.append(cast(x))
                    except ValueError:
                        pass
                return out

            def update():
                n = len(pick["problems"]) * len(numbers(pick["sizes"], int)) * max(1, len(numbers(pick["noises"],
                                                                                             float))) * int(pick["seeds"] or 1)
                count.text = f"{n} datasets × {len(self.study.models)} model(s) = {n * len(self.study.models)} jobs"
            with ui.row().classes("gap-2"):
                for key, prob in synthetic.PROBLEMS.items():
                    ui.checkbox(prob.label, on_change=lambda e, key=key: (
                        pick["problems"].append(key) if e.value else pick["problems"].remove(key), update())) \
                        .props("dense").classes("text-sm")
            with ui.row().classes("gap-3 items-end"):
                ui.input("Training sizes", value=pick["sizes"],
                         on_change=lambda e: (pick.update(sizes=e.value or ""), update())).props("dense").classes("w-40")
                ui.input("Noise levels (fraction of std)", value=pick["noises"],
                         on_change=lambda e: (pick.update(noises=e.value or ""), update())).props("dense").classes("w-48")
                number_field("Seeds", value=1, min=1, max=20, step=1, format="%d", integer=True,
                             on_commit=lambda v: (pick.update(seeds=int(v or 1)), update())).props("dense").classes("w-20")
                number_field("Test rows", value=500, min=10, step=50, format="%d", integer=True,
                             on_commit=lambda v: pick.update(n_test=int(v or 500))).props("dense").classes("w-24")
                number_field("Inputs (any-D problems)", value=4, min=1, max=50, step=1, format="%d", integer=True,
                             on_commit=lambda v: pick.update(dims=int(v or 4))).props("dense").classes("w-40")
            update()

            def add():
                if not pick["problems"]:
                    ui.notify("Tick at least one problem.", type="warning")
                    return
                folder = Path(self.study.output_dir) / S._safe(self.study.name) / "datasets"
                try:
                    new = C.problem_grid(folder, pick["problems"], numbers(pick["sizes"], int) or [50],
                                         numbers(pick["noises"], float) or [0.0], int(pick["seeds"] or 1),
                                         int(pick["n_test"]), int(pick["dims"]))
                except Exception as exc:  # noqa: BLE001
                    ui.notify(f"Could not generate: {exc}", type="negative")
                    return
                taken = [d.name for d in self.study.datasets]
                for d in new:
                    d.name = self._unique(d.name, taken)
                    taken.append(d.name)
                self.study.datasets.extend(new)
                self.datasets_panel.refresh()
                self.changed()
                ui.notify(f"Added {len(new)} datasets")
                dialog.close()
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Add datasets", icon="add", on_click=add).props("unelevated")
        dialog.open()

    def comparison_wizard(self) -> None:
        """Make the model grid of a comparison study from the Builder's setup (comparison.py)."""
        from . import comparison as C

        spec = self.current_spec()
        if spec is None:
            ui.notify("Set up a model in the Builder first.", type="warning")
            return
        pick = {"kernels": [], "restarts": "", "optimizers": [], "losses": [], "baselines": [],
                "data": bool(spec.data.path and spec.output)}
        with ui.dialog() as dialog, ui.card().style("width: min(46rem, 94vw); max-width: 94vw; max-height: 90vh"):
            ui.label("Set up a comparison study").classes("text-base font-medium")
            ui.label("Starts from the Builder's GP setup (kernel, inits / priors, trainer). Tick what to vary: the "
                     "study gets one model for every combination, all fitted on the same splits and scored the same "
                     "way. Leave an axis empty to keep the Builder's value.").classes("text-xs text-grey-7")
            count = ui.label().classes("text-sm font-medium")

            def models():
                rs = [int(x) for x in pick["restarts"].replace(",", " ").split() if x.isdigit()]
                return (C.grid(spec.kernel, spec.hyper, spec.train, pick["kernels"], rs, pick["optimizers"],
                               pick["losses"]) + C.baselines(pick["baselines"]))

            def update():
                n = len(models())
                ds = len(self.study.datasets) + (1 if pick["data"] else 0)
                count.text = f"{n} models × {max(ds, 1)} dataset(s) × {self.study.repeats} split(s) = " \
                             f"{n * max(ds, 1) * self.study.repeats} fits"

            def toggles(key, options):
                with ui.row().classes("gap-2"):
                    for lab in options:
                        ui.checkbox(lab, on_change=lambda e, lab=lab: (
                            pick[key].append(lab) if e.value else pick[key].remove(lab), update())) \
                            .props("dense").classes("text-sm")
            ui.label("Kernels").classes("text-xs font-medium text-grey-8 mt-1")
            toggles("kernels", list(C.KERNEL_CHOICES))
            ui.label("Trainer").classes("text-xs font-medium text-grey-8 mt-1")
            ui.input("Restarts to try (e.g. 4, 16, 64)", on_change=lambda e: (pick.update(restarts=e.value or ""),
                                                                            update())).props("dense").classes("w-64")
            toggles("optimizers", list(C.OPTIMIZER_CHOICES))
            toggles("losses", list(C.LOSS_CHOICES))
            ui.label("Baselines (same data, splits and scores)").classes("text-xs font-medium text-grey-8 mt-1")
            with ui.row().classes("gap-2"):
                for key, (_p, label, package) in EXTERNAL_MODELS.items():
                    ok = is_installed(package)
                    ui.checkbox(label + ("" if ok else f" (pip install {package})"),
                                on_change=lambda e, key=key: (pick["baselines"].append(key) if e.value
                                                              else pick["baselines"].remove(key), update())) \
                        .props("dense").classes("text-sm").set_enabled(ok)
            ui.checkbox("Add the Builder's data as a dataset", value=pick["data"],
                        on_change=lambda e: (pick.update(data=bool(e.value)), update())).props("dense") \
                .classes("text-sm mt-1").set_enabled(bool(spec.data.path and spec.output))
            ui.label("Already-trained models: compare them without refitting in Experiments > Compare in a table.") \
                .classes("text-xs text-grey-6")
            update()

            def add():
                new = models()
                taken = [m.name for m in self.study.models]
                for m in new:
                    m.name = self._unique(m.name, taken)
                    taken.append(m.name)
                self.study.models.extend(new)
                if pick["data"]:
                    self.add_builder_dataset()
                self.models_panel.refresh()
                self.changed()
                ui.notify(f"Added {len(new)} models")
                dialog.close()
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Add to the study", icon="add", on_click=add).props("unelevated")
        dialog.open()

    async def pick_experiment(self, what: str, name: str = "") -> None:
        from . import experiment as E

        path = await filepicker.pick("open", "experiment")
        if not path:
            return
        try:
            info = E.read_info(path)
            from .spec import ModelSpec

            spec = ModelSpec.from_dict(dict(info["spec"]))
        except Exception as exc:  # noqa: BLE001
            ui.notify(f"Cannot use {Path(path).name}: {exc}", type="negative")
            return
        stem = Path(path).name[: -len(E.SUFFIX)]
        if what == "model":
            mname = self._unique((name or "").strip() or stem, [m.name for m in self.study.models])
            self.study.models.append(S.StudyModel(name=mname, kind="gpplus", spec={
                "kernel": asdict(spec.kernel), "hyper": asdict(spec.hyper), "train": asdict(spec.train)}))
            self.models_panel.refresh()
        else:
            data = (info.get("data") or {}).get("file")
            if not data or spec.output is None:
                ui.notify("That experiment has no saved data or no output column.", type="warning")
                return
            folder = Path(self.study.output_dir) / S._safe(self.study.name) / "datasets"
            folder.mkdir(parents=True, exist_ok=True)
            spec.data.path = str(E.unpack(path) / data)  # the experiment's own copy of the data
            spec.data.sheet, spec.data.header_row = None, 0
            dname = self._unique(stem, [d.name for d in self.study.datasets])
            saved = spec.save(folder / f"{S._safe(dname)}.gpplus.json")
            self.study.datasets.append(S.StudyDataset(name=dname, project=str(saved)))
            self.datasets_panel.refresh()
        ui.notify(f"Added {stem}")
        self.changed()

    def add_builder_dataset(self) -> None:
        spec = self.current_spec()
        if spec is None or not spec.data.path or spec.output is None:
            ui.notify("Load data with a file and pick the output in the Builder first.", type="warning")
            return
        folder = Path(self.study.output_dir) / S._safe(self.study.name) / "datasets"
        folder.mkdir(parents=True, exist_ok=True)
        name = self._unique(spec.name or Path(spec.data.path).stem, [d.name for d in self.study.datasets])
        path = spec.save(folder / f"{S._safe(name)}.gpplus.json")
        self.study.datasets.append(S.StudyDataset(name=name, project=str(path)))
        ui.notify(f"Added dataset {name} (saved as {path.name})")
        self.datasets_panel.refresh()
        self.changed()

    def add_file_dataset(self, name: str, path: str, output: str) -> None:
        path = (path or "").strip().strip('"')
        if not path:
            ui.notify("Give the file path.", type="warning")
            return
        name = self._unique((name or "").strip() or Path(path).stem.replace(".gpplus", ""),
                            [d.name for d in self.study.datasets])
        if path.endswith(".json"):
            ds = S.StudyDataset(name=name, project=path)
        elif not (output or "").strip():
            ui.notify("Give the output column.", type="warning")
            return
        else:
            ds = S.StudyDataset(name=name, path=path, output=output.strip())
        try:
            ds.spec()
        except Exception as exc:
            ui.notify(f"Cannot use {path}: {exc}", type="negative")
            return
        self.study.datasets.append(ds)
        self.datasets_panel.refresh()
        self.changed()

    # ------------------------------------------------------------------ models
    @ui.refreshable
    def models_panel(self) -> None:
        ui.separator()
        ui.label(f"Models ({len(self.study.models)})").classes("font-medium")
        for i, m in enumerate(self.study.models):
            with ui.row().classes("items-center gap-2 w-full no-wrap"):
                ui.icon("hub" if m.kind == "gpplus" else "extension", size="18px") \
                    .classes("text-primary" if m.kind == "gpplus" else "text-teal")
                ui.label(m.name).classes("text-sm font-medium")
                ui.label(self._model_note(m)).classes("text-xs text-grey-7 ellipsis grow min-w-0")
                ui.button(icon="close", on_click=lambda i=i: self.remove("models", i)).props("flat dense round size=sm")
        with ui.expansion("Add a model", icon="add").props("dense").classes("w-full text-sm"):
            with ui.row().classes("gap-2 items-end w-full"):
                gname = ui.input("Name", placeholder="e.g. matern_linear").props("dense").classes("w-40")
                ui.button("Add the Builder's GP setup", icon="hub",
                          on_click=lambda: self.add_builder_model(gname.value)).props("flat dense no-caps") \
                    .tooltip("The kernel, inits / priors / constraints and trainer from the Builder (not its data)")
                ui.button("From an experiment...", icon="science",
                          on_click=lambda: self.pick_experiment("model", gname.value)).props("flat dense no-caps") \
                    .tooltip("The GP setup (kernel, inits / priors / constraints, trainer) saved in an experiment "
                             "file, so several saved setups can be compared on the same datasets")
            ui.label("Comparison models (same data, split and scores)").classes("text-xs text-grey-7 mt-1")
            with ui.row().classes("gap-2 items-end w-full"):
                options = {k: v[1] + ("" if is_installed(v[2]) else f"  (pip install {v[2]})")
                           for k, v in EXTERNAL_MODELS.items()}
                pick = ui.select(options, value="tabpfn", label="Model").props("dense").classes("w-72")
                ui.button(icon="add", on_click=lambda: self.add_external(pick.value)).props("flat dense round")
            with ui.row().classes("gap-2 items-end w-full"):
                cname = ui.input("Name").props("dense").classes("w-28")
                cpath = ui.input("Your own: module:factory").props("dense").classes("grow") \
                    .tooltip("factory(**kwargs) returns an object with fit(X, y) and predict(X) -> mean or "
                             "(mean, std), in the scaled units the GP sees")
                ckw = ui.input("kwargs (JSON)", value="{}").props("dense").classes("w-32")
                ui.button(icon="add", on_click=lambda: self.add_custom(cname.value, cpath.value, ckw.value)) \
                    .props("flat dense round")

    @staticmethod
    def _model_note(m: S.StudyModel) -> str:
        if m.kind == "external":
            return EXTERNAL_MODELS.get(m.model, (m.model, m.model))[1] + (f" {m.kwargs}" if m.kwargs else "")
        k = m.spec.get("kernel", {})
        t = m.spec.get("train", {})
        kind = "composed kernel" if k.get("custom") else k.get("kind", "gaussian")
        return f"GP+ {kind}, {t.get('optimizer', 'lbfgs')}, {t.get('num_inits', 16)} restarts" + \
            (f" (from {Path(m.setup).name})" if m.setup else "")

    def add_builder_model(self, name: str) -> None:
        spec = self.current_spec()
        if spec is None:
            return
        name = self._unique((name or "").strip() or f"gp_{spec.kernel.kind}", [m.name for m in self.study.models])
        self.study.models.append(S.StudyModel(name=name, kind="gpplus", spec={
            "kernel": asdict(spec.kernel), "hyper": asdict(spec.hyper), "train": asdict(spec.train)}))
        self.models_panel.refresh()
        self.changed()

    def add_external(self, key: str) -> None:
        if key not in EXTERNAL_MODELS:
            return
        _path, _label, package = EXTERNAL_MODELS[key]
        if not is_installed(package):
            ui.notify(f"{package} is not installed in this environment (pip install {package}); the job will fail "
                      "until it is.", type="warning")
        name = self._unique(key, [m.name for m in self.study.models])
        self.study.models.append(S.StudyModel(name=name, kind="external", model=key))
        self.models_panel.refresh()
        self.changed()

    def add_custom(self, name: str, path: str, kwargs: str) -> None:
        path = (path or "").strip()
        if ":" not in path:
            ui.notify("Write it as module:factory, e.g. my_models:make_xgboost", type="warning")
            return
        try:
            kw = json.loads(kwargs or "{}")
            assert isinstance(kw, dict)
        except (ValueError, AssertionError):
            ui.notify("kwargs must be a JSON object, e.g. {\"n_estimators\": 200}", type="warning")
            return
        name = self._unique((name or "").strip() or path.split(":")[-1], [m.name for m in self.study.models])
        self.study.models.append(S.StudyModel(name=name, kind="external", model=path, kwargs=kw))
        self.models_panel.refresh()
        self.changed()

    # ------------------------------------------------------------------ paper experiments
    @ui.refreshable
    def paper_panel(self) -> None:
        from .settings import SETTINGS

        ui.separator()
        ui.label(f"Paper experiments ({len(self.study.paper)})").classes("font-medium")
        for i, p in enumerate(self.study.paper):
            text = "; ".join(f"{k}: {', '.join(map(str, v))}" for k, v in p.filters.items() if v) or "every job"
            with ui.row().classes("items-center gap-2 w-full no-wrap"):
                ui.icon("science", size="18px").classes("text-brown")
                ui.label(p.name).classes("text-sm font-medium")
                ui.label(text + (f"; {p.num_runs} runs" if p.num_runs else "")).classes("text-xs text-grey-7 ellipsis grow")
                ui.button(icon="close", on_click=lambda i=i: self.remove("paper", i)).props("flat dense round size=sm")
        with ui.expansion("Add paper experiments", icon="add").props("dense").classes("w-full text-sm"):
            repo = SETTINGS.bench_repo or "not set (gear button > Benchmarks)"
            ui.label(f"Jobs of the experiments repository ({repo}), run as the Benchmarks page runs them, after the "
                     "jobs above. Results are saved in the study folder; the repository's own results stay as they "
                     "are. Leave a filter empty for every value.").classes("text-xs text-grey-7")
            labels = bm.RegressionSuite.MODEL_LABELS
            with ui.row().classes("gap-2 items-end w-full"):
                name = ui.input("Name").props("dense").classes("w-28")
                problems = ui.input("Problems", placeholder="wing, borehole").props("dense").classes("grow")
                models = ui.select(labels, multiple=True, label="Models").props("dense use-chips").classes("w-64")
            with ui.row().classes("gap-2 items-end w-full"):
                sizes = ui.input("Training sizes (x D)", placeholder="10, 20").props("dense").classes("w-36")
                noise = ui.input("Noise levels", placeholder="0").props("dense").classes("w-28")
                sections = ui.select(bm.RegressionSuite.SECTION_LABELS, multiple=True, label="Sections") \
                    .props("dense use-chips").classes("w-48")
                runs = number_field("Runs per job", min=1, step=1, format="%d", integer=True) \
                    .props("dense clearable").classes("w-28").tooltip("Empty: the repository's number")
                ui.button(icon="add", on_click=lambda: self.add_paper(
                    name.value, problems.value, models.value, sizes.value, noise.value, sections.value,
                    runs.value)).props("flat dense round")

    def add_paper(self, name, problems, models, sizes, noise, sections, runs) -> None:
        def items(text, cast=str):
            out = []
            for x in (text or "").replace(";", ",").split(","):
                x = x.strip()
                if x:
                    try:
                        out.append(cast(x))
                    except ValueError:
                        out.append(x)
            return out

        filters = {"section": list(sections or []), "problem": items(problems), "model": list(models or []),
                   "train_size": items(sizes, int), "noise": items(noise, float)}
        filters["noise"] = [int(v) if isinstance(v, float) and v.is_integer() else v for v in filters["noise"]]
        filters = {k: v for k, v in filters.items() if v}
        if not filters:
            ui.notify("Pick at least one filter, or it would run the whole paper.", type="warning")
            return
        label = (name or "").strip() or "_".join(filters.get("problem", []) or filters.get("model", []) or ["paper"])
        self.study.paper.append(S.StudyPaperSet(name=self._unique(label, [p.name for p in self.study.paper]),
                                                filters=filters, num_runs=int(runs) if runs else None))
        self.paper_panel.refresh()
        self.changed()

    def remove(self, what: str, i: int) -> None:
        getattr(self.study, what).pop(i)
        {"datasets": self.datasets_panel, "models": self.models_panel, "paper": self.paper_panel}[what].refresh()
        self.changed()

    @staticmethod
    def _unique(name: str, taken: list[str]) -> str:
        base, k = S._safe(name), 2
        out = base
        while out in taken:
            out, k = f"{base}_{k}", k + 1
        return out

    # ------------------------------------------------------------------ run
    def run_panel(self) -> None:
        ui.separator()
        with ui.row().classes("gap-2 items-center"):
            self.run_btn = ui.button("Run study", icon="play_arrow", on_click=self.start).props("no-caps")
            self.skip_btn = ui.button("Skip job", icon="skip_next", on_click=self.runner.skip).props("flat no-caps")
            self.stop_btn = ui.button("Stop", icon="stop", on_click=self.stop).props("flat no-caps color=negative")
            self.rerun = ui.switch("Rerun finished jobs").props("dense") \
                .tooltip("Off: jobs with scores in the output folder are read back, not run again")
        self.status = ui.label("").classes("text-xs text-grey-7")

    def start(self) -> None:
        if self.runner.running:
            ui.notify("The study is already running.", type="warning")
            return
        if not ((self.study.datasets and self.study.models) or self.study.paper):
            ui.notify("Add at least one dataset and one model, or paper experiments.", type="warning")
            return
        from .settings import SETTINGS

        self.save_draft()
        self.console.clear()
        self.jobs = self.runner.start(self.study, skip_finished=not self.rerun.value,
                                      env={"GPPLUS_VERBOSITY": SETTINGS.verbosity})
        self.queue_panel.refresh()

    def stop(self) -> None:
        self.runner.stop()
        ui.notify("Stopping the running job; the rest stay queued.")

    # ------------------------------------------------------------------ queue
    @ui.refreshable
    def queue_panel(self) -> None:
        jobs = self.jobs or self._preview_jobs()
        if not jobs:
            return
        ui.separator()
        ui.label(f"Queue: {len(jobs)} jobs").classes("font-medium")
        cols = [{"name": "status", "label": "", "field": "status", "align": "left"},
                {"name": "label", "label": "Job", "field": "label", "align": "left"},
                {"name": "rrmse", "label": "RRMSE", "field": "rrmse", "align": "right"},
                {"name": "time", "label": "Time", "field": "time", "align": "right"}]
        self.queue_table = ui.table(columns=cols, rows=self.queue_rows(jobs), row_key="key") \
            .props("dense flat wrap-cells").classes("w-full text-xs cursor-pointer")
        self.queue_table.on("rowClick", lambda e: self.job_files_dialog(e.args[1].get("key")))
        self.queue_table.add_slot("body-cell-status", r'''
            <q-td :props="props">
              <q-icon :name="props.row.icon" :color="props.row.color" size="18px">
                <q-tooltip>{{ props.row.status }}{{ props.row.message ? ': ' + props.row.message : '' }}</q-tooltip>
              </q-icon>
            </q-td>''')

    def job_files_dialog(self, key: str) -> None:
        """A job's log, script and scores (click a row of the queue)."""
        job = next((j for j in (self.jobs or []) if j.key == key), None)
        if job is None:
            ui.notify("Run the study first: the files appear once the job has run.", type="info")
            return
        folder = job.folder(Path(self.study.output_dir) / S._safe(self.study.name))
        with ui.dialog() as d, ui.card().style("width: min(70rem, 96vw); max-width: 96vw; max-height: 90vh"):
            with ui.row().classes("w-full items-center"):
                ui.label(job.label).classes("text-base font-medium")
                ui.label(f"({job.status})").classes("text-sm text-grey-7")
                ui.space()
                ui.button(icon="close", on_click=d.close).props("flat dense round")
            ui.label(str(folder)).classes("text-xs text-grey-7 break-all")
            if job.error:
                ui.label(job.error).classes("text-sm text-negative")
            with ui.tabs().props("dense no-caps align=left") as tabs:
                tl, ts, tc = ui.tab("Log"), ui.tab("Script"), ui.tab("Scores")
            with ui.tab_panels(tabs, value=tl).classes("w-full"):
                for tab, name, lang in ((tl, "log.txt", "text"), (ts, "script.py", "python"), (tc, "scores.jsonl", "json")):
                    with ui.tab_panel(tab).classes("p-0"):
                        f = folder / name
                        text = f.read_text(encoding="utf-8", errors="replace")[-200_000:] if f.exists() else \
                            f"({name} is not there yet)"
                        ui.code(text, language=lang).classes("w-full text-xs").style("max-height: 60vh; overflow: auto")
        d.open()

    def _preview_jobs(self) -> list[S.StudyJob]:
        try:
            jobs = self.study.jobs()
        except Exception:
            jobs = []
        for p in self.study.paper:  # the repository lists these jobs when the study reaches them
            jobs.append(S.StudyJob(dataset=S.StudyDataset(f"paper: {p.name}"),
                                   model=S.StudyModel("jobs listed when it runs", kind="paper"),
                                   repeat=0, data_spec=None, seed=0))
        return jobs

    def queue_rows(self, jobs) -> list[dict]:
        rows = []
        for j in jobs:
            rr = [r["RRMSE"] for r in j.rows if r.get("RRMSE") is not None]
            elapsed = (j.ended or time.time()) - j.started if j.started else None
            rows.append({"key": j.key, "label": j.label, "status": j.status,
                         "icon": bm.STATUS_ICONS.get(j.status, "help"), "color": bm.STATUS_COLORS.get(j.status, "grey"),
                         "message": j.error, "rrmse": _fmt(sum(rr) / len(rr)) if rr else "",
                         "time": bm.fmt_duration(elapsed)})
        return rows

    # ------------------------------------------------------------------ results
    @ui.refreshable
    def results_panel(self) -> None:
        rows = S.summary(self.jobs)
        if not rows:
            ui.label("Run the study to see median RRMSE and NIS per dataset and model here. The best median RRMSE "
                     "of each dataset is in bold.").classes("text-sm text-grey-7")
            return
        cols = [{"name": k, "label": lab, "field": k, "align": "left" if k in ("dataset", "model") else "right",
                 "sortable": True}
                for k, lab in (("dataset", "Dataset"), ("model", "Model"), ("fits", "Fits"),
                               ("rrmse", "RRMSE (median)"), ("rrmse_iqr", "IQR"), ("nis", "NIS (median)"),
                               ("coverage", "95% coverage"), ("time", "Train time (mean)"),
                               ("per_restart", "Time per restart"))]
        out = [{"key": f"{r['dataset']}|{r['model']}", "dataset": r["dataset"], "model": r["model"], "fits": r["fits"],
                "rrmse": _fmt(r["RRMSE_median"]), "rrmse_iqr": _fmt(r["RRMSE_iqr"]), "nis": _fmt(r["NIS_median"]),
                "coverage": _fmt(r["coverage_mean"], ".0%"), "time": bm.fmt_duration(r["time_mean_s"]),
                "per_restart": bm.fmt_duration(r["time_per_restart_s"]), "best": r["best_RRMSE"]} for r in rows]
        t = ui.table(columns=cols, rows=out, row_key="key").props("dense flat").classes("w-full text-xs")
        t.add_slot("body-cell-rrmse", r'''
            <q-td :props="props" :class="props.row.best ? 'text-weight-bold text-positive' : ''">{{ props.value }}</q-td>''')
        self.results_chart(rows)
        folder = Path(self.study.output_dir) / S._safe(self.study.name)
        with ui.row().classes("items-center gap-2"):
            ui.label(f"Saved as {folder / 'summary.csv'} and results.csv (one row per fit).") \
                .classes("text-xs text-grey-6")
            ui.button("Table designer", icon="table_chart", on_click=self.open_table_designer) \
                .props("flat dense no-caps size=sm") \
                .tooltip("Pick the columns and their order, or a datasets × models table of one score; export CSV, "
                         "Markdown or LaTeX")

    def results_chart(self, rows: list[dict]) -> None:
        """Median test RRMSE per dataset (groups) and model (bars), IQR in the tooltip; log scale."""
        models = list(dict.fromkeys(r["model"] for r in rows))
        datasets = list(dict.fromkeys(r["dataset"] for r in rows))
        at = {(r["dataset"], r["model"]): r for r in rows}
        series = []
        for m in models:
            data = []
            for ds in datasets:
                r = at.get((ds, m))
                v = r.get("RRMSE_median") if r else None
                data.append({"value": v, "iqr": r.get("RRMSE_iqr") if r else None} if v is not None else None)
            series.append({"name": m, "type": "scatter", "symbolSize": 11, "data": data})
        if not series:
            return
        ui.echart({
            "animation": False,
            "title": {"text": "Median test RRMSE (lower is better)", "left": "center",
                      "textStyle": {"fontSize": 12, "fontWeight": "normal"}},
            "tooltip": {"trigger": "item", ":formatter": "p => `${p.seriesName} on ${p.name}: ${p.value?.toPrecision(4)}`"
                        " + (p.data && p.data.iqr != null ? ` (IQR ${p.data.iqr.toPrecision(3)})` : '')"},
            "legend": {"bottom": 0, "type": "scroll"},
            "grid": {"left": 60, "right": 20, "top": 40, "bottom": 60},
            "xAxis": {"type": "category", "data": datasets, "splitLine": {"show": True}},
            "yAxis": {"type": "log", "name": "RRMSE", "nameLocation": "middle", "nameGap": 44},
            "series": series,
        }).classes("w-full").style(f"height: {300 + 12 * max(0, len(models) - 6)}px")

    def open_table_designer(self) -> None:
        from . import tabledesign as TD
        from . import tabledialog

        folder = Path(self.study.output_dir) / S._safe(self.study.name)
        tabledialog.open_designer({f"Study {self.study.name} (one row per dataset and model)":
                                   lambda: TD.study_rows(S.summary(self.jobs))},
                                  folder, S._safe(self.study.name),
                                  initial=TD.TableDesign(columns=list(TD.STUDY_DEFAULT), row_title="Dataset",
                                                         pivot="RRMSE_median"),
                                  registry=TD.study_columns(S.summary(self.jobs)))

    @ui.refreshable
    def fits_panel(self) -> None:
        rows = S.flat_rows(self.jobs)
        if not rows:
            ui.label("One row per fit (per split or fold) appears here.").classes("text-sm text-grey-7")
            return
        keys = ["dataset", "model", "repeat", "fold", "RRMSE", "NIS", "coverage", "time_s", "time_per_restart_s",
                "n_restarts", "n_train", "n_test"]
        cols = [{"name": k, "label": k, "field": k, "sortable": True,
                 "align": "left" if k in ("dataset", "model") else "right"} for k in keys]
        out = []
        for i, r in enumerate(rows):
            row = {"key": i}
            for k in keys:
                v = r.get(k)
                row[k] = _fmt(v, ".4g") if isinstance(v, float) else ("" if v is None else v)
            out.append(row)
        ui.table(columns=cols, rows=out, row_key="key").props("dense flat").classes("w-full text-xs")

    # ------------------------------------------------------------------ timer
    def tick(self) -> None:
        for line in self.runner.drain():
            self.console.push(line)
        running = self.runner.running
        self.run_btn.set_enabled(not running)
        self.skip_btn.set_visibility(running)
        self.stop_btn.set_visibility(running)
        if not self.jobs:
            return
        done = sum(j.status not in ("queued", "running") for j in self.jobs)
        cur = self.runner.current
        self.status.set_text(f"{done}/{len(self.jobs)} jobs done" + (f"; running {cur.label}" if cur else ""))
        if hasattr(self, "queue_table"):
            self.queue_table.rows = self.queue_rows(self.jobs)
            self.queue_table.update()
        n_rows = sum(len(j.rows) for j in self.jobs)
        if n_rows != getattr(self, "_shown_rows", -1) or (not running and getattr(self, "_was_running", False)):
            self._shown_rows = n_rows
            self.results_panel.refresh()
            self.fits_panel.refresh()
        self._was_running = running
