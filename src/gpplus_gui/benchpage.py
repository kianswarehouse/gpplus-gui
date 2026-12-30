"""The Benchmarks page: pick a slice of the paper's experiments, run it, watch it, compare.

Left: the plan (repository, suite, which problems / models / sizes / noise levels, runs
per job, where results go) and the job queue. Right: three tabs.

* Live: the job on show (the running one, or any job you click). Loss of every restart
  of the current fit as it trains, final loss by restart, test RRMSE and NIS of each run
  next to the paper's archived run with the same seed, and GPplus warnings.
* Results: one row per selected job: this run's median RRMSE / NIS against the paper's,
  read from the result files (so it also shows runs made outside the GUI).
* Console: the job's own output, at the verbosity chosen in Settings.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from nicegui import run, ui

from . import help as H
from . import benchmark as bm
from . import chartzoom, filepicker
from . import benchmonitor as mon
from .numfield import number_field
from .settings import SETTINGS, VERBOSITY, is_bench_repo

DEFAULT_PLAN = {"section": {"benchmarks"}, "problem": {"wing"}, "model": {"gpplus"}}


def _fmt(v, f=".4f") -> str:
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, f)


class BenchmarkPage:
    def __init__(self, runner: bm.BenchmarkRunner, open_settings: Callable[[], None],
                 open_studies: Optional[Callable[[], None]] = None):
        self.open_studies = open_studies
        self.runner = runner
        self.open_settings = open_settings
        self.suite: Optional[bm.Suite] = None
        self.jobs: list[bm.Job] = []
        self.selected: dict[str, set] = {}
        self.view: Optional[bm.Job] = None  # the job shown in the Live tab
        self.monitor: Optional[mon.JobMonitor] = None
        self.archive_cache: dict[str, dict] = {}
        self.result_cache: dict[str, tuple[float, dict]] = {}
        self.charts: dict[str, ui.echart] = {}
        self.polled = 0.0
        self.num_runs = 10
        self.skip_finished = True
        self.custom_out = False
        self.out_dir = SETTINGS.bench_output
        self.loading = False
        self.load_error = ""

    # ------------------------------------------------------------------ layout
    def build(self) -> None:
        with ui.splitter(value=34, limits=(24, 60)).classes("w-full").style("height: calc(100vh - var(--gp-top) - var(--gp-foot, 0px))") as split:
            with split.before:
                with ui.scroll_area().classes("w-full h-full"):
                    with ui.column().classes("w-full p-3 gap-2"):
                        self.plan_panel()
                        self.queue_panel()
            with split.after:
                with ui.column().classes("w-full h-full gap-0"):
                    with ui.tabs().classes("w-full").props("dense inline-label no-caps align=left") as tabs:
                        ui.tab("live", label="Live", icon="monitor_heart")
                        ui.tab("results", label="Results vs paper", icon="leaderboard")
                        ui.tab("console", label="Job console", icon="terminal")
                    with ui.tab_panels(tabs, value="live").classes("w-full grow").style("overflow: auto") \
                            .props("keep-alive") as self.tabs:
                        with ui.tab_panel("live").classes("p-2"):
                            self.live_panel()
                        with ui.tab_panel("results").classes("p-2"):
                            self.results_panel()
                        with ui.tab_panel("console").classes("p-2 h-full"):
                            self.console = ui.log(max_lines=6000).classes("w-full text-xs gp-soft") \
                                .style("height: calc(100vh - var(--gp-top) - var(--gp-foot, 0px) - 60px)")
        ui.timer(0.5, self.tick)

    # ------------------------------------------------------------------ plan
    @ui.refreshable
    def plan_panel(self) -> None:
        ui.label("Benchmarks").classes("text-lg font-semibold")
        ui.label("Rerun the paper's experiment scripts exactly as the repository's runner does (same jobs, seeds "
                 "and result files), and watch every fit train.").classes("text-xs text-grey-7")
        H.in_progress("benchmarks")
        H.how_to("benchmarks")
        with ui.row().classes("w-full items-center no-wrap gap-2 rounded px-2 py-1 gp-soft") \
                .style("border: 1px solid #9aa1ab"):
            ui.icon("auto_awesome", color="primary")
            ui.label("No experiments repository needed for your own benchmarks: Studies > Add a dataset > Generated "
                     "test problems builds problems x training sizes x noise levels x seeds, each with a fixed test "
                     "set, and compares any models on them (results table, chart, LaTeX).").classes("text-xs grow")
            if self.open_studies:
                ui.button("Open Studies", icon="arrow_forward", on_click=self.open_studies) \
                    .props("flat dense no-caps size=sm")
        ui.label("Paper reruns (below) need the GP-vs-TabPFN-vs-GPyTorch repository.").classes("text-xs font-medium mt-1")
        repo = SETTINGS.bench_repo
        ok = bool(repo) and is_bench_repo(repo)
        with ui.card().classes("w-full p-2"):
            with ui.row().classes("items-center gap-2 w-full no-wrap"):
                ui.icon("check_circle" if ok else "error", color="positive" if ok else "negative")
                with ui.column().classes("gap-0 grow"):
                    ui.label("Experiments repository").classes("text-xs text-grey-7")
                    ui.label(repo or "not set").classes("text-sm break-all")
                ui.button(icon="settings", on_click=self.open_settings).props("flat dense round") \
                    .tooltip("Repository, Python and verbosity are in Settings")
            ui.label(f"Python: {SETTINGS.python()}  ·  GPplus verbosity: {VERBOSITY[SETTINGS.verbosity][0]}") \
                .classes("text-xs text-grey-7 break-all")
            if not ok:
                ui.label("Set the folder of your GP-vs-TabPFN-vs-GPyTorch checkout in Settings (gear, top right).") \
                    .classes("text-xs text-negative")
        with ui.row().classes("w-full items-center gap-2"):
            ui.select({"regression": bm.RegressionSuite.title}, value="regression", label="Suite") \
                .props("dense outlined").classes("grow")
            ui.button("Load jobs", icon="playlist_add", on_click=self.load_jobs).props("unelevated dense") \
                .set_enabled(ok and not self.loading)
        ui.label("Bayesian optimization and calibration suites will plug in here later.") \
            .classes("text-xs text-grey-6")
        if self.loading:
            with ui.row().classes("items-center gap-2"):
                ui.spinner(size="sm")
                ui.label("Asking the repository for its job list...").classes("text-xs")
        if self.load_error:
            ui.label(self.load_error).classes("text-xs text-negative whitespace-pre-wrap")
        if not self.jobs:
            return
        for name in self.suite.filters:
            values = sorted({bm.job_field(j, name) for j in self.jobs}, key=lambda v: (str(type(v)), v))
            sel = self.selected.setdefault(name, set(values))
            with ui.column().classes("w-full gap-0"):
                with ui.row().classes("items-center gap-2"):
                    ui.label({"section": "Section", "problem": "Problem", "model": "Model",
                              "train_size": "Training size", "noise": "Noise"}.get(name, name)) \
                        .classes("text-xs font-medium text-grey-8")
                    ui.link("all", "#").classes("text-xs").on("click.prevent", lambda n=name, v=values: self.set_all(n, v))
                    ui.link("none", "#").classes("text-xs").on("click.prevent", lambda n=name: self.set_all(n, []))
                with ui.row().classes("gap-1"):
                    for v in values:
                        ui.chip(self.suite.label(name, v), selectable=True, selected=v in sel,
                                on_selection_change=lambda e, n=name, v=v: self.toggle(n, v, e.value)) \
                            .props("dense outline square").classes("text-xs")
        with ui.row().classes("w-full items-center gap-3"):
            number_field("Runs per job", value=self.num_runs, min=1, max=50, step=1, format="%d", integer=True,
                         on_commit=lambda v: self._set("num_runs", int(v))).props("dense outlined") \
                .classes("w-28").tooltip("The paper uses 10 (training sets / seeds per configuration)")
            ui.switch("Skip finished jobs", value=self.skip_finished,
                      on_change=lambda e: self._set("skip_finished", e.value)).props("dense") \
                .tooltip("A job counts as finished when a result file with at least this many runs exists")
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            ui.switch("Save to another folder", value=self.custom_out,
                      on_change=lambda e: (self._set("custom_out", e.value), self.plan_panel.refresh())) \
                .props("dense").tooltip("Off: the repository's results/regression_results/regression_new_results")
            if self.custom_out:
                out_in = ui.input(placeholder="folder for this run's results", value=self.out_dir,
                                  on_change=lambda e: self._set("out_dir", e.value)).props("dense outlined") \
                    .classes("grow")
                ui.button(icon="folder_open", on_click=filepicker.browse_into(out_in, "folder", "folder")) \
                    .props("flat dense round").tooltip("Choose the folder")
        self.selection_summary()
        with ui.row().classes("w-full gap-2"):
            self.run_btn = ui.button("Run selected", icon="play_arrow", on_click=self.run_selected) \
                .props("unelevated color=positive")
            self.skip_btn = ui.button("Skip job", icon="skip_next", on_click=self.runner.skip).props("flat")
            self.stop_btn = ui.button("Stop", icon="stop", on_click=self.stop).props("flat color=negative")
        self._buttons()

    def _set(self, name, value) -> None:
        setattr(self, name, value)
        if name in ("num_runs",):
            self.selection_summary.refresh()

    def set_all(self, name: str, values) -> None:
        self.selected[name] = set(values)
        self.plan_panel.refresh()
        self.queue_panel.refresh()
        self.results_panel.refresh()

    def toggle(self, name: str, value, on: bool) -> None:
        (self.selected[name].add if on else self.selected[name].discard)(value)
        self.selection_summary.refresh()
        self.queue_panel.refresh()
        self.results_panel.refresh()

    def chosen(self) -> list[bm.Job]:
        if not self.suite:
            return []
        out = []
        for j in self.jobs:
            if all(bm.job_field(j, n) in self.selected.get(n, set()) for n in self.suite.filters):
                out.append(j)
        return out

    @ui.refreshable
    def selection_summary(self) -> None:
        jobs = self.chosen()
        done = sum(bool(j.spec.get("done")) for j in jobs)
        fits = sum(int(self.num_runs) * (16 if j.spec.get("kind") in ("gp", "gpytorch") else 1) for j in jobs)
        ui.label(f"{len(jobs)} jobs selected ({done} already have results in the repository's folder), about "
                 f"{fits} model fits with 16 restarts each for the GP jobs.").classes("text-xs text-grey-8")

    async def load_jobs(self) -> None:
        self.loading, self.load_error = True, ""
        self.plan_panel.refresh()
        try:
            suite = bm.RegressionSuite(Path(SETTINGS.bench_repo), SETTINGS.python())
            jobs = await run.io_bound(suite.list_jobs)
            self.suite, self.jobs = suite, jobs
            values = {n: {bm.job_field(j, n) for j in jobs} for n in suite.filters}
            self.selected = {n: set(DEFAULT_PLAN[n]) & values[n] if n in DEFAULT_PLAN and DEFAULT_PLAN[n] & values[n]
                             else set(values[n]) for n in suite.filters}
            self.archive_cache.clear()
        except Exception as exc:  # noqa: BLE001
            self.load_error = str(exc)
        finally:
            self.loading = False
        self.plan_panel.refresh()
        self.queue_panel.refresh()
        self.results_panel.refresh()

    def run_selected(self) -> None:
        jobs = self.chosen()
        if not jobs:
            ui.notify("Select at least one job.", type="warning")
            return
        if self.runner.running:
            ui.notify("Benchmarks are already running.", type="warning")
            return
        out = Path(self.out_dir).expanduser() if self.custom_out and self.out_dir.strip() else None
        if self.custom_out and out is None:
            ui.notify("Choose the folder for the results, or switch off 'Save to another folder'.", type="warning")
            return
        if out is not None:
            SETTINGS.bench_output = str(out)
            SETTINGS.save()
        self.runner.start(self.suite, jobs, env=SETTINGS.script_env(),
                          timeout_s=float(SETTINGS.timeout_hours) * 3600.0,
                          skip_finished=self.skip_finished, num_runs=self.num_runs, output_root=out,
                          warmup=SETTINGS.warmup_at_start)
        self.view, self.monitor = None, None
        self.console.clear()
        self.queue_panel.refresh()
        self.tabs.set_value("live")

    def stop(self) -> None:
        self.runner.stop()
        ui.notify("Stopping the current job. Jobs not started stay in the queue.")

    def _buttons(self) -> None:
        if not hasattr(self, "run_btn"):
            return
        running = self.runner.running
        self.run_btn.set_enabled(not running and bool(self.jobs))
        self.skip_btn.set_enabled(running)
        self.stop_btn.set_enabled(running)

    # ------------------------------------------------------------------ queue
    @ui.refreshable
    def queue_panel(self) -> None:
        jobs = self.runner.queue if self.runner.queue else self.chosen()
        if not jobs:
            return
        ui.separator()
        with ui.row().classes("items-center w-full"):
            ui.label("Queue" if self.runner.queue else "Selected jobs").classes("font-medium")
            ui.space()
            self.queue_note = ui.label("").classes("text-xs text-grey-7")
        cols = [{"name": "status", "label": "", "field": "status", "align": "left"},
                {"name": "label", "label": "Job", "field": "label", "align": "left"},
                {"name": "runs", "label": "Runs", "field": "runs", "align": "right"},
                {"name": "time", "label": "Time", "field": "time", "align": "right"}]
        self.queue_table = ui.table(columns=cols, rows=self.queue_rows(jobs), row_key="key") \
            .props("dense flat wrap-cells").classes("w-full text-xs")
        self.queue_table.add_slot("body-cell-status", r'''
            <q-td :props="props">
              <q-icon :name="props.row.icon" :color="props.row.color" size="18px">
                <q-tooltip>{{ props.row.status }}{{ props.row.message ? ': ' + props.row.message : '' }}</q-tooltip>
              </q-icon>
            </q-td>''')
        self.queue_table.on("rowClick", lambda e: self.show_job(e.args[1]["key"]))
        ui.label("Click a job to show it in the Live tab (finished jobs replay their training).") \
            .classes("text-xs text-grey-6")

    def queue_rows(self, jobs) -> list[dict]:
        rows = []
        for j in jobs:
            status = j.status if self.runner.queue else ("done" if j.spec.get("done") else "queued")
            runs = ""
            if j is self.runner.current and self.monitor is not None and self.view is j:
                runs = f"{self.runs_done(j)}/{j.spec.get('num_runs')}"
            rows.append({"key": j.key, "label": j.label, "status": status, "icon": bm.STATUS_ICONS.get(status, "help"),
                         "color": bm.STATUS_COLORS.get(status, "grey"), "message": j.message,
                         "runs": runs, "time": bm.fmt_duration(j.elapsed)})
        return rows

    def runs_done(self, job: bm.Job) -> int:
        if self.monitor is None:
            return 0
        return min(len(self.monitor.evals_for(m)) for m in job.eval_models)

    def find(self, key: str) -> Optional[bm.Job]:
        for j in (self.runner.queue or []) + self.jobs:
            if j.key == key:
                return j
        return None

    def show_job(self, key: str) -> None:
        job = self.find(key)
        if job is None:
            return
        self.view = job
        folder = job.monitor_dir
        if folder is None:  # a job run earlier (maybe in another session): its events stay in _jobs/
            root = self.runner.output_root or (self.suite.results_dir if self.suite else None)
            cand = root / "_jobs" / f"{job.key}.monitor" if root is not None else None
            folder = cand if cand is not None and cand.is_dir() else None
            log = root / "_jobs" / f"{job.key}.log" if root is not None else None
            if log is not None and log.is_file():
                job.log_path = log
        self.monitor = mon.JobMonitor(folder) if folder is not None else None
        if self.monitor is not None:
            self.monitor.poll()
        if job.log_path and job.log_path.exists() and job is not self.runner.current:
            self.console.clear()
            for line in job.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-3000:]:
                self.console.push(line)
        self.live_panel.refresh()
        self.tabs.set_value("live")

    # ------------------------------------------------------------------ live
    @ui.refreshable
    def live_panel(self) -> None:
        self.charts = {}
        job = self.view
        if job is None:
            with ui.column().classes("w-full items-center p-8 gap-2 text-grey-7"):
                ui.icon("monitor_heart", size="48px")
                ui.label("Load the jobs, pick a slice and press Run. The running job shows here: every restart's loss "
                         "as it trains, the test scores of each run next to the paper's, and GPplus's warnings.") \
                    .classes("text-sm text-center max-w-xl")
                ui.label("Click any job in the list to look at it, finished ones included.").classes("text-xs")
            return
        with ui.row().classes("w-full items-center gap-2"):
            ui.icon(bm.STATUS_ICONS.get(job.status, "help"), color=bm.STATUS_COLORS.get(job.status, "grey"))
            ui.label(job.label).classes("font-medium")
            ui.space()
            self.live_time = ui.label("").classes("text-xs text-grey-7")
        need = int(job.spec.get("num_runs") or 10)
        with ui.row().classes("w-full items-center gap-2"):
            self.run_progress = ui.linear_progress(value=0, show_value=False).props("rounded size=10px") \
                .classes("grow")
            self.run_label = ui.label(f"0 of {need} runs").classes("text-xs w-28 text-right")
        self.live_status = ui.label("" if self.monitor else "No training events for this job (not run from "
                                    "the GUI yet). The paper's numbers are below.").classes("text-sm")
        self.stat_row = ui.row().classes("w-full gap-2")
        with ui.grid(columns=2).classes("w-full gap-2"):
            self.charts["loss"] = ui.echart({}).classes("w-full h-72")
            self.charts["final"] = ui.echart({}).classes("w-full h-72")
            self.charts["rrmse"] = ui.echart({}).classes("w-full h-64")
            self.charts["nis"] = ui.echart({}).classes("w-full h-64")
        ui.label("Per-run charts: each run uses the same seed and data as the paper's run with the same number, so "
                 "the points should sit on top of each other.").classes("text-xs text-grey-6")
        with ui.row().classes("items-center gap-2 mt-2"):
            ui.icon("warning", color="warning")
            ui.label("GPplus warnings").classes("font-medium")
            self.warn_count = ui.badge("0", color="grey")
        self.warn_box = ui.column().classes("w-full gap-0")
        self.update_live(force=True)

    def archive(self, job: bm.Job) -> dict[str, list[dict]]:
        if job.key not in self.archive_cache:
            folder = self.suite.archive_dir(job) if self.suite else None
            self.archive_cache[job.key] = bm.job_metrics(folder, job) if folder else {}
        return self.archive_cache[job.key]

    def update_live(self, force: bool = False) -> None:
        job = self.view
        if job is None or not self.charts:
            return
        changed = self.monitor.poll() if self.monitor is not None else False
        self.live_time.text = (f"{job.status} · {bm.fmt_duration(job.elapsed)}" if job.started else job.status)
        if not (changed or force):
            return
        need = int(job.spec.get("num_runs") or 10)
        done = self.runs_done(job)
        self.run_progress.value = min(1.0, done / max(1, need))
        self.run_label.text = f"{done} of {need} runs"
        fit = self.monitor.current if self.monitor else None
        if self.monitor is not None:
            self.live_status.text = self.monitor.status()
        if fit is not None and fit.restarts:
            self._set_chart("loss", mon.fit_loss_chart(fit))
            self._set_chart("final", mon.final_loss_chart(fit))
        else:
            for k in ("loss", "final"):
                self._set_chart(k, {"title": {"text": "No restart has reported yet" if self.monitor else
                                              "Training traces appear here while a job runs",
                                              "left": "center", "top": "middle",
                                              "textStyle": {"fontSize": 12, "color": "#999", "fontWeight": "normal"}}})
        arch = self.archive(job)
        model = job.eval_models[0]
        block = next((k for k, v in bm.BLOCK_MODEL.items() if v == model), "gp_data")
        for metric in ("RRMSE", "NIS"):
            series = {}
            if arch.get(block):  # the same runs as this one (the paper ran 10 per job)
                series["paper archive"] = [m.get(metric) for m in arch[block]][:need]
            if self.monitor is not None:
                series["this run"] = self.monitor.metric_series(model, metric)
            self._set_chart(metric.lower(), mon.run_metric_chart(metric, series))
        self.stats(job, arch.get(block, []), model)
        self.warnings()

    def stats(self, job, archived: list[dict], model: str) -> None:
        self.stat_row.clear()
        new_r = self.monitor.metric_series(model, "RRMSE") if self.monitor else []
        new_n = self.monitor.metric_series(model, "NIS") if self.monitor else []
        old_r = [m.get("RRMSE") for m in archived][:len(new_r)] if new_r else [m.get("RRMSE") for m in archived]
        fit = self.monitor.current if self.monitor else None

        def box(title, value, note=""):
            with ui.card().classes("p-2 gap-0 min-w-[9rem]"):
                ui.label(title).classes("text-xs text-grey-7")
                ui.label(value).classes("text-base font-medium")
                if note:
                    ui.label(note).classes("text-xs text-grey-6")

        with self.stat_row:
            s_new, s_old = bm.summarize(new_r), bm.summarize(old_r)
            box("Median RRMSE, this run", _fmt(s_new.get("median")), f"{s_new['n']} runs" if s_new["n"] else "")
            box("Median RRMSE, paper", _fmt(s_old.get("median")),
                f"same {s_old['n']} runs" if new_r and s_old["n"] else (f"{s_old['n']} runs" if s_old["n"] else ""))
            if new_r and archived:
                pairs = [(a, b) for a, b in zip(new_r, [m.get("RRMSE") for m in archived]) if a and b]
                if pairs:
                    worst = max(abs(a - b) / abs(b) for a, b in pairs)
                    box("Largest per-run difference", f"{100 * worst:.3g} %",
                        "reproduced" if worst < 1e-3 else "differs from the paper")
            s_nis = bm.summarize(new_n)
            if s_nis["n"]:
                box("Median NIS, this run", _fmt(s_nis.get("median")))
            if fit is not None and fit.end:
                box(f"Fit {fit.number}: restarts at best", f"{fit.end.get('n_near_best')} of {fit.end.get('n_ok')}",
                    f"{fit.end.get('seconds', 0):.1f} s")

    def warnings(self) -> None:
        if self.monitor is None:
            self.warn_count.text = "0"
            return
        ws = self.monitor.warnings()
        self.warn_count.text = str(len(ws))
        self.warn_count.props(f"color={'warning' if ws else 'grey'}")
        self.warn_box.clear()
        fits = {f.id: f.number for f in self.monitor.fits.values()}
        with self.warn_box:
            if not ws:
                ui.label("None so far.").classes("text-xs text-grey-6")
            # same message in many fits: show it once with a count
            grouped: dict[str, list] = {}
            for w in ws:
                grouped.setdefault(w.get("message", ""), []).append(w)
            for msg, items in list(grouped.items())[-60:]:
                where = sorted({fits.get(w.get("fit")) for w in items if fits.get(w.get("fit"))})
                tag = f" (fit {', '.join(map(str, where[:8]))}{'...' if len(where) > 8 else ''})" if where else ""
                ui.label(f"{'×' + str(len(items)) + ' ' if len(items) > 1 else ''}{msg}{tag}") \
                    .classes("text-xs text-orange-9")

    def _set_chart(self, key: str, opt: dict) -> None:
        el = self.charts.get(key)
        if el is None:
            return
        opt = chartzoom.add_zoom(dict(opt))
        if len(opt.get("series", [])) == len(el.options.get("series", [])):
            opt = chartzoom.without_zoom_state(opt)  # merged into the chart: the user's zoom stays
        el.options.clear()
        el.options.update(opt)
        el.update()

    # ------------------------------------------------------------------ results
    @ui.refreshable
    def results_panel(self) -> None:
        jobs = self.chosen()
        if not jobs:
            ui.label("Load the jobs to compare this run's results with the paper's archive.") \
                .classes("text-sm text-grey-7")
            return
        with ui.row().classes("w-full items-center"):
            ui.label("Median over runs, from the result files. 'Paper' is the archived run in *_original_results, "
                     "cut to the same runs (seeds) as this one.").classes("text-xs text-grey-7")
            ui.space()
            ui.button("Refresh", icon="refresh", on_click=self.results_panel.refresh).props("flat dense")
        rows = self.result_rows(jobs)
        cols = [{"name": k, "label": lbl, "field": k, "align": "right" if k not in ("label",) else "left",
                 "sortable": True} for k, lbl in (
            ("label", "Job"), ("runs", "Runs"), ("rrmse_new", "RRMSE"), ("rrmse_paper", "RRMSE paper"),
            ("diff", "Δ median"), ("worst", "Largest per-run Δ"), ("nis_new", "NIS"), ("nis_paper", "NIS paper"),
            ("time", "Train s/run"))]
        t = ui.table(columns=cols, rows=rows, row_key="key").props("dense flat wrap-cells").classes("w-full text-xs")
        t.on("rowClick", lambda e: self.show_job(e.args[1]["key"]))
        pts_new = [[r["label"], r["_rn"]] for r in rows if r["_rn"] is not None]
        pts_old = [[r["label"], r["_ro"]] for r in rows if r["_ro"] is not None]
        if pts_new or pts_old:
            labels = [r["label"] for r in rows]
            ui.echart(chartzoom.add_zoom({
                "title": {"text": "Median test RRMSE per job", "left": "center",
                          "textStyle": {"fontSize": 12, "fontWeight": "normal"}},
                "legend": {"bottom": 0}, "tooltip": {"trigger": "item"},
                "grid": {"left": 70, "right": 20, "top": 32, "bottom": 40, "containLabel": True},
                "yAxis": {"type": "category", "data": labels, "axisLabel": {"fontSize": 9}},
                "xAxis": {"type": "log", "scale": True, "axisLabel": {"fontSize": 9}},
                "series": [
                    {"name": "paper archive", "type": "scatter", "symbol": "diamond", "symbolSize": 11,
                     "itemStyle": {"color": "#e0a33a"}, "data": [[v, l] for l, v in pts_old]},
                    {"name": "this run", "type": "scatter", "symbolSize": 8, "itemStyle": {"color": "#2f6fd6"},
                     "data": [[v, l] for l, v in pts_new]},
                ],
                "animation": False,
            })).classes("w-full").style(f"height: {max(220, 26 * len(rows) + 90)}px")

    def result_rows(self, jobs) -> list[dict]:
        rows = []
        for j in jobs:
            new = bm.job_metrics(Path(j.spec["save_path"]), j)
            old = self.archive(j)
            block = j.result_keys[0]
            nm, om = new.get(block, []), old.get(block, [])
            if nm and len(om) > len(nm):  # compare with the paper's runs that used the same seeds
                om = om[:len(nm)]
            pairs = [(a.get("RRMSE"), b.get("RRMSE")) for a, b in zip(nm, om) if a.get("RRMSE") and b.get("RRMSE")]
            worst = max((abs(a - b) / abs(b) for a, b in pairs), default=None)
            rn = bm.summarize([m.get("RRMSE") for m in nm])
            ro = bm.summarize([m.get("RRMSE") for m in om])
            nn = bm.summarize([m.get("NIS") for m in nm])
            no = bm.summarize([m.get("NIS") for m in om])
            tt = bm.summarize([m.get("Full_Train_Time", m.get("Total_Time")) for m in nm])
            diff = None
            if rn.get("median") and ro.get("median"):
                diff = 100 * (rn["median"] - ro["median"]) / ro["median"]
            rows.append({"key": j.key, "label": j.label, "runs": rn["n"] or "", "rrmse_new": _fmt(rn.get("median")),
                         "rrmse_paper": _fmt(ro.get("median")), "diff": "-" if diff is None else f"{diff:+.2f} %",
                         "worst": "-" if worst is None else f"{100 * worst:.2g} %",
                         "nis_new": _fmt(nn.get("median")), "nis_paper": _fmt(no.get("median")),
                         "time": _fmt(tt.get("median"), ".1f"), "_rn": rn.get("median"), "_ro": ro.get("median")})
        return rows

    # ------------------------------------------------------------------ timer
    def tick(self) -> None:
        lines = self.runner.drain()
        if lines and (self.view is None or self.view is self.runner.current):
            for line in lines:
                self.console.push(line)
        cur = self.runner.current
        if cur is not None and self.view is not cur and (self.view is None or self.view.status != "running"):
            self.view = cur  # follow the running job
            self.monitor = mon.JobMonitor(cur.monitor_dir) if cur.monitor_dir else None
            self.live_panel.refresh()
        self._buttons()
        now = time.time()
        if now - self.polled < max(0.25, float(SETTINGS.refresh_s)):
            return
        self.polled = now
        try:
            self.update_live()
        except Exception as exc:  # noqa: BLE001  (watching must never stop the run)
            self.console.push(f"[live view] {exc}")
        if self.runner.queue and hasattr(self, "queue_table"):
            self.queue_table.rows = self.queue_rows(self.runner.queue)
            self.queue_table.update()
            done = sum(j.status in ("ok", "skipped", "error", "timeout", "stopped") for j in self.runner.queue)
            self.queue_note.text = (f"{done} of {len(self.runner.queue)} done"
                                    + (" · running" if self.runner.running else " · finished"))
            if self.runner.finished_at and not getattr(self, "_announced", None) == self.runner.finished_at:
                self._announced = self.runner.finished_at
                bad = sum(j.status in ("error", "timeout") for j in self.runner.queue)
                ui.notify(f"Benchmarks finished: {done} jobs" + (f", {bad} failed" if bad else ""),
                          type="warning" if bad else "positive")
                self.results_panel.refresh()
