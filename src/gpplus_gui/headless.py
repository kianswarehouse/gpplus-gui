"""Run a study without the GUI, keeping every fit's ``.gprun`` (training history) and trained model.

The Studies page runs each (dataset, model, repeat) job as one generated script and keeps only its scores.
This runner writes the same job folders, ``scores.jsonl``, ``done.json``, ``results.csv`` and ``summary.csv``,
so the Studies page shows the results, and turns the training recording on, so every GP+ fit also leaves
``<dataset>_<model>.gprun`` (``_fold<k>`` per fold) and its ``_model.pth`` / ``_model.json`` in the job folder,
for the Training view.

Command line (one training config at a time; shard a study over a few processes)::

    python -m gpplus_gui.headless my.study.json                  # every job, one after another
    python -m gpplus_gui.headless my.study.json --shard 0/3      # jobs 0, 3, 6, ... (start 1/3, 2/3 alongside)
    python -m gpplus_gui.headless my.study.json --collect        # only rebuild results.csv / summary.csv

Finished jobs (``done.json``) are skipped, so a stopped run resumes. Results from elsewhere (other methods,
earlier experiments) join a study's table through ``import_rows``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

from . import study as S


def study_folder(study: S.Study, base: Optional[Path]) -> Path:
    return S._resolve(study.output_dir, base) / S._safe(study.name)


def job_script(job: S.StudyJob, base: Optional[Path], record: bool = True, save_model: bool = True) -> str:
    """The job's script: the Studies page's, with the training history and the model saved (GP+ jobs)."""
    from .codegen import generate_script

    if job.model.kind != "gpplus":
        return job.script(base)
    spec = job.build_spec(base)
    spec.train = replace(spec.train, record=bool(record))
    return generate_script(spec, save_model=save_model)


def run_job(job: S.StudyJob, out_dir: Path, base: Optional[Path], *, python: str = sys.executable,
            timeout_s: float = 3600, record: bool = True, save_model: bool = True, skip_finished: bool = True,
            env: Optional[dict] = None, echo: bool = True) -> S.StudyJob:
    folder = job.folder(out_dir)
    result_file, done_file = folder / "scores.jsonl", folder / "done.json"
    if skip_finished and done_file.exists():
        job.rows, job.status = S.read_rows(result_file), "skipped"
        return job
    if job.error:
        job.status = "error"
        return job
    folder.mkdir(parents=True, exist_ok=True)
    try:
        text = job_script(job, base, record, save_model)
    except Exception as exc:  # noqa: BLE001
        job.status, job.error = "error", f"Cannot build this combination: {exc}"
        return job
    (folder / "script.py").write_text(text, encoding="utf-8")
    result_file.unlink(missing_ok=True)
    run_env = {**os.environ, **(env or {}), "GPPLUS_STUDY_RESULT": str(result_file), "PYTHONIOENCODING": "utf-8"}
    job.status, job.started = "running", time.time()
    if echo:
        print(f"== {job.label}  ->  {folder}", flush=True)
    with open(folder / "log.txt", "w", encoding="utf-8") as log:
        try:
            code = subprocess.run([python, "-u", "script.py"], cwd=folder, env=run_env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            code = None
    job.ended = time.time()
    job.rows = S.read_rows(result_file)
    if code == 0:
        job.status = "ok"
        done_file.write_text(json.dumps({"seconds": job.ended - job.started}), encoding="utf-8")
    elif code is None:
        job.status, job.error = "timeout", f"Stopped after {timeout_s:g} s."
    else:
        job.status, job.error = "error", S._last_error(folder / "log.txt")
    if echo:
        scores = ", ".join(f"RRMSE {r.get('RRMSE'):.4f}" for r in job.rows if r.get("RRMSE") is not None)
        print(f"   {job.status} in {job.ended - job.started:.1f} s  {scores}  {job.error}", flush=True)
    return job


def collect(study: S.Study, base: Optional[Path]) -> tuple[list[S.StudyJob], Path, Path]:
    """Read every job's scores from its folder and write ``results.csv`` and ``summary.csv``."""
    out_dir = study_folder(study, base)
    jobs = study.jobs(base)
    for job in jobs:
        f = job.folder(out_dir)
        job.rows = S.read_rows(f / "scores.jsonl")
        job.status = "ok" if (f / "done.json").exists() else ("queued" if not job.rows else "partial")
    res, summ = S.write_results(jobs, out_dir)
    return jobs, res, summ


def run_study(path, shard: tuple[int, int] = (0, 1), *, python: str = sys.executable, record: bool = True,
              save_model: bool = True, skip_finished: bool = True, env: Optional[dict] = None,
              echo: bool = True) -> list[S.StudyJob]:
    """Run the jobs of ``shard`` (index, count) of a ``.study.json``, then rebuild the tables."""
    path = Path(path).resolve()
    study, base = S.Study.load(path), path.parent
    out_dir = study_folder(study, base)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "study.json").exists():
        study.save(out_dir / "study.json")
    k, n = shard
    mine = [j for i, j in enumerate(study.jobs(base)) if i % n == k]
    if echo:
        print(f"Study {study.name}: {len(mine)} jobs in shard {k}/{n}; output {out_dir}", flush=True)
    for job in mine:
        run_job(job, out_dir, base, python=python, timeout_s=float(study.timeout_s), record=record,
                save_model=save_model, skip_finished=skip_finished, env=env, echo=echo)
    collect(study, base)
    return mine


def import_rows(out_dir, dataset: str, model: str, repeat: int, rows: list[dict], seconds: Optional[float] = None) -> Path:
    """Put results made elsewhere into a study folder, as a finished job of (``dataset``, ``model``, ``repeat``).

    ``rows``: one dict per fit, with any of ``RRMSE``, ``NIS``, ``coverage``, ``time_s``, ``fold``, ``n_restarts``,
    ``n_train``, ``n_test`` (more keys become extra columns). The study file must list the dataset and the model
    (an imported model: ``{"name": ..., "kind": "external", "model": "imported:none"}``; it never runs because its
    jobs are finished). Then ``collect`` (or the Studies page's Run, which skips finished jobs) shows them.
    """
    folder = Path(out_dir) / S._safe(dataset) / S._safe(model) / f"rep{int(repeat)}"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "scores.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"fold": None, **r}) + "\n")
    (folder / "done.json").write_text(json.dumps({"seconds": seconds, "imported": True}), encoding="utf-8")
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gpplus_gui.headless", description=__doc__.split("\n\n")[0])
    ap.add_argument("study", help="a .study.json file")
    ap.add_argument("--shard", default="0/1", help="k/n: run jobs k, k+n, k+2n, ... (default 0/1 = all)")
    ap.add_argument("--python", default=sys.executable, help="Python for the job scripts (default: this one)")
    ap.add_argument("--no-record", action="store_true", help="no .gprun files (scores only, as the Studies page)")
    ap.add_argument("--no-model", action="store_true", help="do not save the trained models")
    ap.add_argument("--rerun", action="store_true", help="run finished jobs again")
    ap.add_argument("--collect", action="store_true", help="only rebuild results.csv and summary.csv")
    a = ap.parse_args(argv)
    if a.collect:
        p = Path(a.study).resolve()
        _, res, summ = collect(S.Study.load(p), p.parent)
        print(f"Wrote {res} and {summ}")
        return 0
    k, n = (int(x) for x in a.shard.split("/"))
    jobs = run_study(a.study, (k, n), python=a.python, record=not a.no_record, save_model=not a.no_model,
                     skip_finished=not a.rerun)
    bad = [j for j in jobs if j.status in ("error", "timeout")]
    for j in bad:
        print(f"FAILED {j.label}: {j.error}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
