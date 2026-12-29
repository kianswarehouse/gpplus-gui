from gpplus_gui import warmup


def test_warmup_fit_runs():
    ok, seconds, error = warmup.run(timeout_s=600)
    assert ok, error
    assert seconds > 0


def test_warmup_reports_a_missing_python():
    ok, _, error = warmup.run(python="no-such-python-here")
    assert not ok and "could not start" in error


def test_background_warmup_can_be_stopped():
    proc = warmup.start()
    assert proc is not None
    warmup.stop(proc)
    assert proc.poll() is not None


def test_env_overrides_the_callers_verbosity():
    env = warmup._env({"GPPLUS_VERBOSITY": "debug", "FOO": "1"})
    assert env["GPPLUS_VERBOSITY"] == "silent" and env["FOO"] == "1"


def test_background_warmup_with_the_apps_env():
    from gpplus_gui.settings import SETTINGS

    proc = warmup.start(env=SETTINGS.script_env())
    assert proc is not None
    warmup.stop(proc)
