from gpplus_gui import settingsio as S


def test_export_import_reset(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "settings.json").write_text('{"verbosity": "debug"}')
    (cfg / "ui.json").write_text('{"dark": true}')
    (cfg / "other.txt").write_text("x")
    z = S.export_zip(tmp_path / "out" / "s.zip", cfg)
    (cfg / "settings.json").write_text('{"verbosity": "silent"}')
    backup = S.import_zip(z, cfg)
    assert (cfg / "settings.json").read_text() == '{"verbosity": "debug"}'
    assert (backup / "settings.json").read_text() == '{"verbosity": "silent"}'
    gone = S.reset(cfg)
    assert not (cfg / "settings.json").exists() and (gone / "ui.json").exists() and (cfg / "other.txt").exists()
