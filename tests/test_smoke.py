import gesturelink
from gesturelink.cli import main


def test_version():
    assert gesturelink.__version__ == "0.1.0"


def test_python_dash_m_entry_point(monkeypatch, capsys):
    import runpy
    import sys

    import pytest

    monkeypatch.setattr(sys, "argv", ["gesturelink"])
    # `python -m gesturelink` ends in SystemExit(main()), no command -> help + exit code 0
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("gesturelink", run_name="__main__")
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_help_without_command(capsys):
    assert main([]) == 0
    assert "info" in capsys.readouterr().out
