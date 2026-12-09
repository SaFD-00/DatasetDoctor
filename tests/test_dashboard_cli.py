"""The optional dashboard keeps the annotrepair CLI and core workflows independent."""
from pathlib import Path

from annotrepair import cli, dashboard


def test_dashboard_parser_defaults():
    args = cli.parser().parse_args(["dashboard"])
    assert args.runs_root == Path("runs")
    assert args.host == "127.0.0.1" and args.port == 8080 and args.refresh_interval == 1.0
    assert args.dataset is None


def test_dashboard_cli_dispatches_explicit_local_server_arguments(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(dashboard, "serve_dashboard", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert cli.main(["dashboard", "--runs-root", str(tmp_path), "--host", "127.0.0.1",
                     "--port", "9080", "--refresh-interval", "0.2", "--dataset", str(tmp_path / "data")]) == 0
    assert calls == [((tmp_path,), {"host": "127.0.0.1", "port": 9080, "refresh_interval": .2,
                                  "dataset": tmp_path / "data"})]


def test_dashboard_cli_reports_dependency_error(monkeypatch, capsys):
    def missing(*args, **kwargs):
        raise RuntimeError("Install .[dashboard]")
    monkeypatch.setattr(dashboard, "serve_dashboard", missing)
    assert cli.main(["dashboard"]) == 2
    assert "Install .[dashboard]" in capsys.readouterr().err
