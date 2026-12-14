"""Tests for the reconfigure-cable command line interface."""
import os

import pytest
from typer.testing import CliRunner

from reconfigure_cable import cli

runner = CliRunner()


@pytest.fixture
def restart_files(tmp_path):
    """Empty stand-ins for the source and target restart files."""
    source = tmp_path / 'source.dump'
    target = tmp_path / 'target.dump'
    source.touch()
    target.touch()
    return source, target


def test_help_lists_all_options():
    result = runner.invoke(cli.app, ['--help'])
    assert result.exit_code == 0
    # Rich wraps long option names in the help table, so match a prefix.
    for option in ('--source', '--target', '--output', '--workers',
                   '--fallback-distance'):
        assert option in result.output


@pytest.mark.parametrize('missing', ['--source', '--target', '--output'])
def test_required_options(restart_files, tmp_path, missing):
    source, target = restart_files
    args = {'--source': str(source), '--target': str(target),
            '--output': str(tmp_path / 'out.dump')}
    del args[missing]
    argv = [item for pair in args.items() for item in pair]
    result = runner.invoke(cli.app, argv)
    assert result.exit_code != 0


def test_missing_source_file_is_rejected(restart_files, tmp_path):
    _, target = restart_files
    result = runner.invoke(cli.app, [
        '--source', str(tmp_path / 'nonexistent.dump'),
        '--target', str(target),
        '--output', str(tmp_path / 'out.dump')])
    assert result.exit_code != 0


@pytest.mark.parametrize('bad', [['--workers', '0'],
                                 ['--fallback-distance-km', '-1']])
def test_rejects_invalid_numbers(restart_files, tmp_path, bad):
    source, target = restart_files
    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(tmp_path / 'out.dump'), *bad])
    assert result.exit_code != 0


def test_forwards_arguments_to_main(restart_files, tmp_path, monkeypatch):
    pytest.importorskip('iris')
    pytest.importorskip('mule')
    pytest.importorskip('um_masked_regrid')
    from reconfigure_cable import reconfigure_cable

    source, target = restart_files
    output = tmp_path / 'out.dump'
    calls = []
    monkeypatch.setattr(reconfigure_cable, 'main',
                        lambda *args: calls.append(args))

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(output), '--workers', '3',
        '--fallback-distance-km', '250'])

    assert result.exit_code == 0, result.output
    assert calls == [(str(source), str(target), str(output), 3, 250.0)]


def test_defaults_forwarded_to_main(restart_files, tmp_path, monkeypatch):
    pytest.importorskip('iris')
    pytest.importorskip('mule')
    pytest.importorskip('um_masked_regrid')
    from reconfigure_cable import reconfigure_cable

    source, target = restart_files
    output = tmp_path / 'out.dump'
    calls = []
    monkeypatch.setattr(reconfigure_cable, 'main',
                        lambda *args: calls.append(args))

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(output)])

    assert result.exit_code == 0, result.output
    _, _, _, workers, fallback = calls[0]
    assert workers == min(len(os.sched_getaffinity(0)),
                          reconfigure_cable.N_TILES)
    assert fallback == reconfigure_cable.DEFAULT_FALLBACK_DISTANCE_KM
