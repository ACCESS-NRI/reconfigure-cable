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
                   '--fallback-distance', '--overwrite', '--force'):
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


def test_output_and_overwrite_are_exclusive(restart_files, tmp_path):
    source, target = restart_files
    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(tmp_path / 'out.dump'), '--overwrite'])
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


class StubbedModule:
    """
    Records the calls made to the stubbed main and find_changed_fields of
    the reconfigure_cable module. changed_fields sets what the change check
    reports.
    """

    def __init__(self, module):
        self.module = module
        self.main_calls = []
        self.check_calls = []
        self.changed_fields = ['m01s00i033']

    def main(self, *args):
        self.main_calls.append(args)

    def find_changed_fields(self, *args):
        self.check_calls.append(args)
        return self.changed_fields


@pytest.fixture
def stubbed_module(monkeypatch):
    """The reconfigure_cable module with main and the change check stubbed."""
    pytest.importorskip('iris')
    pytest.importorskip('mule')
    pytest.importorskip('um_masked_regrid')
    from reconfigure_cable import reconfigure_cable

    stub = StubbedModule(reconfigure_cable)
    monkeypatch.setattr(reconfigure_cable, 'main', stub.main)
    monkeypatch.setattr(reconfigure_cable, 'find_changed_fields',
                        stub.find_changed_fields)
    return stub


def test_forwards_arguments_to_main(restart_files, tmp_path, stubbed_module):
    source, target = restart_files
    output = tmp_path / 'out.dump'

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(output), '--workers', '3',
        '--fallback-distance-km', '250'])

    assert result.exit_code == 0, result.output
    assert stubbed_module.main_calls == [
        (str(source), str(target), str(output), 3, 250.0)]


def test_defaults_forwarded_to_main(restart_files, tmp_path, stubbed_module):
    source, target = restart_files
    output = tmp_path / 'out.dump'

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(output)])

    assert result.exit_code == 0, result.output
    _, _, _, workers, fallback = stubbed_module.main_calls[0]
    reconfigure_cable = stubbed_module.module
    assert workers == min(len(os.sched_getaffinity(0)),
                          reconfigure_cable.N_TILES)
    assert fallback == reconfigure_cable.DEFAULT_FALLBACK_DISTANCE_KM


def test_overwrite_writes_to_target(restart_files, stubbed_module):
    source, target = restart_files

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target), '--overwrite'])

    assert result.exit_code == 0, result.output
    assert stubbed_module.main_calls[0][2] == str(target)


def test_skips_when_nothing_changed(restart_files, tmp_path, stubbed_module):
    source, target = restart_files
    stubbed_module.changed_fields = []

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(tmp_path / 'out.dump')])

    assert result.exit_code == 0, result.output
    assert stubbed_module.main_calls == []
    assert 'no reconfiguration needed' in result.output


def test_checks_the_expected_fields(restart_files, tmp_path, stubbed_module):
    source, target = restart_files

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(tmp_path / 'out.dump')])

    assert result.exit_code == 0, result.output
    reconfigure_cable = stubbed_module.module
    assert stubbed_module.check_calls == [
        (str(source), str(target), reconfigure_cable.CHANGE_CHECK_STASH,
         reconfigure_cable.CHANGE_CHECK_RTOL,
         reconfigure_cable.CHANGE_CHECK_ATOL)]
    # The changed fields are reported
    assert 'm01s00i033' in result.output
    assert len(stubbed_module.main_calls) == 1


def test_force_skips_the_check(restart_files, tmp_path, stubbed_module):
    source, target = restart_files
    stubbed_module.changed_fields = []

    result = runner.invoke(cli.app, [
        '--source', str(source), '--target', str(target),
        '--output', str(tmp_path / 'out.dump'), '--force'])

    assert result.exit_code == 0, result.output
    assert stubbed_module.check_calls == []
    assert len(stubbed_module.main_calls) == 1
