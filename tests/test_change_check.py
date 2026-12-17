"""Tests for the check that decides whether a reconfiguration is needed, and
for writing the output safely over an existing file."""
import os

import numpy
import pytest

iris = pytest.importorskip('iris')
pytest.importorskip('mule')
pytest.importorskip('um_masked_regrid')

from reconfigure_cable import reconfigure_cable  # noqa: E402

RTOL = reconfigure_cable.CHANGE_CHECK_RTOL
ATOL = reconfigure_cable.CHANGE_CHECK_ATOL


def make_cube(data, lat_start=-10.0, lon_start=100.0, spacing=1.0,
              coord_system=None):
    """A (lat, lon) cube on a regular grid with the given origin/spacing."""
    data = numpy.ma.asarray(data)
    n_lat, n_lon = data.shape
    latitude = iris.coords.DimCoord(
        lat_start + spacing * numpy.arange(n_lat), standard_name='latitude',
        units='degrees', coord_system=coord_system)
    longitude = iris.coords.DimCoord(
        lon_start + spacing * numpy.arange(n_lon), standard_name='longitude',
        units='degrees', coord_system=coord_system)
    return iris.cube.Cube(
        data, dim_coords_and_dims=[(latitude, 0), (longitude, 1)])


@pytest.fixture
def base_data():
    return numpy.arange(12.0).reshape(3, 4) + 1.0


def test_identical_fields_do_not_differ(base_data):
    assert not reconfigure_cable.fields_differ(
        make_cube(base_data), make_cube(base_data.copy()), RTOL, ATOL)


def test_round_off_differences_are_ignored(base_data):
    assert not reconfigure_cable.fields_differ(
        make_cube(base_data), make_cube(base_data * (1 + 1e-9)), RTOL, ATOL)


def test_changed_value_differs(base_data):
    changed = base_data.copy()
    changed[1, 2] += 0.01
    assert reconfigure_cable.fields_differ(
        make_cube(base_data), make_cube(changed), RTOL, ATOL)


def test_changed_mask_differs(base_data):
    masked = numpy.ma.masked_array(base_data, mask=numpy.zeros_like(base_data))
    remasked = masked.copy()
    remasked[0, 0] = numpy.ma.masked
    assert reconfigure_cable.fields_differ(
        make_cube(masked), make_cube(remasked), RTOL, ATOL)


def test_masked_values_are_ignored(base_data):
    mask = numpy.zeros_like(base_data, dtype=bool)
    mask[0, 0] = True
    other = base_data.copy()
    other[0, 0] = -999.0  # hidden under the mask
    assert not reconfigure_cable.fields_differ(
        make_cube(numpy.ma.masked_array(base_data, mask=mask)),
        make_cube(numpy.ma.masked_array(other, mask=mask)), RTOL, ATOL)


def test_identical_boolean_fields_do_not_differ():
    land_mask = numpy.array([[True, False], [False, True]])
    assert not reconfigure_cable.fields_differ(
        make_cube(land_mask), make_cube(land_mask.copy()), RTOL, ATOL)


def test_changed_boolean_field_differs():
    land_mask = numpy.array([[True, False], [False, True]])
    changed = land_mask.copy()
    changed[0, 1] = True
    assert reconfigure_cable.fields_differ(
        make_cube(land_mask), make_cube(changed), RTOL, ATOL)


def test_changed_resolution_differs(base_data):
    finer = numpy.ones((6, 8))
    assert reconfigure_cable.fields_differ(
        make_cube(base_data), make_cube(finer, spacing=0.5), RTOL, ATOL)


def test_shifted_domain_differs(base_data):
    assert reconfigure_cable.fields_differ(
        make_cube(base_data), make_cube(base_data, lon_start=101.0),
        RTOL, ATOL)


def test_changed_coord_system_differs(base_data):
    regular = iris.coord_systems.GeogCS(6371229.0)
    rotated = iris.coord_systems.RotatedGeogCS(30.0, 120.0, ellipsoid=regular)
    assert reconfigure_cable.fields_differ(
        make_cube(base_data, coord_system=regular),
        make_cube(base_data, coord_system=rotated), RTOL, ATOL)


class FakeDump:
    """
    Stands in for a mule dump. write_dump_safely replaces to_file with a
    version that calls _write_to_file, so the fake provides that method,
    which writes the given bytes.
    """

    def __init__(self, contents, fail=False):
        self.contents = contents
        self.fail = fail

    def _write_to_file(self, output_file):
        output_file.write(self.contents)
        if self.fail:
            raise RuntimeError('write failed')


def test_write_dump_safely_replaces_existing_file(tmp_path):
    output = tmp_path / 'restart.dump'
    output.write_bytes(b'old')
    os.chmod(output, 0o644)

    reconfigure_cable.write_dump_safely(FakeDump(b'new'), str(output))

    assert output.read_bytes() == b'new'
    # Permissions of the replaced file are kept
    assert os.stat(output).st_mode & 0o777 == 0o644
    # No temporary files left behind
    assert os.listdir(tmp_path) == ['restart.dump']


def test_write_dump_safely_leaves_output_on_failure(tmp_path):
    output = tmp_path / 'restart.dump'
    output.write_bytes(b'old')

    with pytest.raises(RuntimeError):
        reconfigure_cable.write_dump_safely(
            FakeDump(b'partial', fail=True), str(output))

    assert output.read_bytes() == b'old'
    assert os.listdir(tmp_path) == ['restart.dump']
