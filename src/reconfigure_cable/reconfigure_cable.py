"""
Regrid the CABLE fields (soil moisture, soil temperature, soil frozen
fraction and snow) of a UM restart dump from a source grid onto a target grid.

The command line interface is in reconfigure_cable.cli. Worker processes spawned
by main() re-import this module to find reconfigure_tile, so keep module
level code free of side effects.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import tempfile
import iris
import mule
import numpy
import um_masked_regrid
import warnings

# Iris doesn't recognise some of the grid definitions in the start dump, but
# we don't load those fields anyway- it just picks them up when trawling the
# file for the desired fields.
warnings.filterwarnings('ignore', module='iris')

# Set constants used across the program
SOIL_MOISTURE_IDS = range(807, 813)
SOIL_TEMP_IDS = range(801, 807)
SOIL_FRZ_FRAC_IDS = range(813, 819)
N_LAYERS = 6
N_TILES = 17
# The land ice tile, numbered from 1 as in CABLE. Subtract 1 to index the
# 0-based tile dimension of the arrays in this script.
ICE_TILE = 17

# Tiles that exist in the target but have no source points of the same tile
# nearby are filled from an all-land fallback rather than from the nearest
# same-tile source point, which may be very far away. The regridding library
# measures distances as angles in radians, so the Earth's radius converts the
# cut-off distance (km) to an angle.
EARTH_RADIUS_KM = 6371.0
DEFAULT_FALLBACK_DISTANCE_KM = 500.0

# CABLE snow STASH IDs. The snow pack has up to 3 layers, and each tiled field
# below is stored per tile (lbuser5 = tile number) in the dump.
SNOW_TEMP_IDS = range(819, 822)      # Snow layer temperature (K)
SNOW_DENSITY_IDS = range(822, 825)   # Snow layer density (kg m-3)
SNOW_DEPTH_IDS = range(828, 831)     # Snow layer thickness (m)
SNOW_MASS_IDS = range(831, 834)      # Snow layer mass (kg m-2)
SNOW_AMOUNT_ID = 240                 # Total snow amount on tiles (kg m-2)
SNOW_AVG_DENSITY_ID = 825            # Bulk density of the snow pack (kg m-3)
SNOW_AGE_ID = 826                    # Snow age (used by the snow albedo)
SNOW_FLAG_ID = 827                   # 1 for a 3 layer snow pack, else 0
GRIDBOX_SNOW_ID = 23                 # Grid box mean snow amount (kg m-2)
N_SNOW_LAYERS = 3

# CABLE snow scheme constants (see src/science/soilsnow/cbl_snowCheck.F90 in
# CABLE). A pack switches to 3 layers once its bulk depth (snow amount / bulk
# density) reaches SNMIN, set in cable_runtime_opts_mod (ESM1.5 value). In a 3
# layer pack the top layer has a fixed thickness TOP_SNOW_LAYER_THICKNESS
# (t_snwlr, set by the UM coupling), and the rest of the mass is split 2:3
# between layers 2 and 3, the split that snowcheck and snowl_adjust use.
SNMIN = 1.0                      # m
TOP_SNOW_LAYER_THICKNESS = 0.05  # m
SNOW_LAYER_2_MASS_FRACTION = 0.4
SNOW_LAYER_3_MASS_FRACTION = 0.6
MIN_SNOW_DENSITY = 120.0         # kg m-3, also the density of fresh snow
MAX_SNOW_DENSITY = 750.0         # kg m-3, max_ssdn in cable_common
LAPSE_RATE = 0.006               # K m-1, used to adjust temperatures for height
CABLE_FREEZING_TEMP = 273.16     # K, tfrz in CABLE, the snow free temperature

# CABLE soil layer thicknesses (m). These are the CABLE 6-layer defaults-
# confirm against the CABLE build in use. The dump stores soil moisture as
# kg m-2 per layer, so these are needed to convert to volumetric.
SOIL_LAYER_THICKNESSES = (0.022, 0.058, 0.154, 0.409, 1.085, 2.872)
WATER_DENSITY = 1000.0  # kg m-3

# Constants used in the soil frozen fraction calculation, matching the values
# used by freeze_soil in JULES (water_constants_mod and conversions_mod).
DPSIDT = 114.3  # Rate of change of ice potential with temperature (m K-1)
ZERO_DEG_C = 273.15  # K
# In freeze_soil, this is the "all water is unfrozen" maximum temperature,
# used where there is no soil moisture to freeze (degrees C).
NO_FREEZE_T_MAX = -273.15

# Fields that determine whether a reconfiguration is needed. If all of these
# match between the source and target (in value, domain and resolution), the
# regridding would reproduce the source CABLE fields, so it can be skipped.
CHANGE_CHECK_STASH = [
        'm01s00i030',  # Land-sea mask: which points carry CABLE fields
        'm01s00i033',  # Orography: drives the lapse rate temperature adjustment
        'm01s00i040',  # Volumetric wilting point (soil moisture stress)
        'm01s00i041',  # Volumetric critical point (soil moisture stress)
        'm01s00i043',  # Volumetric saturation point (clipping, frozen fraction)
        'm01s00i048',  # Saturated soil water suction (frozen fraction)
        'm01s00i207',  # Clapp-Hornberger b exponent (frozen fraction)
        'm01s00i216',  # Tile area fractions: where each vegetation tile exists
        ]
# Tolerances for comparing field values (see numpy.allclose), small enough to
# only ignore round-off differences, e.g. from repacking a dump.
CHANGE_CHECK_RTOL = 1e-6
CHANGE_CHECK_ATOL = 1e-8


def load_fields(file, stash_ids):
    """
    Load in the specified stash IDs as cubes from the specified file, returned
    as a dict keyed by STASH string (e.g. 'm01s00i030'). The data is loaded
    lazily, so nothing is read from disk until a cube's data is accessed.

    Tiled fields are returned as a single cube with a leading pseudo_level
    (tile) dimension.
    """

    cons = iris.AttributeConstraint(STASH=lambda s: s in stash_ids)

    return {str(cube.attributes['STASH']): cube
            for cube in iris.load(file, cons)}


def fields_differ(source_cube, target_cube, rtol, atol):
    """
    Return True if the two cubes differ in resolution, domain or value.

    - Resolution: the array shapes differ.
    - Domain: the horizontal coordinate points differ (within the
      tolerances), or the coordinate systems differ (e.g. a different rotated
      pole).
    - Value: the masks differ (e.g. a different land-sea mask in land-packed
      fields), or any unmasked value differs by more than the tolerances
      (see numpy.allclose).
    """
    if source_cube.shape != target_cube.shape:
        return True

    # axis='X'/'Y' finds the horizontal coordinates whether the grid is
    # regular (longitude/latitude) or rotated (grid_longitude/grid_latitude).
    for axis in ('X', 'Y'):
        source_coord = source_cube.coord(axis=axis)
        target_coord = target_cube.coord(axis=axis)
        if source_coord.coord_system != target_coord.coord_system:
            return True
        if not numpy.allclose(source_coord.points, target_coord.points,
                              rtol=rtol, atol=atol):
            return True

    source_data = source_cube.data
    target_data = target_cube.data
    source_mask = numpy.ma.getmaskarray(source_data)
    if not numpy.array_equal(source_mask, numpy.ma.getmaskarray(target_data)):
        return True

    # Masks match, so compare only the unmasked values.
    unmasked = ~source_mask
    source_values = numpy.ma.getdata(source_data)[unmasked]
    target_values = numpy.ma.getdata(target_data)[unmasked]

    # Floating point fields can carry round-off differences, so compare them
    # within the tolerances. Boolean and integer fields (e.g. a logical land
    # mask) have no round-off, and numpy.allclose can't subtract booleans,
    # so compare them exactly.
    both_floating = (numpy.issubdtype(source_values.dtype, numpy.floating)
                     and numpy.issubdtype(target_values.dtype, numpy.floating))
    if both_floating:
        return not numpy.allclose(source_values, target_values,
                                  rtol=rtol, atol=atol)
    return not numpy.array_equal(source_values, target_values)


def find_changed_fields(source, target, stash_ids, rtol, atol):
    """
    Return the sorted list of STASH codes (e.g. 'm01s00i033') in stash_ids
    whose fields differ between the source and target files (see
    fields_differ). A field missing from either file counts as changed. An
    empty list means no reconfiguration is needed.
    """
    source_fields = load_fields(source, stash_ids)
    target_fields = load_fields(target, stash_ids)

    return sorted(
            stash for stash in stash_ids
            if stash not in source_fields or stash not in target_fields
            or fields_differ(source_fields[stash], target_fields[stash],
                             rtol, atol))


def write_dump_safely(dump, output):
    """
    Write the mule dump to output via a temporary file in the same directory,
    which is then renamed onto output.

    Mule reads field data lazily from the file the dump was loaded from, so
    writing straight over that file (as with --overwrite) would overwrite
    data before it is read. Renaming also means output is never left half
    written if something fails.
    """
    output_dir = os.path.dirname(os.path.abspath(output))
    with tempfile.NamedTemporaryFile(dir=output_dir, suffix='.tmp',
                                     delete=False) as temp_file:
        temp_path = temp_file.name
    def to_file_unvalidated(output_path):
        # Same as mule's UMFile.to_file, but without its validate() call. Mule's
        # validation checks every field's grid against the file's header, and
        # river fields are on a different grid by design, so validation always
        # fails for most restarts. Validation is skipped altogether.
        with open(output_path, 'wb') as output_file:
            # _write_to_file is mule's internal routine that writes the dump's
            # contents to an open file. It is private to mule, so re-check this
            # if mule is upgraded.
            dump._write_to_file(output_file)

    # Replace to_file on this dump object only, so mule itself is unchanged
    dump.to_file = to_file_unvalidated

    try:
        dump.to_file(temp_path)
        # The temporary file is created readable by its owner only. Give it
        # the permissions of the file it replaces, or the usual permissions
        # for a new file (rw-rw-rw- minus the user's umask).
        if os.path.exists(output):
            permissions = os.stat(output).st_mode & 0o777
        else:
            umask = os.umask(0)
            os.umask(umask)
            permissions = 0o666 & ~umask
        os.chmod(temp_path, permissions)
        os.replace(temp_path, output)
    except BaseException:
        # Don't leave the partial temporary file behind on failure
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def insert_into_dump(field_data, dump, stash_id, level):
    """
    Insert the specified field data into the given dump file at the specified
    stash_id and level. Any masked points are written as 0.0.
    """

    # Locate the desired field
    target_field = None
    for dump_field in dump.fields:
        if dump_field.lbuser4 == stash_id and dump_field.lbuser5 == level:
            target_field = dump_field
            break

    if target_field is None:
        raise IndexError(f"""Field with id: {stash_id} and level: {level} does
                not exist in the dump file.""")

    # Check that nothing has gone wrong with the field size
    assert field_data.shape == \
            (dump.integer_constants.num_rows, dump.integer_constants.num_cols),\
            'Field is wrong size for the dump.'

    provider = mule.ArrayDataProvider(numpy.ma.filled(field_data, 0.0))
    target_field.set_data_provider(provider)


def mask_to_tile(values, land_mask, tile_mask):
    """
    Set values to 0.0 everywhere outside the given tile on land, matching the
    convention in the dump for points where a tile does not exist.
    """
    return numpy.where(land_mask & tile_mask, values, 0.0)


def reconfigure_tile(source, target, tile, fallback_fields,
                     fallback_distance_radians):
    """
    Do all the regridding work for a single tile (0-based index), reading
    from the source and target UM restart files: build the tile's regridder,
    then regrid the soil moisture and soil temperature on every layer, and
    recompute the soil frozen fraction from the regridded fields. The snow
    amount, layer densities, layer temperatures and snow age are regridded,
    and the rest of the snow pack is rebuilt from them.

    Target points of the tile that are further than fallback_distance_radians
    (an angle, as returned by um_masked_regrid.nearest_source_distances) from
    any source point of the same tile take the values in fallback_fields (see
    build_fallback_fields) instead, before the soil moisture is clipped and
    the frozen fraction and snow pack are rebuilt.

    Returns a tuple (tile_fields, n_fallback_points): tile_fields is a dict
    mapping each STASH ID to write to a (lat, lon) array on the target grid,
    already set to 0.0 outside the tile, ready to be written into the dump,
    and n_fallback_points counts the tile's points that used the fallback.

    This runs in a worker process, so it loads its own data rather than being
    handed cubes: most of these fields are land-packed in the dump, and iris
    loads land-packed fields as lazy arrays that cannot be pickled to send to
    another process. Loading here also means only this tile's data is read,
    since each tile and layer is stored as a separate field in the dump.
    """

    # Load lazily, then slice out this tile before touching any data, so only
    # this tile's fields are read from disk.
    source_fields = load_fields(
            source,
            ['m01s00i030', 'm01s00i033', 'm01s00i040', 'm01s00i041',
             'm01s00i216']
            + [f'm01s00i{stash}' for stash in SOIL_TEMP_IDS]
            + [f'm01s00i{stash}' for stash in SOIL_MOISTURE_IDS]
            + [f'm01s00i{stash:03d}' for stash in
               [SNOW_AMOUNT_ID, SNOW_AGE_ID, SNOW_FLAG_ID,
                *SNOW_TEMP_IDS, *SNOW_DENSITY_IDS]]
            )
    target_fields = load_fields(
            target,
            ['m01s00i030', 'm01s00i033', 'm01s00i040', 'm01s00i041',
             'm01s00i043', 'm01s00i048', 'm01s00i207', 'm01s00i216']
            )

    source_land_mask = numpy.ma.filled(
            source_fields['m01s00i030'].data > 0.5, False)
    target_land_mask = numpy.ma.filled(
            target_fields['m01s00i030'].data > 0.5, False)

    # A tile exists at a point wherever its surface area fraction is
    # positive. These masks define which points the regridder maps between.
    source_fractions = source_fields['m01s00i216'][tile]
    target_fractions = target_fields['m01s00i216'][tile]
    source_tile_mask_cube = source_fractions.copy(
            data=source_fractions.data > 0.0)
    target_tile_mask_cube = target_fractions.copy(
            data=target_fractions.data > 0.0)

    soil_moist_layers_src = [source_fields[f'm01s00i{stash}'][tile]
                             for stash in SOIL_MOISTURE_IDS]
    soil_temp_layers_src = [source_fields[f'm01s00i{stash}'][tile]
                            for stash in SOIL_TEMP_IDS]

    orog_src = source_fields['m01s00i033']
    sm_wilt_src = source_fields['m01s00i040']
    sm_crit_src = source_fields['m01s00i041']
    orog_targ = target_fields['m01s00i033']
    sm_wilt_targ = target_fields['m01s00i040']
    sm_crit_targ = target_fields['m01s00i041']
    sm_sat_targ = target_fields['m01s00i043']
    soil_suct_targ = target_fields['m01s00i048']
    bch_targ = target_fields['m01s00i207']

    regridder = um_masked_regrid.regridder.build_regridder(
            source_tile_mask_cube,
            target_tile_mask_cube
            )

    # Target points of this tile with no source points of the same tile
    # nearby take the all-land fallback values instead (see
    # build_fallback_fields). The ice tile is never filled from the fallback,
    # since ice next to ice is always the right source.
    if tile == ICE_TILE - 1:
        is_far = numpy.zeros(target_land_mask.shape, dtype=bool)
    else:
        distances = um_masked_regrid.nearest_source_distances(regridder).data
        is_far = numpy.ma.filled(distances, 0.0) > fallback_distance_radians

    soil_moisture = stress_to_soil_moisture(
            use_fallback_where_far(
                regrid_soil_moisture_stress(
                    soil_moist_layers_src,
                    sm_wilt_src,
                    sm_crit_src,
                    source_land_mask,
                    SOIL_LAYER_THICKNESSES,
                    regridder,
                    ),
                fallback_fields['soil_moisture_stress'],
                is_far,
                ),
            sm_wilt_targ,
            sm_crit_targ,
            SOIL_LAYER_THICKNESSES,
            )

    soil_temperature = use_fallback_where_far(
            reconfigure_soil_temperature(
                soil_temp_layers_src,
                orog_src,
                orog_targ,
                regridder,
                ),
            fallback_fields['soil_temperature'],
            is_far,
            )

    target_tile_mask = target_tile_mask_cube.data
    soil_moisture_masked = clip_soil_moisture(
            numpy.stack([
                mask_to_tile(layer, target_land_mask, target_tile_mask)
                for layer in soil_moisture
                ]),
            sm_wilt_targ,
            sm_sat_targ,
            SOIL_LAYER_THICKNESSES,
            target_land_mask & numpy.ma.filled(target_tile_mask, False),
            )
    soil_temperature_masked = numpy.stack([
        mask_to_tile(layer, target_land_mask, target_tile_mask)
        for layer in soil_temperature
        ])

    # The frozen fraction is diagnosed from the final (clipped) moisture and
    # temperature on the target grid, so it is consistent with them. As in
    # the UM reconfiguration, the clipping must come first so that the
    # moisture never exceeds saturation, which would give a frozen fraction
    # above 1.
    soil_frozen_frac = reconfigure_soil_frozen_frac(
            soil_moisture_masked,
            soil_temperature_masked,
            sm_sat_targ,
            soil_suct_targ,
            bch_targ,
            SOIL_LAYER_THICKNESSES,
            )
    soil_frozen_frac_masked = numpy.stack([
        mask_to_tile(layer, target_land_mask, target_tile_mask)
        for layer in soil_frozen_frac
        ])

    # Regrid the snow amount, layer densities, layer temperatures and snow
    # age, then rebuild the rest of the snow pack consistently from them.
    source_snow_flag = numpy.ma.filled(
            source_fields[f'm01s00i{SNOW_FLAG_ID}'][tile].data, 0.0)
    source_snow_density, source_snow_temp = prepare_source_snow(
            numpy.ma.stack([source_fields[f'm01s00i{stash}'][tile].data
                            for stash in SNOW_DENSITY_IDS]),
            numpy.ma.stack([source_fields[f'm01s00i{stash}'][tile].data
                            for stash in SNOW_TEMP_IDS]),
            source_snow_flag,
            )
    snow_amount, snow_density, snow_temp, snow_age = reconfigure_snow(
            source_fields[f'm01s00i{SNOW_AMOUNT_ID}'][tile].data,
            source_snow_density,
            source_snow_temp,
            source_fields[f'm01s00i{SNOW_AGE_ID}'][tile].data,
            orog_src,
            orog_targ,
            regridder,
            )
    snow_amount = use_fallback_where_far(
            snow_amount, fallback_fields['snow_amount'], is_far)
    snow_density = use_fallback_where_far(
            snow_density, fallback_fields['snow_density'], is_far)
    snow_temp = use_fallback_where_far(
            snow_temp, fallback_fields['snow_temperature'], is_far)
    snow_age = use_fallback_where_far(
            snow_age, fallback_fields['snow_age'], is_far)
    snow_pack = rebuild_snow_layers(snow_amount, snow_density, snow_temp)

    # Gather every field to write, keyed by STASH ID, with each entry holding
    # a single (lat, lon) array set to 0.0 outside the tile.
    def masked(values):
        return mask_to_tile(values, target_land_mask, target_tile_mask)

    tile_fields = {}
    for layer in range(N_LAYERS):
        tile_fields[SOIL_MOISTURE_IDS[layer]] = soil_moisture_masked[layer]
        tile_fields[SOIL_TEMP_IDS[layer]] = soil_temperature_masked[layer]
        tile_fields[SOIL_FRZ_FRAC_IDS[layer]] = soil_frozen_frac_masked[layer]
    for layer in range(N_SNOW_LAYERS):
        tile_fields[SNOW_TEMP_IDS[layer]] = masked(snow_pack['temperature'][layer])
        tile_fields[SNOW_DENSITY_IDS[layer]] = masked(snow_pack['density'][layer])
        tile_fields[SNOW_DEPTH_IDS[layer]] = masked(snow_pack['depth'][layer])
        tile_fields[SNOW_MASS_IDS[layer]] = masked(snow_pack['mass'][layer])
    tile_fields[SNOW_AMOUNT_ID] = masked(snow_amount)
    tile_fields[SNOW_AVG_DENSITY_ID] = masked(snow_pack['bulk_density'])
    tile_fields[SNOW_AGE_ID] = masked(snow_age)
    tile_fields[SNOW_FLAG_ID] = masked(snow_pack['flag'])

    # Number of this tile's points that took the fallback values, to report
    n_fallback_points = int(numpy.count_nonzero(
        is_far & target_land_mask & numpy.ma.filled(target_tile_mask, False)))

    return tile_fields, n_fallback_points


def soil_moisture_stress(volumetric_soil_moisture, sm_wilt, sm_crit):
    """
    Convert volumetric soil moisture to the soil moisture stress

    sm_stress = (smc - sm_wilting) / (sm_crit - sm_wilting)

    which is the quantity that is regridded. The wilting and critical points
    are (lat, lon) arrays that broadcast against the moisture. Where they are
    equal (sea and land ice) the stress is undefined (nan or inf).
    """
    with numpy.errstate(divide='ignore', invalid='ignore'):
        return (volumetric_soil_moisture - sm_wilt) / (sm_crit - sm_wilt)


def regrid_soil_moisture_stress(
        sm_tile_src,
        sm_wilt_src,
        sm_crit_src,
        source_land_mask,
        layer_thicknesses,
        regridder,
        ):
    """
    Use the supplied regridder to regrid the CABLE soil moisture stress for
    the given tile across all levels, returning a (layer, lat, lon) array of
    the stress on the target grid.

    The dump stores soil moisture as kg m-2 per layer, while the wilting and
    critical points are volumetric, so the soil moisture is first converted to
    volumetric using the layer thicknesses and WATER_DENSITY, then to the
    stress (see soil_moisture_stress).
    """
    # Convert to volumetric soil moisture on each level
    volumetric_sm_src = [smt.data / (WATER_DENSITY * thickness)
                         for smt, thickness in zip(sm_tile_src, layer_thicknesses)]

    # Compute the stress on each level and regrid it. Sea points, where the
    # stress is undefined, are set to 0.0; they are outside the tile anyway.
    return numpy.stack([regridder(
        numpy.where(source_land_mask,
                    soil_moisture_stress(volumetric_sm, sm_wilt_src.data,
                                         sm_crit_src.data),
                    0.0),
        fill_value=0.0
        ) for volumetric_sm in volumetric_sm_src])


def stress_to_soil_moisture(
        sm_stress,
        sm_wilt_targ,
        sm_crit_targ,
        layer_thicknesses,
        ):
    """
    Convert the (layer, lat, lon) soil moisture stress on the target grid back
    to soil moisture content (kg m-2), using the target wilting and critical
    points and the layer thicknesses.
    """
    thickness = numpy.asarray(layer_thicknesses).reshape(-1, 1, 1)
    volumetric_sm = sm_stress * (sm_crit_targ.data - sm_wilt_targ.data) \
            + sm_wilt_targ.data
    return volumetric_sm * WATER_DENSITY * thickness


def clip_soil_moisture(
        soil_moist,
        sm_wilt_targ,
        sm_sat_targ,
        layer_thicknesses,
        valid_points,
        ):
    """
    Bring the (layer, lat, lon) soil moisture (kg m-2) into physically
    sensible bounds, following Rcf_Soil_Moist_Chk in the UM reconfiguration
    (src/utility/qxreconf/rcf_soil_moist_chk_mod.F90). The regridded soil
    moisture stress is not limited to [0, 1], so without this the moisture can
    come out negative or above saturation.

    On each point in valid_points, a 2D boolean array that should be true
    only where the tile exists on land:

    - Non-ice points (wilting point > 0) are clipped on each layer to between
        0.1 * vol_wilt * thickness * WATER_DENSITY and
        vol_sat * thickness * WATER_DENSITY.
    - Land ice points (wilting point == 0) are set to 0.0.

    Points outside valid_points are returned unchanged.
    """

    # Masked ancillary points are sea, which are never in valid_points.
    vol_wilt = numpy.ma.filled(sm_wilt_targ.data, 0.0)
    vol_sat = numpy.ma.filled(sm_sat_targ.data, 0.0)

    # (layer, 1, 1) thicknesses broadcast against the (lat, lon) ancillaries
    thickness = numpy.asarray(layer_thicknesses).reshape(-1, 1, 1)
    soil_moist_min = 0.1 * vol_wilt * thickness * WATER_DENSITY
    soil_moist_max = vol_sat * thickness * WATER_DENSITY

    clipped = numpy.where(
            vol_wilt > 0.0,
            numpy.clip(soil_moist, soil_moist_min, soil_moist_max),
            numpy.where(vol_wilt == 0.0, 0.0, soil_moist)
            )

    return numpy.where(valid_points, clipped, soil_moist)


def reconfigure_soil_temperature(
        st_tile_src,
        orog_src,
        orog_targ,
        regridder,
        ):
    """
    Use the supplied regridder to regrid the CABLE soil temperature for the 
    given tile across all levels, then write the field back into the dump file.

    The soil temperature is interpolated and then adjusted by a lapse rate to
    account for differences in source and target orography. The stages are:

    1. Regrid the soil temperature (bilinear interpolation, coastal and
        unresolved point fill).
    2. Regrid the orography and compute the height difference between the
        interpolated and supplied target orography.
    3. Use that height difference and a lapse rate to adjust the soil
        temperature.

    The lapse rate is a constant 6K/km, based on work done in the COPLEX
    project, and is a typical value for the moist air adiabatic lapse rate.
    """

    # Regrid the soil temperature on all soil levels
    regridded_temp = [regridder(st.data, fill_value=0.0) for st in st_tile_src]

    # Regrid the orography so we can compare to the supplied source orography
    regridded_orog = regridder(orog_src.data, fill_value=0.0)

    # Compute the height difference and use to increment the temperature
    orog_difference = orog_targ.data - regridded_orog
    regridded_temp = [numpy.where(
        temp > 0.0,
        temp - LAPSE_RATE * orog_difference,
        0.0
        ) for temp in regridded_temp]

    return numpy.stack(regridded_temp)


def reconfigure_soil_frozen_frac(
        soil_moist,
        soil_temp,
        sm_sat_targ,
        soil_suct_targ,
        bch_targ,
        layer_thicknesses,
        ):
    """
    Compute the soil frozen fraction for one tile from the regridded soil
    moisture (kg m-2) and soil temperature (K), both (layer, lat, lon) arrays
    on the target grid. Returns a (layer, lat, lon) array of the frozen soil
    moisture as a fraction of saturation.

    This reproduces freeze_soil from JULES
    (src/initialisation/shared/freeze_soil.F90), which the UM reconfiguration
    uses. On each layer:

    1. Compute the saturated soil moisture (kg m-2)
        soil_moisture_at_saturation = WATER_DENSITY * thickness * vol_sat
        and the soil moisture stress
        (soil_moisture / soil_moisture_at_saturation)^(b_ch).
    2. If there is soil moisture and the stress is greater than 0.0, set the
        max temperature (degC) to
        -soil_suction / (dpsidT * smc_stress)
        where dpsidT is the rate of change of ice potential with temperature.
        Otherwise, set the max temperature to -273.15degC, so that all of the
        (zero) soil moisture counts as unfrozen.
    3. If soil temperature (degC) >= max temperature, the frozen amount is
        0.0. Otherwise, the unfrozen amount is
        soil_moisture_at_saturation *
        (-dpsidT * soil_temperature / soil_suction)^(-1 / b_ch)
        and the frozen amount is
        soil_moisture - unfrozen_amount.
        At ice points (vol_sat == 0.0) the frozen amount is 0.0.
    4. Convert to a fraction of saturation:
        soil_frozen_frac = frozen_amount / soil_moisture_at_saturation
        or 0.0 where the saturated soil moisture is 0.0.

    In CABLE, we only use the frozen fraction, so the unfrozen fraction is not
    returned. The frozen fractions in the source dump are not needed, because
    the frozen fraction is diagnosed from the regridded moisture and
    temperature together with the target soil ancillary fields.
    """

    # Masked points in the ancillaries (e.g. sea) are treated as having no
    # soil, which freeze_soil then gives a frozen fraction of 0.0.
    vol_sat = numpy.ma.filled(sm_sat_targ.data, 0.0)
    soil_suction = numpy.ma.filled(soil_suct_targ.data, 0.0)
    b_ch = numpy.ma.filled(bch_targ.data, 0.0)

    # Reshape the thicknesses to (layer, 1, 1) so they broadcast against the
    # (layer, lat, lon) moisture and temperature arrays, and the (lat, lon)
    # ancillaries broadcast across the layers.
    thickness = numpy.asarray(layer_thicknesses).reshape(-1, 1, 1)
    sm_at_saturation = WATER_DENSITY * thickness * vol_sat
    soil_temp_celsius = soil_temp - ZERO_DEG_C

    # numpy.where evaluates both branches everywhere before choosing between
    # them, so the unused branch can divide by zero or raise a negative number
    # to a fractional power (giving nan). Those values are never selected, so
    # suppress the warnings.
    with numpy.errstate(divide='ignore', invalid='ignore', over='ignore'):
        has_moisture = (vol_sat > 0.0) & (soil_moist > 0.0)

        soil_moist_stress = numpy.where(
                has_moisture,
                (soil_moist / sm_at_saturation) ** b_ch,
                0.0
                )

        # Temperature (degC) above which all the soil water is unfrozen
        t_max = numpy.where(
                has_moisture & (soil_moist_stress > 0.0),
                -soil_suction / (DPSIDT * soil_moist_stress),
                NO_FREEZE_T_MAX
                )

        unfrozen_soil_moist = sm_at_saturation * \
                (-DPSIDT * soil_temp_celsius / soil_suction) ** (-1.0 / b_ch)

        is_partly_frozen = (soil_temp_celsius < t_max) & (vol_sat != 0.0)
        frozen_soil_moist = numpy.where(
                is_partly_frozen,
                soil_moist - unfrozen_soil_moist,
                0.0
                )

        frozen_fraction = numpy.where(
                sm_at_saturation > 0.0,
                frozen_soil_moist / sm_at_saturation,
                0.0
                )

    return frozen_fraction


def prepare_source_snow(snow_density, snow_temp, snow_flag):
    """
    Tidy the source snow layer density and temperature before they are
    regridded, returning the (density, temperature) pair. They are
    (layer, lat, lon) arrays for one tile with a (lat, lon) snow_flag, or
    (tile, layer, lat, lon) arrays for all tiles with a (tile, lat, lon)
    snow_flag.

    Where the source snow pack has a single layer (snow_flag == 0), CABLE only
    uses layer 1: snowcheck resets layers 2 and 3 at every timestep, so the
    values left in them are meaningless and can be far from layer 1. Copy
    layer 1 into layers 2 and 3 there, so that a target point that gains a 3
    layer pack does not interpolate those leftover values.
    """
    # The layer dimension is third from last in both shapes. Give the flag a
    # layer dimension of length 1, and take layer 1 keeping its dimension, so
    # that numpy.where broadcasts them against all the layers. Layer 1 itself
    # is unchanged since it is copied onto itself.
    single_layer = numpy.expand_dims(snow_flag < 0.5, axis=-3)
    density = numpy.where(single_layer, snow_density[..., :1, :, :],
                          snow_density)
    temperature = numpy.where(single_layer, snow_temp[..., :1, :, :],
                              snow_temp)

    return density, temperature


def reconfigure_snow(
        snow_amount_src,
        snow_density_src,
        snow_temp_src,
        snow_age_src,
        orog_src,
        orog_targ,
        regridder,
        ):
    """
    Use the supplied regridder to regrid the independent CABLE snow fields for
    one tile, returning the tuple (snow_amount, snow_density, snow_temp,
    snow_age) on the target grid: snow_amount (kg m-2) and snow_age are
    (lat, lon), snow_density (kg m-3) and snow_temp (K) are (layer, lat, lon).

    - The snow amount is not limited apart from being kept non-negative. Ice
      sheet tiles hold very large amounts (over 20000 kg m-2), which CABLE
      only drains slowly, so there is no meaningful upper limit.
    - Layer densities are kept within CABLE's limits
      [MIN_SNOW_DENSITY, MAX_SNOW_DENSITY].
    - Layer temperatures are adjusted for the difference between the
      interpolated source orography and the target orography, with the same
      lapse rate as the soil temperature, then capped at freezing, since CABLE
      melts any snow above freezing.
    - The snow age is kept non-negative.

    The layer masses, thicknesses, bulk density and 3 layer flag depend on
    these fields, so they are rebuilt afterwards by rebuild_snow_layers rather
    than regridded.
    """

    snow_amount = numpy.maximum(regridder(snow_amount_src, fill_value=0.0), 0.0)
    snow_age = numpy.maximum(regridder(snow_age_src, fill_value=0.0), 0.0)

    snow_density = numpy.clip(
            numpy.stack([regridder(layer, fill_value=MIN_SNOW_DENSITY)
                         for layer in snow_density_src]),
            MIN_SNOW_DENSITY,
            MAX_SNOW_DENSITY,
            )

    # Height difference between the target and interpolated source orography,
    # used to adjust the temperatures as in reconfigure_soil_temperature
    orog_difference = orog_targ.data - regridder(orog_src.data, fill_value=0.0)
    snow_temp = numpy.minimum(
            numpy.stack([regridder(layer, fill_value=CABLE_FREEZING_TEMP)
                         - LAPSE_RATE * orog_difference
                         for layer in snow_temp_src]),
            CABLE_FREEZING_TEMP,
            )

    return snow_amount, snow_density, snow_temp, snow_age


def rebuild_snow_layers(snow_amount, snow_density, snow_temp):
    """
    Build a consistent CABLE snow pack from the (lat, lon) snow amount
    (kg m-2) and (layer, lat, lon) layer densities (kg m-3) and temperatures
    (K), following snowcheck in CABLE (src/science/soilsnow/cbl_snowCheck.F90).

    Returns a dict of the snow pack fields:
        'flag'         (lat, lon)        1.0 for a 3 layer pack, else 0.0
        'mass'         (layer, lat, lon) layer snow mass (kg m-2)
        'depth'        (layer, lat, lon) layer thickness (m)
        'density'      (layer, lat, lon) layer density (kg m-3)
        'temperature'  (layer, lat, lon) layer temperature (K)
        'bulk_density' (lat, lon)        mass weighted mean density (kg m-3)

    Each point is one of three kinds:

    1. No snow: CABLE's snow free values, i.e. zero mass and thickness, fresh
        snow density MIN_SNOW_DENSITY and a temperature at freezing.
    2. 3 layers, where the bulk depth (snow amount / bulk density) of a 1
        layer pack would be at least SNMIN: the top layer has a thickness of
        TOP_SNOW_LAYER_THICKNESS, and the rest of the mass is split between
        layers 2 and 3 in the ratio 0.4:0.6. If the regridded layer densities
        would give the pack a mass weighted bulk depth below SNMIN, every
        layer takes the layer 1 density instead.
    3. 1 layer otherwise: all the mass is in layer 1, and layers 2 and 3 take
        layer 1's density and temperature, as snowcheck sets them.

    CABLE's snowcheck repeats this test at the start of every timestep, using
    the bulk density. These choices make sure it keeps every point as it is
    here, so that no pack is rebuilt from the soil temperature on the first
    timestep.

    The 3 layer flag must never be interpolated: if a point is flagged as 3
    layers without enough snow, snowcheck copies the snow temperature into
    the top soil layer.
    """

    has_snow = snow_amount > 0.0

    # A 1 layer pack has a bulk density equal to its layer 1 density, so as
    # in snowcheck, a pack gets 3 layers when it would be at least SNMIN deep
    # as a single layer. Since the density is at least MIN_SNOW_DENSITY, this
    # also guarantees that there is more snow than fits in the top layer.
    is_3_layer = has_snow & (snow_amount >= SNMIN * snow_density[0])

    # Layer masses of a 3 layer pack. They are evaluated everywhere,
    # including where the remaining mass is negative, but those points are
    # never 3 layer points.
    top_mass = TOP_SNOW_LAYER_THICKNESS * snow_density[0]
    remaining_mass = snow_amount - top_mass
    mass_3_layer = numpy.stack([
        top_mass,
        SNOW_LAYER_2_MASS_FRACTION * remaining_mass,
        SNOW_LAYER_3_MASS_FRACTION * remaining_mass,
        ])

    # The 3 layer pack must still be at least SNMIN deep with its mass
    # weighted bulk density, or snowcheck would turn it back into 1 layer at
    # the first timestep. Where the regridded layer densities would break
    # that, use the layer 1 density for every layer instead, which keeps the
    # bulk density equal to layer 1's and so satisfies the check above.
    with numpy.errstate(divide='ignore', invalid='ignore'):
        bulk_density_regridded = \
                (snow_density * mass_3_layer).sum(axis=0) / snow_amount
    keeps_layer_densities = snow_amount >= SNMIN * bulk_density_regridded
    density_1_layer = numpy.broadcast_to(snow_density[0], snow_density.shape)
    density_3_layer = numpy.where(keeps_layer_densities, snow_density,
                                  density_1_layer)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        bulk_density_3_layer = \
                (density_3_layer * mass_3_layer).sum(axis=0) / snow_amount

    # Snow pack if every point had 1 layer
    mass_1_layer = numpy.stack([snow_amount,
                                numpy.zeros_like(snow_amount),
                                numpy.zeros_like(snow_amount)])
    temp_1_layer = numpy.broadcast_to(snow_temp[0], snow_temp.shape)

    # Choose between the 3 layer, 1 layer and snow free values at each point
    mass = numpy.where(is_3_layer, mass_3_layer,
                       numpy.where(has_snow, mass_1_layer, 0.0))
    density = numpy.where(is_3_layer, density_3_layer,
                          numpy.where(has_snow, density_1_layer,
                                      MIN_SNOW_DENSITY))
    temperature = numpy.where(is_3_layer, snow_temp,
                              numpy.where(has_snow, temp_1_layer, CABLE_FREEZING_TEMP))
    bulk_density = numpy.where(is_3_layer, bulk_density_3_layer,
                               numpy.where(has_snow, snow_density[0],
                                           MIN_SNOW_DENSITY))

    return {
            'flag': numpy.where(is_3_layer, 1.0, 0.0),
            'mass': mass,
            'depth': mass / density,
            'density': density,
            'temperature': temperature,
            'bulk_density': bulk_density,
            }


def gridbox_snow_amount(snow_amount_tiles, tile_fractions):
    """
    Compute the grid box mean snow amount (kg m-2) from the (tile, lat, lon)
    snow amounts on tiles and tile area fractions, both on the target grid.
    Masked (sea) fractions count as zero.
    """
    return (numpy.ma.filled(tile_fractions, 0.0) * snow_amount_tiles).sum(axis=0)


def use_fallback_where_far(tile_values, fallback_values, is_far):
    """
    Return the tile's regridded values, replaced by the fallback values where
    is_far is true. is_far is (lat, lon); the values are (lat, lon) or
    (layer, lat, lon), and is_far is broadcast across the layers.
    """
    return numpy.where(is_far, fallback_values, tile_values)


def tile_weighted_mean(values, weights, default):
    """
    Weighted mean over tiles of values, a (tile, lat, lon) or
    (tile, layer, lat, lon) array, using (tile, lat, lon) weights. Returns a
    (lat, lon) or (layer, lat, lon) array, holding default where the weights
    add up to 0.
    """
    # Give the weights a layer dimension when the values have one, so that
    # they broadcast against each layer.
    weights = weights.reshape(weights.shape[:1]
                              + (1,) * (values.ndim - weights.ndim)
                              + weights.shape[1:])
    weight_sum = weights.sum(axis=0)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        return numpy.where(weight_sum > 0.0,
                           (weights * values).sum(axis=0) / weight_sum,
                           default)


def build_fallback_fields(source, target):
    """
    Build the all-land fallback for every regridded tile quantity: the
    average over the non-ice tiles at each source land point, regridded onto
    the target land points. Tile points that are far from any source point of
    the same tile use these values (see reconfigure_tile).

    Returns a dict of plain arrays on the target grid:
        'soil_moisture_stress' (layer, lat, lon) soil moisture stress
        'soil_temperature'     (layer, lat, lon) soil temperature (K)
        'snow_amount'          (lat, lon)        snow amount (kg m-2)
        'snow_density'         (layer, lat, lon) snow layer density (kg m-3)
        'snow_temperature'     (layer, lat, lon) snow layer temperature (K)
        'snow_age'             (lat, lon)        snow age

    The average is over the non-ice tiles only, and the fallback is only
    defined on (and regridded between) land points without land ice. Land
    points are either fully ice or ice free, so no single average mixes the
    two, but including ice points would let the interpolation blend ice sheet
    values (snow of over 10000 kg m-2, and a soil moisture stress that is
    undefined because the wilting and critical points are equal) into the
    vegetated points next to them.

    The weights are:
    - tile area fraction, for the soil moisture stress, soil temperature and
      snow amount;
    - tile area fraction x snow amount, for the snow layer density,
      temperature and age, so that snow free tiles (which hold placeholder
      values) do not count. Where no non-ice tile has snow, the snow free
      values are used; the fallback snow amount is 0 there.

    The fallback temperatures are adjusted for height and the snow fields
    limited exactly as in reconfigure_soil_temperature and reconfigure_snow,
    but using the orography regridded through the fallback regridder.
    """

    source_fields = load_fields(
            source,
            ['m01s00i030', 'm01s00i033', 'm01s00i040', 'm01s00i041',
             'm01s00i216']
            + [f'm01s00i{stash}' for stash in SOIL_TEMP_IDS]
            + [f'm01s00i{stash}' for stash in SOIL_MOISTURE_IDS]
            + [f'm01s00i{stash:03d}' for stash in
               [SNOW_AMOUNT_ID, SNOW_AGE_ID, SNOW_FLAG_ID,
                *SNOW_TEMP_IDS, *SNOW_DENSITY_IDS]]
            )
    target_fields = load_fields(
            target, ['m01s00i030', 'm01s00i033', 'm01s00i216'])

    def source_array(stash):
        # Sea points are masked in the land-packed fields; fill them with 0.0
        # so the arithmetic below works on plain arrays. They are never used.
        return numpy.ma.filled(source_fields[f'm01s00i{stash:03d}'].data, 0.0)

    # Tile index of every non-ice tile (ICE_TILE is numbered from 1)
    non_ice_tiles = [tile for tile in range(N_TILES) if tile != ICE_TILE - 1]

    # Fallback masks: land points without land ice, on both grids
    source_fractions = source_array(216)
    target_fractions = numpy.ma.filled(target_fields['m01s00i216'].data, 0.0)
    source_land = numpy.ma.filled(source_fields['m01s00i030'].data > 0.5, False)
    target_land = numpy.ma.filled(target_fields['m01s00i030'].data > 0.5, False)
    source_mask = source_land & (source_fractions[ICE_TILE - 1] == 0.0)
    target_mask = target_land & \
            (target_fractions[non_ice_tiles].sum(axis=0) > 0.0)

    regridder = um_masked_regrid.regridder.build_regridder(
            source_fields['m01s00i030'].copy(data=source_mask),
            target_fields['m01s00i030'].copy(data=target_mask),
            )

    def regrid(values, fill_value):
        # Regrid a (lat, lon) or (layer, lat, lon) array, setting points with
        # no fallback (sea and land ice) to fill_value.
        return regridder(numpy.where(source_mask, values, fill_value),
                         fill_value=fill_value)

    area_weights = source_fractions[non_ice_tiles]

    # Soil moisture stress, from the area weighted mean volumetric moisture.
    # The stress is linear in the moisture, so this is the same as averaging
    # the stress of each tile.
    thickness = numpy.asarray(SOIL_LAYER_THICKNESSES).reshape(1, -1, 1, 1)
    volumetric_sm = numpy.stack([source_array(stash)
                                 for stash in SOIL_MOISTURE_IDS],
                                axis=1) / (WATER_DENSITY * thickness)
    mean_stress = soil_moisture_stress(
            tile_weighted_mean(volumetric_sm[non_ice_tiles], area_weights, 0.0),
            source_array(40),
            source_array(41),
            )

    # Soil temperature, area weighted, then adjusted for height
    soil_temp = numpy.stack([source_array(stash) for stash in SOIL_TEMP_IDS],
                            axis=1)
    mean_soil_temp = tile_weighted_mean(soil_temp[non_ice_tiles],
                                        area_weights, 0.0)

    orog_difference = numpy.ma.filled(target_fields['m01s00i033'].data, 0.0) \
            - regrid(source_array(33), 0.0)

    # Snow fields. Tidy the leftover layer 2 and 3 values of single layer
    # packs first, as for the tile regridding.
    snow_amount = source_array(SNOW_AMOUNT_ID)
    snow_density, snow_temp = prepare_source_snow(
            numpy.stack([source_array(stash) for stash in SNOW_DENSITY_IDS],
                        axis=1),
            numpy.stack([source_array(stash) for stash in SNOW_TEMP_IDS],
                        axis=1),
            source_array(SNOW_FLAG_ID),
            )
    snow_weights = area_weights * snow_amount[non_ice_tiles]

    return {
            'soil_moisture_stress': regrid(mean_stress, 0.0),
            'soil_temperature': regrid(mean_soil_temp, 0.0)
                    - LAPSE_RATE * orog_difference,
            'snow_amount': numpy.maximum(regrid(
                tile_weighted_mean(snow_amount[non_ice_tiles], area_weights,
                                   0.0),
                0.0), 0.0),
            'snow_density': numpy.clip(regrid(
                tile_weighted_mean(snow_density[non_ice_tiles], snow_weights,
                                   MIN_SNOW_DENSITY),
                MIN_SNOW_DENSITY), MIN_SNOW_DENSITY, MAX_SNOW_DENSITY),
            'snow_temperature': numpy.minimum(regrid(
                tile_weighted_mean(snow_temp[non_ice_tiles], snow_weights,
                                   CABLE_FREEZING_TEMP),
                CABLE_FREEZING_TEMP) - LAPSE_RATE * orog_difference,
                CABLE_FREEZING_TEMP),
            'snow_age': numpy.maximum(regrid(
                tile_weighted_mean(source_array(SNOW_AGE_ID)[non_ice_tiles],
                                   snow_weights, 0.0),
                0.0), 0.0),
            }


def main(source, target, output, n_workers, fallback_distance_km):
    """
    Reconfigure the CABLE fields in the source restart into the target restart,
    and write the result to the desired output name. Up to n_workers tiles are
    regridded in parallel. Tile points further than fallback_distance_km from
    any source point of the same tile use the all-land fallback values.
    """

    # Iris can't write back to UM dump format, so we need to use mule to write
    # the dump.
    target_dump = mule.DumpFile.from_file(target)

    # Build the all-land fallback once, here in the main process. It is made
    # of plain numpy arrays, which can be sent to every worker process.
    fallback_fields = build_fallback_fields(source, target)

    # nearest_source_distances measures distances as angles on the sphere, so
    # convert the cut-off distance to an angle (radians) once.
    fallback_distance_radians = fallback_distance_km / EARTH_RADIUS_KM

    # The workflow for each tile is generally:
    # 1. Read in the source field from the dump using Iris
    # 2. Apply and necessary pre-processing e.g. convert soil moisture to
    #   moisture stress.
    # 3. Regrid it using the generated regridder for the desired tile
    # 4. Apply any post-processing
    # 5. Write over the associated mule field.
    #
    # Each tile is independent, so the tiles are regridded in parallel.
    # ProcessPoolExecutor starts a pool of up to n_workers separate Python
    # processes, which can each run on their own CPU core. Each task is only
    # given the file names and its tile number, and loads its own data, so
    # tiles cannot interfere with each other. The pool is shut down when the
    # "with" block ends.
    #
    # The workers are started with "spawn" (a fresh Python process) rather
    # than the Linux default "fork" (a copy of this process). Building the
    # fallback above runs multi-threaded code in this process, and forking a
    # process that has used threads can leave a worker stuck forever on a
    # lock that was held by a thread at the moment of the copy.
    with ProcessPoolExecutor(max_workers=n_workers,
                             mp_context=multiprocessing.get_context('spawn')
                             ) as executor:
        # executor.submit hands one tile's work to the pool and returns
        # straight away with a "future": a placeholder for that tile's result.
        # If there are more tiles than workers, the extra tiles wait in a
        # queue until a worker is free.
        tile_futures = [executor.submit(reconfigure_tile, source, target, tile,
                                        fallback_fields,
                                        fallback_distance_radians)
                        for tile in range(N_TILES)]

        # future.result() waits until that tile has finished, then returns
        # what reconfigure_tile returned. If the tile failed, the error is
        # raised here. Collecting results in the order the tiles were
        # submitted keeps them in tile order.
        tile_results, fallback_counts = zip(
                *[future.result() for future in tile_futures])

    # Report how many points of each tile used the fallback (tiles numbered
    # from 1, as in CABLE)
    print(f'Points using the all-land fallback (cut-off '
          f'{fallback_distance_km:.0f} km):')
    for tile, count in enumerate(fallback_counts):
        print(f'  tile {tile+1:2d}: {count}')

    # Writing into the dump happens back in this main process, one tile at a
    # time, because the mule dump object can't be shared between processes.
    # Each tile's result is a dict mapping STASH ID to a (lat, lon) array.
    # Tiled fields store the tile number (1-based) in lbuser5.
    for tile, tile_fields in enumerate(tile_results):
        for stash_id, field_data in tile_fields.items():
            insert_into_dump(field_data, target_dump, stash_id, tile+1)

    # The grid box snow amount is the area weighted mean of the tile snow
    # amounts, so recompute it from the new tile values. It is a single level
    # field, which the dump marks with an lbuser5 of -32768.
    target_fractions = load_fields(target, ['m01s00i216'])['m01s00i216'].data
    snow_amount_tiles = numpy.stack([tile_fields[SNOW_AMOUNT_ID]
                                     for tile_fields in tile_results])
    insert_into_dump(
            gridbox_snow_amount(snow_amount_tiles, target_fractions),
            target_dump,
            GRIDBOX_SNOW_ID,
            -32768
            )

    # output may be the target file itself (--overwrite), so write safely
    write_dump_safely(target_dump, output)
