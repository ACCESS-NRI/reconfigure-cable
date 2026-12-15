"""Command line interface for reconfigure_cable.

Regrids the CABLE fields in a target UM restart dump from a source restart
dump, and writes the result to a new dump (or over the target with
--overwrite). Nothing is done when the fields that drive the regridding are
unchanged, unless --force is given.
"""
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    help='Reconfigure the CABLE fields in a UM restart dump, regridding them '
         'from a source restart onto the target restart grid.',
    add_completion=False,
)


@app.command()
def main(
        source: Path = typer.Option(
            ..., '--source', exists=True, dir_okay=False, readable=True,
            help='Source UM restart to regrid CABLE fields from.'),
        target: Path = typer.Option(
            ..., '--target', exists=True, dir_okay=False, readable=True,
            help='Target UM restart to write fields into.'),
        output: Optional[Path] = typer.Option(
            None, '--output',
            help='File name to write the new restart to. Required unless '
                 '--overwrite is given.'),
        overwrite: bool = typer.Option(
            False, '--overwrite',
            help='Write the new restart over --target instead of to '
                 '--output.'),
        force: bool = typer.Option(
            False, '--force',
            help='Reconfigure even if the vegetation fractions, orography '
                 'and soil hydrology are the same in SOURCE and TARGET.'),
        workers: Optional[int] = typer.Option(
            None, '--workers', min=1,
            help='Number of tiles to regrid in parallel. Defaults to the '
                 'number of available CPU cores, up to the number of tiles '
                 '(17).'),
        fallback_distance_km: Optional[float] = typer.Option(
            None, '--fallback-distance-km', min=0.0,
            help='Tile points further than this from any source point of the '
                 'same tile take the all-land fallback values instead. '
                 'Default 500 km.'),
        ) -> None:
    """Reconfigure the CABLE fields in TARGET from SOURCE and write OUTPUT.

    The reconfiguration is skipped (nothing is written) when the land-sea
    mask, orography, tile fractions and soil hydrology fields match between
    SOURCE and TARGET, unless --force is given.
    """
    # Exactly one destination must be given: a new file, or the target itself
    if (output is None) == (not overwrite):
        raise typer.BadParameter(
            'Give exactly one of --output or --overwrite.')
    output_path = target if overwrite else output

    # Imported here rather than at module level, so that --help and argument
    # errors do not need iris, mule and um_masked_regrid to be installed.
    import os

    from reconfigure_cable import reconfigure_cable

    # Only reconfigure when a field the regridding depends on has changed
    if not force:
        changed_fields = reconfigure_cable.find_changed_fields(
            str(source), str(target), reconfigure_cable.CHANGE_CHECK_STASH,
            reconfigure_cable.CHANGE_CHECK_RTOL,
            reconfigure_cable.CHANGE_CHECK_ATOL)
        if not changed_fields:
            typer.echo('Vegetation fractions, orography and soil hydrology '
                       'match between source and target: no reconfiguration '
                       'needed, nothing written. Use --force to reconfigure '
                       'anyway.')
            return
        typer.echo('Fields that differ between source and target: '
                   + ', '.join(changed_fields))

    if fallback_distance_km is None:
        fallback_distance_km = reconfigure_cable.DEFAULT_FALLBACK_DISTANCE_KM

    if workers is None:
        # os.sched_getaffinity(0) returns the CPU cores this process may use.
        # Under PBS on Gadi this is only the cores the job requested. There is
        # no benefit to more workers than there are tiles.
        workers = min(len(os.sched_getaffinity(0)), reconfigure_cable.N_TILES)

    reconfigure_cable.main(
        str(source), str(target), str(output_path), workers,
        fallback_distance_km)


if __name__ == '__main__':
    app()
