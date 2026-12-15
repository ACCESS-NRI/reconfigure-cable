=====
Usage
=====

Reconfigure the CABLE fields in a target UM restart dump::

    reconfigure-cable --source SOURCE.dump --target TARGET.dump --output NEW.dump

or replace the target in place with ``--overwrite`` instead of ``--output``.

The reconfiguration is skipped (nothing is written) when the land-sea mask,
orography, tile area fractions and soil hydrology fields match between the
source and target in value, domain and resolution. Use ``--force`` to
reconfigure anyway.

Run ``reconfigure-cable --help`` for all options, including ``--workers`` and
``--fallback-distance-km``.
