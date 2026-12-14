=================
reconfigure-cable
=================


![PyPI version](https://img.shields.io/pypi/v/reconfigure_cable.svg)
[![Build Status](https://img.shields.io/travis/ACCESS-NRI/reconfigure_cable.svg)](https://travis-ci.com/ACCESS-NRI/reconfigure_cable)
[![Documentation Status](https://readthedocs.org/projects/reconfigure-cable/badge/?version=latest)](https://reconfigure-cable.readthedocs.io/en/latest/?version=latest)




Reconfigure CABLE fields in UM restart dumps


* Free software: Apache Software License 2.0
* Documentation: [https://reconfigure-cable.readthedocs.io](https://reconfigure-cable.readthedocs.io)


## Features

Regrids the CABLE fields (soil moisture, soil temperature, soil frozen fraction
and snow) of a target UM restart dump from a source restart dump, and writes a
new restart dump. The science code is the `reconfigure_cable` script from
`access-ram3-configs`, which depends on
[`um_masked_regrid`](https://github.com/ACCESS-NRI/um-masked-regrid).

## Installation

```bash
pip install git+https://github.com/ACCESS-NRI/reconfigure_cable
```

`iris` and `mule` are needed at run time; they are installed with the package
but on some systems (such as NCI) they are provided by the environment.

## Usage

```bash
reconfigure-cable --source SOURCE.dump --target TARGET.dump --output NEW.dump
```

Options:

* `--workers N`: number of tiles to regrid in parallel. Defaults to the number
  of CPU cores available to the process, up to 17 (the number of tiles).
* `--fallback-distance-km KM`: target points further than this from any source
  point of the same tile use the all-land fallback values. Default 500 km.

Run `reconfigure-cable --help` for the full list.

## Credits

This package was created with [Cookiecutter](https://github.com/audreyr/cookiecutter) and the [`ACCESS-NRI/cookiecutter-pypackage-access`](https://github.com/ACCESS-NRI/cookiecutter-pypackage-access) project template. 