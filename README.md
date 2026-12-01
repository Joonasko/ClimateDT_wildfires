# ClimateDT_wildfires
Wildfires application based on the merge of the FWI and WISE applications

DT CLIMATE - Wildfire Use Case

Latest release: v1.0

This repository contains the scripts related to the Wildfires use case of the Climate Adaptation Digital Twin (Climate DT). All the work is being developed in the frame of the Destination Earth initiative from the European Commission, where ECMWF is one of the Entrusted Entities.

LICENSE NOTE: the European Union, represented by the European Commission is the direct and sole owner of the intellectual property rights of these Results.

## Description

The application combines daily Canadian Fire Weather Index (FWI) calculations
with fire spread simulations using the Wildfire Intelligence and Simulation
Engine ([WISE](https://github.com/WISE-Developers)). FWI describes fire
weather conditions; WISE models fire spread at nine configured scenarios in
Finland and Portugal using weather, fuel, terrain and ignition information.

FWI runs first using Climate DT weather data. The combined runner checks the
regular daily FWI at the grid cell nearest each ignition location. If FWI is
at least 21.3 at any location, it launches all nine WISE scenarios for that
date, from 08:00 to 20:00 local time. Each scenario uses the previous
calendar day's FFMC, DMC and DC as its starting codes. Because the trigger
uses the same day's local-noon FWI, this is a retrospective simulation.

The FWI equations are adapted from Van Wagner and Pickett (1985), with
adjustments for global use. WISE is based on the Canadian FWI and Fire
Behaviour Prediction systems. References:

- Van Wagner, C.E. and Pickett, T.L. (1985). *Equations and FORTRAN program
  for the Canadian Forest Fire Weather Index System*. Forestry Technical
  Report 33, Canadian Forestry Service.
- Tymstra, C., Bryce, R.W., Wotton, B.M., Taylor, S.W. and Armitage, O.B.
  (2010). *Development and structure of Prometheus: the Canadian wildland
  fire growth simulation model*. Information Report NOR-X-417, Natural
  Resources Canada.
- Hirsch, K.G. (1996). *Canadian forest fire behavior prediction (FBP)
  system: user's guide*. Special Report 7.

## Application structure

- `src/fwi/functions_cal_fwi.py`: FWI scientific equations.
- `src/fwi/run_fwi.py`: weather preparation, daily FWI calculations, state,
  restart and historical/projection handover, and annual statistics.
- `src/fwi/run_wildfires_fwi.py`: standalone FWI command-line interface.
- `src/wildfires/__init__.py`: public entry point used by the workflow.
- `src/wise/run_wildfires.py`: combined daily runner and threshold check.
- `src/wise/run_wise.py`: WISE weather and job preparation, model execution
  and output conversion.

## Inputs and outputs

The applications use hourly temperature (`2t`), dew point (`2d`), wind
components (`10u`, `10v`) and precipitation rate (`avg_tprate`). FWI can use
a land-sea mask (`lsm`); without one it warns and calculates over all grid
cells. Input files must have compatible grids, units and timestamps. FWI
may require adjacent-day hours for local-noon weather and precipitation.
WISE currently expects the daily OPA filenames for the five weather
variables.

FWI writes prepared `YYYY_MM_DD_LNOON_inputs.nc` weather files in the input
directory, and daily `YYYY_MM_DD_fwi.nc` and `YYYY_MM_DD_fwi_comp.nc` files
in its output directory. `FWI_Const1.nc` holds state needed for subsequent
days. Depending on settings and date, additional restart, overwintering and
annual-statistics files are produced. Annual component statistics are
disabled by default; `--annual-components` enables them.

When triggered, WISE writes `combined_ncdf.nc` in the weather input directory,
and per-area `weather.txt` and `job.fgmj` files under `/wise_output`. Model
results include summaries, perimeter vectors and raster outputs; raster
results are also converted to NetCDF. WISE writes a status JSON and per-area
logs for each invocation.

## FWI annual statistics

The regular FWI annual products include the mean, minimum, maximum, 50th,
95th and 99th percentiles, and the number of available days in each severity
category:

| Category | FWI |
| --- | --- |
| Very low | < 5.2 |
| Low | >= 5.2 and < 11.2 |
| Moderate | >= 11.2 and < 21.3 |
| High | >= 21.3 and < 38.0 |
| Very high | >= 38.0 and < 50.0 |
| Extreme | >= 50.0 |

These are counts of days in each range, not cumulative exceedance counts.
Annual component and overwintering statistics can be controlled separately
with the FWI command-line options.

The scientific functions can also be imported directly:

```python
from fwi.functions_cal_fwi import FFMC, DMC, DC, ISI, BUI, FWI
```

## Installation

Install the Python packages and their dependencies from the repository root:

```bash
python -m pip install .
```

Python 3.9 or newer is required. This installs the Python application; running
WISE also requires its native executable, libraries and auxiliary data.

## Running the combined application

In an environment containing the installed packages, WISE executable, its
libraries, timezone data and the WISE auxiliary inputs, an example is:

```bash
python -m wise.run_wildfires --year 2022 --month 6 --day 6 \
  --input-dir /input_data --output-dir /fwi_output
```

Use `python -m wise.run_wildfires --help` for FWI and combined-run options.
The workflow calls `wildfires.main`, which uses the same daily interface and
defaults; annual component statistics are disabled unless explicitly enabled.
The input directory must be writable and isolated from other concurrent runs
because both applications write prepared files there. Additional FWI weather
directories can be supplied with `--extra-input-dir`. Keep the FWI output
directory across days and run dates in order. WISE output must be mounted at
`/wise_output`, and its templates and area inputs must be available under
`/testjobs`.

Historical FWI output uses the output root; projection output uses
`projections/<experiment>`, with handover data in
`historical_boundary/<experiment>`. The first date of a fresh FWI integration
is normally skipped, and WISE is not launched for that date. On the next day,
FWI starts with zero moisture codes and requires spin-up. Alternatively,
initialize with sufficient preceding weather or use a compatible restart.
An unexpectedly missing daily FWI file or an invalid threshold value stops
the combined runner.

If the previous day's component file is missing, WISE warns and uses template
starting codes. Invalid component values can cause individual areas to be
skipped. A successful process exit does not guarantee nine successful WISE
outputs: inspect the status JSON, its per-area results and FWI initialization
warnings.

The combined runner accepts one day per invocation; `--monthly-chunk`,
`--prepare-only` and `--no-write-components` are not supported. The workflow
integration and container bindings must be configured separately.

