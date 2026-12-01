# How to run the `run_corrected_yields.py` workflow

This README describes how to run the supplied workflow for **central
values** and **cut variations**, followed by the manual cross-section
and nuclear-modification-factor calculations.

## Workflow operation switches

The steering macro `run_corrected_yields.py` runs several scripts 
and the execution of those is controlled by the `operations` section of 
the YAML file. A stage runs only when its corresponding value is `True`.

The intended sequence is:

``` yaml
operations:
  preprocess: False         # Common input preparation; required inputs must be available
  do_working_point: False   # Optional: tune/optimise selections

  # Central-value or cut-variation preparation and extraction
  make_yaml: True
  proj_data: True
  proj_mc: True
  efficiencies: True
  get_raw_yields: True

  # Cut-variation-only, solves the system of equations to determine the corrected yields
  get_corrected_yields: True

  # Prompt fraction and luminosity estimations for central value
  data_driven_fraction: True
  compute_luminosity: True
```

Important points:

-   `preprocess` is common to both modes. In the supplied configuration
    it is `False`, so preprocessing is **not** run; the required
    preprocessed inputs must already exist. Set it to `True` if this
    workflow needs to produce those inputs first.
-   `do_working_point` is optional and is used to tune the selections.
    It is `False` in the supplied configuration.
-   `get_corrected_yields` is required for the **cut-variation** result
    only. It is not part of the `--central` sequence.
-   `data_driven_fraction` and `compute_luminosity` are additional steps
    to run in the **central** stage of the overall analysis.
-   The supplied YAML initially has `get_corrected_yields: False`,
    `data_driven_fraction: False`, and `compute_luminosity: False`.
    Change these switches as described below for the relevant run.

**Projection-switch implementation note:** In the supplied driver,
`proj_data` and `proj_mc` are used together as a gate: if either is
`True`, the projection script is called. The driver does not pass the
individual switch values to that script in the command shown in the
driver. Do not assume that setting just one selectively runs only data
or only MC without checking the projection script's own behaviour.

## Obtain central values

Run with option `--central` and set the following operations:

``` yaml
operations:
  preprocess: False
  do_working_point: False
  make_yaml: True
  proj_data: True
  proj_mc: True
  efficiencies: True
  get_raw_yields: True
  get_corrected_yields: False
  data_driven_fraction: True
  compute_luminosity: True
```

## Estimate corrected yields from cut variations

Run with option `--cutvar` and set the following operations:

``` yaml
operations:
  preprocess: False
  do_working_point: False
  make_yaml: True
  proj_data: True
  proj_mc: True
  efficiencies: True
  get_raw_yields: True
  get_corrected_yields: True
  data_driven_fraction: False
  compute_luminosity: False
```

## Compute the cross section

After completing the workflow stages above, run
`compute_cross_section.py` manually. The script accepts the
yaml config file of the analysis (`-c`, `--config`) and the
specification of whether a cross-section (`-xsec`, `--cross_section`)
or a dN/dy yield (`-dndy`, `--dndy`) is calculated

Examples:

``` bash
# Compute the corrected cross section
python3 compute_cross_section.py -c <analysis.yml> --cross_section

# Compute dN/dy
python3 compute_cross_section.py -c <analysis.yml> --dndy
```

The two calculation flags are independent boolean switches. Use the flag
corresponding to the quantity you want to compute. The script excerpt
does not specify the output filenames; check the
implementation/configuration for the exact outputs.

## 7. Compute the nuclear modification factor (R_\mathrm{AA}) manually

Once the corrected-yield ROOT file and the pp reference cross-section
ROOT file are available, run `compute_raa.py`:

``` bash
python3 compute_raa.py <corrYieldFile.root> <ppCrossSecFile.root> <outFile.root> \
  --system OO --energy 5.36 --centrality 0100 --batch
```
