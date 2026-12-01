"""Raw-yield extraction from invariant-mass spectra.

Layout
------
fitter.py            RawYieldFitter: facade with the public API
model.py             FitModel / FitComponent: what is fitted (no ROOT needed)
settings.py          FitSettings: how it is fitted (range, rebin, constraints)
constraints.py       the two ways to constrain a fit, reduced to ParSpec
results.py           FitResult / SignalResult
templates.py         reading correlated-background templates and MC shapes
particles.py         static particle information
backends/            FitBackend interface, flarefly and RooFit implementations

Typical use::

    from rawyield import RawYieldFitter

    fitter = RawYieldFitter("Dplus", 2., 3., "default", "flarefly")
    fitter.set_fit_range(1.7, 2.05)
    fitter.set_rebin(2)
    fitter.set_data_to_fit_hist(hist)
    fitter.add_sgn_func("kGaus", "DplusToPiKPi", "Dplus")
    fitter.add_bkg_func("kExpo", "Comb. bkg")
    fitter.setup()
    valid, converged = fitter.fit()
    result = fitter.get_result()
    print(result.signals["DplusToPiKPi"].ry)

Signals are all equivalent: each has a function, a label, a particle and optionally an MC
histogram for the MC prefit (any number of them, in any order)::

    fitter.add_sgn_func("kGaus", "DplusToPiKPi", "Dplus", mc_hist=h_mc_dplus)
    fitter.add_sgn_func("kGaus", "DsToKKPi", "Ds")                  # no MC: skipped by the prefit
    fitter.set_mc_hist("DsToKKPi", h_mc_ds)                         # or attach it later
    fitter.remove_signal("DsToKKPi")

Parameters are constrained in exactly two ways.

1. Each signal constrained to its MC prefit::

    fitter.prefit_mc()                         # or prefit_mc(path) to read missing histograms from file
    fitter.set_fix_sgn_to_mc_prefit(True)      # fix the shape parameters (False: starting values only)

2. A dictionary of constraints on the parameters of one component::

    fitter.constrain("DplusToPiKPi", {
        "sigma": 0.012,                                 # a number fixes the parameter
        "mu": {"init": 1.869, "limits": [1.85, 1.89]},  # starting value + limits, stays free
    })
    fitter.fix_pars_from_result(result, labels=["DplusToPiKPi"], pars=["sigma"])  # from a previous fit
"""
from .constraints import ParSpec
from .fitter import RawYieldFitter
from .model import FitComponent, FitModel
from .results import FitResult, SignalResult
from .settings import FitSettings

__all__ = ["RawYieldFitter", "FitModel", "FitComponent", "FitSettings", "FitResult", "SignalResult", "ParSpec"]
