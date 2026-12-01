"""RawYieldFitter: thin facade keeping the historical public API.

All the real work is delegated to
  * ``FitModel``      what is fitted (backend independent)
  * ``FitSettings``   how it is fitted (range, rebin, fixes, ...)
  * ``FitBackend``    flarefly or RooFit implementation
  * ``FitResult``     what came out
"""
from . import _env
from .backends import make_backend
from .model import FitModel
from .particles import get_particle
from .constraints import parse_constraints
from .settings import FitSettings
from . import templates


class RawYieldFitter:
    """Fitter of invariant mass spectra to extract raw yields."""

    def __init__(self, particle, pt_min, pt_max, label, minimizer, verbose=True):
        _env.logger(f"Initializing RawYieldFitter, verbosity: {verbose}", "INFO")
        self.verbose = verbose
        self.settings = FitSettings(fit_name=f"{particle}_{label}", particle=get_particle(particle),
                                    pt_min=pt_min, pt_max=pt_max, verbose=verbose)
        self.model = FitModel()
        self.backend = make_backend(minimizer, self.settings, self.model)

    # ------------------------------------------------------------------ read-only views
    @property
    def particle(self):
        return self.settings.particle.name

    @property
    def particle_pdg(self):
        return self.settings.particle.pdg

    @property
    def x_axis_label(self):
        return self.settings.particle.x_axis_label

    @property
    def signal_labels(self):
        return [c.label for c in self.model.signals()]

    @property
    def fit_name(self):
        return self.settings.fit_name

    @property
    def pt_min(self):
        return self.settings.pt_min

    @property
    def pt_max(self):
        return self.settings.pt_max

    @property
    def rebin(self):
        return self.settings.rebin

    @property
    def fit_range_min(self):
        return self.settings.fit_range_min

    @property
    def fit_range_max(self):
        return self.settings.fit_range_max

    @property
    def minimize_flarefly(self):
        return self.backend.name == "flarefly"

    @property
    def minimize_roofit(self):
        return self.backend.name == "roofit"

    @property
    def fitter(self):
        return self.backend.fitter

    @property
    def data(self):
        return self.backend.data

    @property
    def hist(self):
        return self.backend.hist

    @property
    def fit_result(self):
        return self.backend.fit_result

    # ------------------------------------------------------------------ configuration
    def set_name(self, fit_name):
        self.settings.log(f"Setting fit name: {fit_name}\n")
        self.settings.fit_name = fit_name

    def set_fit_range(self, fit_range_min, fit_range_max):
        self.settings.log(f"Setting fit range: {fit_range_min} - {fit_range_max} GeV/c\n")
        self.settings.fit_range_min = fit_range_min
        self.settings.fit_range_max = fit_range_max
        self.backend.on_fit_range_changed()

    def set_rebin(self, rebin):
        self.settings.log(f"Setting rebin: {rebin}\n")
        self.settings.rebin = rebin

    def set_fix_sgn_to_mc_prefit(self, fix):
        """Constraint case 1: with fix=True the shape parameters of each prefitted signal are fixed to
        the MC prefit values, otherwise they are only starting values (within [0.1, 10] x value)."""
        self.settings.log(f"Setting fix signal to MC prefit: {fix}\n")
        self.settings.fix_sgn_to_mc_prefit = fix

    # ------------------------------------------------------------------ data
    def set_data_to_fit_hist(self, data):
        s = self.settings
        s.log(f"Setting data to fit from histogram with limits {s.fit_range_min} - {s.fit_range_max} GeV/c"
              f" for fitter with name {s.fit_name}\n")
        self.backend.set_data_hist(data)

    def set_data_to_fit_df(self, data_df, var_name="fM"):
        s = self.settings
        s.log(f"Setting data to fit from dataframe of length {len(data_df)} with variable {var_name} "
              f"and limits {s.fit_range_min} - {s.fit_range_max} GeV/c\n")
        self.backend.set_data_df(data_df, var_name)

    def set_data_to_fit_tree(self, data_tree, var_name):
        self.backend.set_data_tree(data_tree, var_name)

    def get_data(self):
        return self.backend.get_data()

    # ------------------------------------------------------------------ model building
    def add_sgn_func(self, sgn_func, label, particle=None, mc_hist=None):
        """Add a signal: function, label, particle and optionally the MC histogram for the MC prefit.
        All signals are treated alike, whatever their order."""
        self.model.add_signal(sgn_func, label, particle, mc_hist)

    def add_bkg_func(self, bkg_func, label):
        self.model.add_background(bkg_func, label)

    def set_mc_hist(self, label, hist):
        """Attach (or replace) the MC histogram used by the MC prefit of signal ``label``."""
        comp = self.model[label]
        if not comp.is_signal:
            raise ValueError(f"{label!r} is not a signal")
        comp.mc_hist = hist

    def remove_signal(self, label):
        """Remove a signal (and its settings). Call before setup()."""
        if not self.model[label].is_signal:
            raise ValueError(f"{label!r} is not a signal")
        self.model.remove(label)
        s = self.settings
        s.mc_pars.pop(label, None)
        s.mc_info.pop(label, None)
        self.clear_constraints(label)

    def remove_sec_peak(self):
        """Legacy: remove the second signal in insertion order. Prefer remove_signal(label)."""
        signals = self.model.signals()
        if len(signals) > 1:
            self.remove_signal(signals[1].label)

    def add_corr_bkgs(self, cfg, corr_bkgs_dir, sel_string, pt_min, pt_max, var_name="fM"):
        corr = templates.load_corr_bkgs(cfg, corr_bkgs_dir, sel_string, pt_min, pt_max,
                                        unbinned=self.backend.is_unbinned, verbose=self.verbose)
        if corr is None:
            return
        self.settings.templates_type = cfg.get('templ_type', 'raw')  # 'raw', 'smear', 'shift', 'smear_shift'
        self.model.sgn_templ_name = corr.sgn_templ_name
        self.model.sgn_templ_frac = corr.sgn_templ_frac

        for spec in corr.specs:
            self.model.add_template(spec.label, spec.template, spec.frac,
                                    spec.anchor_mode, spec.anchor, spec.cocktail_pos)


    # ------------------------------------------------------------------ MC prefit
    def prefit_mc(self, input_path=None, labels=None):
        """Fit each signal to its own MC histogram.

        The histogram of a signal is ``mc_hist`` (given in add_sgn_func / set_mc_hist) or, when missing
        and ``input_path`` is given, the one read from that file for the signal's label. Signals with
        no histogram are skipped. ``labels`` restricts the prefit to some signals.
        """
        s = self.settings
        s.log(f"Performing MC prefit with fit range {s.fit_range_min} - {s.fit_range_max} GeV/c\n")
        for comp in self.model.signals():
            if labels is not None and comp.label not in labels:
                continue
            hist_mc = comp.mc_hist
            if hist_mc is None and input_path is not None:
                try:
                    hist_mc = templates.load_mc_signal_hist(input_path, comp.label, s.fit_range_min,
                                                            s.fit_range_max, s.pt_min, s.pt_max, s.templates_type)
                except Exception as exc:  # pylint: disable=broad-except
                    s.log(f"Prefit not available for signal function {comp.label}: {exc}", "ERROR")
                    continue
            if hist_mc is None:
                s.log(f"No MC histogram for signal {comp.label}, skipping its prefit", "WARNING")
                continue
            self.backend.prefit_signal(comp, hist_mc)
            s.mc_info.setdefault(comp.label, {})['hist'] = hist_mc

    def get_mc_info(self):
        """Summary of the MC prefit of each signal: {label: {'params', 'params_unc' (backend-neutral names), 'ry', 'ry_unc',
        'chi2_over_ndf', 'hist' (the MC mass histogram)}}"""
        return self.settings.mc_info

    def get_mc_pars(self):
        """MC-prefit parameters, {signal label: {parameter: value}}; reusable in another fitter."""
        return self.settings.mc_pars

    def set_mc_pars(self, mc_pars):
        _env.logger(f"Setting MC parameters for the fitter: {mc_pars}", "INFO")
        self.settings.mc_pars = mc_pars

    def plot_mc_prefit(self, logy, show_extra_info, loc=None, path=None, out_file=None):
        return self.backend.plot_mc_prefit(logy, show_extra_info, loc, path, out_file)

    def plot_mc_prefit_raw_residuals(self, path):
        return self.backend.plot_mc_prefit_raw_residuals(path)

    def plot_mc_prefit_std_residuals(self, path):
        return self.backend.plot_mc_prefit_std_residuals(path)

    # ------------------------------------------------------------------ parameter constraints
    # Two mechanisms only (see constraints.py):
    #   1. MC prefit: prefit_mc() + set_fix_sgn_to_mc_prefit(), applied to every prefitted signal
    #   2. constrain(label, {...}): explicit constraints on the parameters of one component
    def constrain(self, label, constraints):
        """Constrain named parameters of ONE component (signal or background), applied at fit().

        constraints: {parameter: spec}, parameter names backend-neutral and case-insensitive
        (mu, sigma, alphal, nl, alphar, nr, lambda, c0, c1, ...); spec is
            number | {"fix": v} | {"init": v, "limits": [low, high]}   (limits optional, parameter stays free)
        Repeating a (label, parameter) replaces the previous constraint; explicit constraints override
        the MC-prefit ones. The label must exist when fit() runs.
        """
        for spec in parse_constraints(label, constraints):
            self.settings.constraints[(spec.label, spec.name)] = spec

    def clear_constraints(self, label=None):
        """Remove the explicit constraints of one component, or of all if label is None."""
        c = self.settings.constraints
        for key in [k for k in c if label is None or k[0] == label]:
            del c[key]

    def fix_pars_from_result(self, result, labels=None, pars=None, exclude=("frac",), label_map=None,
                             mode="fix"):
        """Constrain components to the parameters of a previous fit (via constrain()).

        result:    a FitResult, or a RawYieldFitter that has already been fitted
        labels:    only these components of the previous fit (default all)
        pars:      only these parameters (default all), e.g. ["sigma", "alphal", "nl"]
        exclude:   parameters never transferred (fractions by default)
        label_map: {label in previous fit: label in this fit} when component names differ
        mode:      'fix' or 'init' (starting values only)
        """
        if mode not in ("fix", "init"):
            raise ValueError("mode must be 'fix' or 'init'")
        if hasattr(result, "get_result"):
            result = result.get_result()
        label_map = label_map or {}
        for label, values in result.get_pars(labels, pars, exclude).items():
            self.constrain(label_map.get(label, label),
                           {name: (val if mode == "fix" else {"init": val}) for name, val in values.items()})

    # ------------------------------------------------------------------ run
    def setup(self):
        self.backend.setup()

    def fit(self):
        """Run the fit; returns (valid, converged) for flarefly or (status, covQual) for RooFit."""
        return self.backend.fit()

    def reset(self):
        """Forget the model (components, templates) and the explicit constraints; data, settings and
        the MC-prefit parameters are kept."""
        _env.logger("############## Resetting fitter ##############", "INFO")
        self.model.clear()
        self.settings.constraints.clear()
        self.backend.reset()

    # ------------------------------------------------------------------ results & plots
    def get_result(self):
        """Structured result (``FitResult``)."""
        return self.backend.get_result()

    def get_fit_info(self):
        """Legacy tuple (fit_info, signal_pars, signal_pars_uncs, bkg_pars, bkg_pars_uncs)."""
        return self.get_result().as_legacy_tuple()

    def get_sweights_sgn(self, label):
        return self.backend.get_sweights(label)

    def get_bkg_yield(self, mass_min, mass_max):
        return self.backend.get_bkg_yield(mass_min, mass_max)

    def get_fitter(self):
        return self.backend.fitter

    def get_name(self):
        return self.settings.fit_name

    def plot_fit(self, logy, show_extra_info, loc=None, path=None, out_file=None):
        """flarefly: returns the matplotlib figure (not saved). RooFit: saves to ``path``, returns the canvas."""
        self.settings.log(f"Plotting fit to {path}\n")
        return self.backend.plot_fit(logy, show_extra_info, loc, path, out_file)

    def plot_raw_residuals(self, path):
        return self.backend.plot_raw_residuals(path)

    def plot_std_residuals(self, path):
        return self.backend.plot_std_residuals(path)
