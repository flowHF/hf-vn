"""flarefly / zfit backend."""
import os

from .. import _env  # noqa: F401  (ROOT must be imported before zfit/flarefly, as in the original script)
import zfit  # noqa: F401  pylint: disable=wrong-import-order
from flarefly.data_handler import DataHandler
from flarefly.fitter import F2MassFitter

from ..constraints import collect_constraints
from ..results import FitResult, SignalResult, canonical_par_name
from .base import FitBackend

_PDF_NAMES = {
    "kGaus": "gaussian",
    "kDoubleCBAsymm": "doublecb",
    "kExpo": "expo",
    "kLin": "chebpol1",
    "kPol2": "chebpol2",
}
def _as_fig(obj):
    """flarefly plotting helpers return either a figure or (figure, axes)."""
    return obj[0] if isinstance(obj, (tuple, list)) else obj


class FlareFlyBackend(FitBackend):
    name = "flarefly"

    def __init__(self, settings, model):
        super().__init__(settings, model)
        self._fitter = None
        self.data = None
        self.hist = None
        self.fit_result = None
        self.mc_fitters = {}          # signal label -> F2MassFitter of the MC prefit

    @property
    def fitter(self):
        return self._fitter

    # --- data ---------------------------------------------------------------------
    def set_data_hist(self, hist):
        self.hist = hist
        self.data = DataHandler(hist, limits=[self.s.fit_range_min, self.s.fit_range_max])

    def set_data_df(self, df, var_name="fM"):
        self.data = DataHandler(df, var_name=var_name, limits=[self.s.fit_range_min, self.s.fit_range_max])

    def set_data_tree(self, tree, var_name):
        self.data = DataHandler(tree, var_name=var_name, limits=[self.s.fit_range_min, self.s.fit_range_max])

    @property
    def is_unbinned(self):
        return not self.data.get_is_binned()

    def get_data(self):
        return self.data.to_pandas()["fM"].to_numpy()

    # --- helpers ------------------------------------------------------------------
    def _pdf_name(self, comp):
        if comp.is_template:
            return "kde_grid" if self.is_unbinned else "hist"
        if comp.func not in _PDF_NAMES:
            raise RuntimeError(f"{comp.func} is not supported by the flarefly backend")
        return _PDF_NAMES[comp.func]

    def reset(self):
        self._fitter = None
        self.mc_fitters = {}

    # --- set-up -------------------------------------------------------------------
    def setup(self):
        s, model = self.s, self.model
        model.finalize()
        sgn, bkg = model.signals(), model.backgrounds()

        # Rebin the data histogram if requested (only for binned fits)
        if not self.is_unbinned and s.rebin is not None:
            s.log(f"Rebinning data histogram to {s.rebin}")
            self.data = DataHandler(self.hist, limits=[s.fit_range_min, s.fit_range_max], rebin=s.rebin)

        self._fitter = F2MassFitter(
            self.data, name=s.fit_name,
            label_signal_pdf=[c.label for c in sgn], name_signal_pdf=[self._pdf_name(c) for c in sgn],
            name_background_pdf=[self._pdf_name(c) for c in bkg], label_bkg_pdf=[c.label for c in bkg],
            extended=self.is_unbinned)

        for comp in model.templates():
            limits = (s.fit_range_min, s.fit_range_max)
            if self.is_unbinned:
                s.log(f"Setting background KDE for source {comp.label}, idx {comp.idx}")
                handler = DataHandler(comp.template, limits=limits, nbins=100, var_name="fM")
                self._fitter.set_background_kde(comp.idx, handler)
            else:
                s.log(f"Setting background template for source {comp.label}, idx {comp.idx}")
                handler = DataHandler(comp.template, limits=limits, rebin=s.rebin)
                self._fitter.set_background_template(comp.idx, handler)

    # --- fit ----------------------------------------------------------------------
    @property
    def _comb_idx(self):
        return self.model.n_bkg - 1

    def apply_constraints(self, specs):
        for spec in specs:
            if spec.label not in self.model:
                raise KeyError(f"Cannot constrain {spec.name!r}: no component labelled {spec.label!r} "
                               f"(available: {list(self.model.components)})")
            comp = self.model[spec.label]
            setter = self._fitter.set_signal_initpar if comp.is_signal else self._fitter.set_background_initpar
            if spec.mode == "fix":
                kwargs = {"fix": True}
            else:
                kwargs = {"limits": list(spec.limits)} if spec.limits else {}
            self.s.log(f"---> {spec.mode} {spec.label}.{spec.name} = {spec.value}")
            setter(comp.idx, spec.name, spec.value, **kwargs)

    def fit(self):
        s, model, fitter = self.s, self.model, self._fitter

        # Default starting values, identical for every signal; the constraints below override them
        for comp in model.signals():
            if comp.pdg_mass is not None:
                fitter.set_signal_initpar(comp.idx, "mu", comp.pdg_mass,
                                          limits=[comp.pdg_mass - 0.03, comp.pdg_mass + 0.03])
            fitter.set_signal_initpar(comp.idx, "sigma", 0.015, limits=[0.005, 0.7])
        for par_name in ("c0", "c1", "c2"):
            lims = [0.0, 1e6] if par_name == "c0" else [-1000.0, 1000.0]
            fitter.set_background_initpar(self._comb_idx, par_name, 1000.0 if par_name == "c0" else 0.0,
                                          limits=lims)

        self._set_template_fractions()
        self.apply_constraints(collect_constraints(s, model))

        s.log(f"Performing flarefly fit on data with fit range {s.fit_range_min} - {s.fit_range_max} GeV/c\n")
        self.fit_result = fitter.mass_zfit()
        return self.fit_result.valid, self.fit_result.converged

    def _set_template_fractions(self):
        for comp in self.model.templates():
            if comp.anchor_mode == "free":
                self.s.log(f"Normalization of correlated bkg source {comp.label} is free!", "WARNING")
                self._fitter.set_background_initpar(comp.idx, "frac", 0.1, limits=[0., 1.])
                continue
            anchor = self.model[comp.anchor]
            anchor_frac = self.model.anchor_fraction(comp.anchor)
            frac = comp.frac / anchor_frac
            self.s.log(f"frac of chn {comp.label} wrt anchor {comp.anchor}: "
                       f"{comp.frac} / {anchor_frac} = {frac}")
            if comp.anchor_mode == "fix":
                if anchor.is_signal:
                    self._fitter.fix_bkg_frac_to_signal_pdf(comp.idx, anchor.idx, frac)
                else:
                    self._fitter.fix_bkg_frac_to_bkg_pdf(comp.idx, anchor.idx, frac)
            else:
                self._fitter.set_background_initpar(comp.idx, "frac", frac, limits=[0., 1.])

    # --- MC prefit ----------------------------------------------------------------
    def prefit_signal(self, comp, hist_mc):
        s = self.s
        mass = comp.init_mass
        handler = DataHandler(hist_mc, limits=[mass - 0.2, mass + 0.2], rebin=s.rebin)
        mc_fitter = F2MassFitter(handler, name=f"{s.fit_name}_mc_prefit_{comp.label}",
                                 label_signal_pdf=[comp.label], name_signal_pdf=[self._pdf_name(comp)],
                                 name_background_pdf=["nobkg"], label_bkg_pdf=["nobkg"])
        # the signal's own particle; the fitter's default one only if the signal has none tabulated
        mc_fitter.set_particle_mass(0, pdg_id=comp.pdg_id if comp.pdg_id is not None else s.particle.pdg)
        mc_fitter.set_signal_initpar(0, "sigma", 0.015, limits=[0., 0.1])
        mc_fitter.mass_zfit()
        self.mc_fitters[comp.label] = mc_fitter
        pars = {canonical_par_name(k): v for k, v in mc_fitter.get_signal_pars()[0].items()}

        s.mc_pars[comp.label] = pars
        info = {'params': dict(pars),
                'params_unc': {canonical_par_name(k): v for k, v in mc_fitter.get_signal_pars_uncs()[0].items()},
                'ry': float('nan'), 'ry_unc': float('nan'), 'chi2_over_ndf': float('nan')}
        try:
            info['ry'], info['ry_unc'] = mc_fitter.get_raw_yield(0)
            info['chi2_over_ndf'] = float(mc_fitter.get_chi2()) / mc_fitter.get_ndf()
        except Exception as exc:  # pylint: disable=broad-except
            s.log(f"MC prefit of {comp.label}: could not get yield or chi2: {exc}", "WARNING")
        s.mc_info[comp.label] = info

        return pars

    def plot_mc_prefit(self, logy, show_extra_info, loc=None, path=None, out_file=None):
        os.makedirs(path, exist_ok=True)
        s = self.s
        for label, mc_fitter in self.mc_fitters.items():
            fig, _ = mc_fitter.plot_mass_fit(style="ATLAS", figsize=(8, 8), axis_title=s.particle.x_axis_label,
                                             show_extra_info=show_extra_info, logy=logy,
                                             extra_info_loc=loc if loc is not None else ["lower right", "lower left"])
            fig.savefig(f"{path}/{label}_mc_prefit_{s.pt_label}.pdf", dpi=300, bbox_inches="tight")

    def plot_mc_prefit_raw_residuals(self, path):
        for label, mc_fitter in self.mc_fitters.items():
            fig = _as_fig(mc_fitter.plot_raw_residuals(style="ATLAS", figsize=(8, 8),
                                                       axis_title=self.s.particle.x_axis_label))
            fig.savefig(path.replace(".pdf", f"_{label}.pdf"), dpi=300, bbox_inches="tight")

    def plot_mc_prefit_std_residuals(self, path):
        for label, mc_fitter in self.mc_fitters.items():
            fig = _as_fig(mc_fitter.plot_std_residuals(style="ATLAS", figsize=(8, 8),
                                                       axis_title=self.s.particle.x_axis_label))
            fig.savefig(path.replace(".pdf", f"_{label}.pdf"), dpi=300, bbox_inches="tight")

    # --- plotting -----------------------------------------------------------------
    def plot_fit(self, logy, show_extra_info, loc=None, path=None, out_file=None):
        """Returns the matplotlib figure; saving it is left to the caller."""
        fig, _ = self._fitter.plot_mass_fit(style="ATLAS", figsize=(8, 8), axis_title=self.s.particle.x_axis_label,
                                            show_extra_info=show_extra_info, logy=logy,
                                            extra_info_loc=loc if loc is not None else ["lower right", "lower left"])
        fig.savefig(path, dpi=300, bbox_inches='tight')
        return fig

    def plot_raw_residuals(self, path):
        return self._fitter.plot_raw_residuals(style="ATLAS", figsize=(8, 8),
                                               axis_title=self.s.particle.x_axis_label)

    def plot_std_residuals(self, path):
        return self._fitter.plot_std_residuals(style="ATLAS", figsize=(8, 8),
                                               axis_title=self.s.particle.x_axis_label)

    # --- results ------------------------------------------------------------------
    def get_sweights(self, label):
        return self._fitter.get_sweights()[f"signal{self.model[label].idx}"]

    def get_bkg_yield(self, mass_min, mass_max):
        self.s.log("Getting background yield with flarefly not implemented yet", "WARNING")
        return 0.0, 0.0

    def get_result(self):
        f = self._fitter
        res = FitResult()
        if self.fit_result is not None:
            res.valid, res.converged = self.fit_result.valid, self.fit_result.converged
        try:
            chi2, ndf = float(f.get_chi2()), f.get_ndf()
            res.chi2, res.ndf, res.chi2_over_ndf = chi2, ndf, chi2 / ndf
        except Exception as exc:  # pylint: disable=broad-except
            self.s.log(f"Could not get chi2: {exc}", "WARNING")

        sgn_pars, sgn_uncs = f.get_signal_pars(), f.get_signal_pars_uncs()
        bkg_pars, bkg_uncs = f.get_bkg_pars(), f.get_bkg_pars_uncs()
        for comp in self.model:
            pars, uncs = (sgn_pars, sgn_uncs) if comp.is_signal else (bkg_pars, bkg_uncs)
            out_pars, out_uncs = ((res.signal_pars, res.signal_pars_uncs) if comp.is_signal
                                  else (res.bkg_pars, res.bkg_pars_uncs))
            for par_name, par_val in pars[comp.idx].items():
                out_pars[f"{par_name}_{comp.label}"] = par_val
                out_uncs[f"{par_name}_{comp.label}"] = uncs[comp.idx][par_name]
                neutral = canonical_par_name(par_name)
                res.params.setdefault(comp.label, {})[neutral] = par_val
                res.params_unc.setdefault(comp.label, {})[neutral] = uncs[comp.idx][par_name]

        for comp in self.model.signals():
            i = comp.idx
            sgn = SignalResult()
            sgn.ry, sgn.ry_unc = f.get_raw_yield(i)
            sgn.ry_bin_counting, sgn.ry_bin_counting_unc = f.get_raw_yield_bincounting(i, nsigma=5)
            sgn.signif, sgn.signif_unc = f.get_significance(i)
            sgn.s_over_b, sgn.s_over_b_unc = f.get_signal_over_background(i)
            pars, uncs = sgn_pars[i], sgn_uncs[i]
            mean_key = "mean" if "mean" in pars else "mu"
            sgn.mean, sgn.mean_unc = pars[mean_key], uncs[mean_key]
            sgn.sigma, sgn.sigma_unc = pars["sigma"], uncs["sigma"]
            res.signals[comp.label] = sgn
        return res
