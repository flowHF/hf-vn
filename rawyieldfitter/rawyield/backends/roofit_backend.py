"""RooFit backend. RooFit objects are created lazily from the FitModel description."""
import numpy as np
import os

from .. import _env
import ROOT  # pylint: disable=import-error,wrong-import-order
from ROOT import RooFit, TBox, TCanvas, TLegend, TLine, TColor  # pylint: disable=import-error,no-name-in-module

from ..constraints import collect_constraints
from ..results import FitResult, SignalResult
from .base import FitBackend

CORR_BKGS_COLORS = [
    TColor.GetColor("#0072B2"),
    TColor.GetColor("#D55E00"),
    TColor.GetColor("#009E73"),
    TColor.GetColor("#CC79A7"),
    TColor.GetColor("#56B4E9"),
    TColor.GetColor("#882255"),
    TColor.GetColor("#E69F00"),
    TColor.GetColor("#444444"),
    TColor.GetColor("#117733"),
    TColor.GetColor("#AA3377"),
    TColor.GetColor("#DDCC77"),
    TColor.GetColor("#999933"),
    TColor.GetColor("#332288"),
    TColor.GetColor("#88CCEE"),
    TColor.GetColor("#CC6677"),
    TColor.GetColor("#AA4499"),
    TColor.GetColor("#44AA99"),
    TColor.GetColor("#9999CC"),
    TColor.GetColor("#DDCC77"),
    TColor.GetColor("#117733"),
    TColor.GetColor("#332288"),
    TColor.GetColor("#88CCEE"),
    TColor.GetColor("#CC6677"),
    TColor.GetColor("#AA4499"),
    TColor.GetColor("#44AA99"),
    TColor.GetColor("#9999CC"),
]

class RooFitBackend(FitBackend):
    name = "roofit"

    def __init__(self, settings, model):
        super().__init__(settings, model)
        self.var = None               # RooRealVar of the invariant mass
        self.data = None
        self.hist = None              # input histogram, as given by the user
        self.fit_hist = None          # histogram actually fitted: the input one, rebinned if requested
        self.fit_result = None
        self.roo_model = None         # RooAddPdf of all components

    # --- data ---------------------------------------------------------------------
    def on_fit_range_changed(self):
        # Very loose range, constrained specifically for each fit
        self.var = ROOT.RooRealVar("fM", "Invariant Mass", self.s.fit_range_min, self.s.fit_range_max)

    def set_data_hist(self, hist):
        self.hist = hist
        self.fit_hist = hist
        self.data = self._make_dataset("data_hist", hist)

    def set_data_df(self, df, var_name="fM"):
        s = self.s
        tmp_tree = ROOT.TTree("tmp_tree", "temporary tree")
        buf_m = np.zeros(1, dtype="float64")
        tmp_tree.Branch("fM", buf_m, "fM/D")
        for m in df[var_name].to_numpy():
            if m < s.fit_range_min or m >= s.fit_range_max:
                continue
            buf_m[0] = float(m)
            tmp_tree.Fill()
        self.data = ROOT.RooDataSet("data", "dataset from dataframe", tmp_tree, ROOT.RooArgList(self.var))

    def set_data_tree(self, tree, var_name):
        s = self.s
        self.data = ROOT.RooDataSet("data", "dataset with fM", tree,
                                    ROOT.RooArgSet(ROOT.RooRealVar(var_name, var_name,
                                                                   s.fit_range_min, s.fit_range_max)))

    @property
    def is_unbinned(self):
        return False

    def get_data(self):
        self.s.log("get_data not available with the RooFit backend", "WARNING")
        return None

    def reset(self):
        self.roo_model = None
        for comp in self.model:
            comp.backend.clear()

    def _bin_window(self, hist):
        """First and last bin of ``hist`` in the fit range, and the lower/upper edge of that window of bins"""
        s = self.s
        ax = hist.GetXaxis()
        first = max(ax.FindBin(s.fit_range_min + 1e-9), 1)
        last = min(ax.FindBin(s.fit_range_max - 1e-9), hist.GetNbinsX())
        return first, last, ax.GetBinLowEdge(first), ax.GetBinUpEdge(last)

    def _impose_binning(self, hist):
        """
        Set binning and range of the shared observable fM to the bins of ``hist`` in the fit range. Every dataset
        (data, MC, templates) does it when it is built, so fM ends up with the binning of the LAST one: it has to be
        set again to the one of the data before fitting and plotting, otherwise the data points are drawn in bins
        shifted with respect to the histogram.
        """
        first, last, low, high = self._bin_window(hist)
        self.var.setBinning(ROOT.RooBinning(last - first + 1, low, high))

    def _make_dataset(self, name, hist):
        """
        RooDataHist of ``hist`` on the observable fM, in the fit range.

        RooFit fills a RooDataHist by evaluating the observable at the centre of each histogram bin and looking up
        the bin of the *observable's own binning*. fM is shared by all the datasets, so it still carries the binning
        of the previous histogram (e.g. 1 MeV bins of the input histogram when the rebinned, 2 MeV one is built):
        the centres of the coarse bins then fall on the edges (rebin 2) or inside (rebin 3, ...) of the fine bins,
        only one fine bin out of ``rebin`` is filled and the others stay empty. Hence the binning of fM is set to
        the one of ``hist`` before building the dataset, which is then checked.
        """
        s = self.s
        first, last, _, _ = self._bin_window(hist)
        n_bins = last - first + 1
        self._impose_binning(hist)

        data = ROOT.RooDataHist(name, name, ROOT.RooArgList(self.var), hist)

        # the dataset must have exactly the bins of the histogram in the fit range, with all the entries
        expected = hist.Integral(first, last)
        if data.numEntries() != n_bins or abs(data.sumEntries() - expected) > 1e-6 * max(abs(expected), 1.):
            s.log(f"{name}: {data.numEntries()} bins and {data.sumEntries():.1f} entries, expected {n_bins} bins and "
                  f"{expected:.1f} entries of {hist.GetName()} in the fit range", "WARNING")
        return data

    # --- building the RooFit objects ------------------------------------------------
    def _yield_var(self, comp, start, high):
        return ROOT.RooRealVar(f"yield_{comp.label}", f"yield_{comp.label}", start, 0, high)

    def _build_component(self, comp):
        b, label, var = comp.backend, comp.label, self.var
        if comp.is_template:
            b["frac_var"] = ROOT.RooRealVar(f"frac_{label}", f"frac_{label}", comp.frac)
            b["dataset"] = self._make_dataset(f"dataset_{label}", comp.template)
            b["pdf"] = ROOT.RooHistPdf(label, label, ROOT.RooArgSet(var), b["dataset"])
            b["yield"] = self._yield_var(comp, 5000, 1e7)
            return

        mass = comp.init_mass
        if comp.func == "kGaus":
            b["par_mu"] = ROOT.RooRealVar(f"mu_{label}", f"mean_{label}", mass, mass - 0.02, mass + 0.02)
            b["par_sigma"] = ROOT.RooRealVar(f"sigma_{label}", f"sigma_{label}", 0.015, 0.005, 0.1)
            b["pdf"] = ROOT.RooGaussian(label, label, var, b["par_mu"], b["par_sigma"])
            b["yield"] = self._yield_var(comp, 5000, 1e7)
        elif comp.func == "kDoubleCBAsymm":
            b["par_mu"] = ROOT.RooRealVar(f"mu_{label}", f"mean_{label}", mass, mass - 0.02, mass + 0.02)
            b["par_sigma"] = ROOT.RooRealVar(f"sigma_{label}", f"sigma_{label}", 0.015, 0.005, 0.1)
            b["par_alphaL"] = ROOT.RooRealVar(f"alphaL_{label}", f"alphaL_{label}", 1.885, 0.5, 5.0)
            b["par_nL"] = ROOT.RooRealVar(f"nL_{label}", f"nL_{label}", 1.90, 0.5, 10.0)
            b["par_alphaR"] = ROOT.RooRealVar(f"alphaR_{label}", f"alphaR_{label}", 1.391, 0.5, 5.0)
            b["par_nR"] = ROOT.RooRealVar(f"nR_{label}", f"nR_{label}", 8.188, 0.5, 20.0)
            b["pdf"] = ROOT.RooCrystalBall(label, label, var, b["par_mu"], b["par_sigma"],
                                           b["par_alphaL"], b["par_nL"], b["par_alphaR"], b["par_nR"])
            b["yield"] = self._yield_var(comp, 5000, 1e7)
        elif comp.func == "kGausExpTails":
            b["par_mu"] = ROOT.RooRealVar(f"mu_{label}", f"mean_{label}", mass, mass - 0.02, mass + 0.02)
            b["par_sigma"] = ROOT.RooRealVar(f"sigma_{label}", f"sigma_{label}", 0.015, 0.005, 0.1)
            b["par_taulL"] = ROOT.RooRealVar(f"taulL_{label}", f"taulL_{label}", 1.885, 0.5, 5.0)
            b["par_tauR"] = ROOT.RooRealVar(f"tauR_{label}", f"tauR_{label}", 1.90, 0.5, 10.0)
            b["pdf"] = ROOT.RooGaussExpTails(label, label, var, b["par_mu"], b["par_sigma"],
                                             b["par_taulL"], b["par_tauR"])
            b["yield"] = self._yield_var(comp, 5000, 1e7)
        elif comp.func == "kExpo":
            b["par_lambda"] = ROOT.RooRealVar(f"lambda_{label}", f"exponential lambda_{label}", -1.0, -5.0, 0.0)
            b["pdf"] = ROOT.RooExponential(label, label, var, b["par_lambda"])
            b["yield"] = self._yield_var(comp, 100000, 1e8)
        elif comp.func in ("kLin", "kPol2", "kPol3"):
            n_coeff = {"kLin": 1, "kPol2": 2, "kPol3": 3}[comp.func]
            coeffs = ROOT.RooArgList()
            for i in range(1, n_coeff + 1):
                par = ROOT.RooRealVar(f"c{i}_{label}", f"c{i}_{label}", 0.0, -1.0, 1.0)
                b[f"par_c{i}"] = par
                coeffs.add(par)
            b["pdf"] = ROOT.RooChebychev(label, label, var, coeffs)
            b["yield"] = self._yield_var(comp, 100000, 1e8)
        else:
            raise RuntimeError(f"Function {comp.func} not supported by the RooFit backend")


    def _ensure_built(self):
        if self.var is None:
            raise RuntimeError("Set the fit range before building the RooFit model")
        for comp in self.model:
            if "pdf" not in comp.backend:
                self._build_component(comp)

    def setup(self):
        s = self.s
        self.model.finalize()
        self._ensure_built()
        s.log(f"Setting up RooFit PDFs for fit range {s.fit_range_min} - {s.fit_range_max} GeV/c\n")

        # Link the yields of the templated components to their anchors
        for comp in self.model:
            if comp.is_template:
                if comp.anchor_mode == "free":
                    s.log(f"Normalization of correlated bkg source {comp.label} is free!", "WARNING")
                    continue
                anchor = self.model[comp.anchor]
                anchor_frac = self.model.anchor_fraction(comp.anchor)
                frac = comp.frac / anchor_frac
                s.log(f"frac of chn {comp.label} wrt anchor {comp.anchor}: {comp.frac} / {anchor_frac} = {frac}",
                      "WARNING")
                frac_var = comp.backend["frac_var"]
                frac_var.setVal(frac)
                frac_var.setMin(0.)
                frac_var.setMax(1.)
                if comp.anchor_mode == "fix":
                    s.log(f"Fixing fraction of component {comp.label} to value {frac}", "WARNING")
                    frac_var.setConstant(True)
                comp.backend["yield_lin"] = ROOT.RooLinearVar(     # a * X + b = frac * anchor_yield + 0
                    f"yield_{comp.label}_lin", f"yield_{comp.label}_lin",
                    anchor.backend["yield"], RooFit.RooConst(frac_var.getVal()), RooFit.RooConst(0.0))
            comp.backend["ext_pdf"] = ROOT.RooExtendPdf(
                f"ext_{comp.label}", f"extended_{comp.label}", comp.backend["pdf"], self._yield_of(comp))

    @staticmethod
    def _yield_of(comp):
        return comp.backend.get("yield_lin", comp.backend["yield"])

    # --- constraints --------------------------------------------------------------
    def apply_constraints(self, specs):
        self._ensure_built()
        for spec in specs:
            if spec.label not in self.model:
                raise KeyError(f"Cannot constrain {spec.name!r}: no component labelled {spec.label!r} "
                               f"(available: {list(self.model.components)})")
            comp = self.model[spec.label]
            pars = {k[4:].lower(): v for k, v in comp.backend.items() if k.startswith("par_")}
            if spec.name not in pars:
                raise KeyError(f"Component {spec.label!r} ({comp.func}) has no parameter {spec.name!r}; "
                               f"available: {sorted(pars)}")
            par = pars[spec.name]
            self.s.log(f"---> {spec.mode} {spec.label}.{spec.name} = {spec.value}")
            if spec.limits:
                par.setRange(*spec.limits)
            par.setVal(spec.value)
            par.setConstant(spec.mode == "fix")

    # --- MC prefit ----------------------------------------------------------------
    def prefit_signal(self, comp, hist_mc):
        s = self.s
        self._ensure_built()
        mass = comp.init_mass
        range_name = f"mc_fit_{comp.label}"
        self.var.setRange(range_name, mass - 0.2, mass + 0.2)
        hist_mc = self._rebin(hist_mc)
        mc_data = self._make_dataset(f"mc_dataset_{comp.label}", hist_mc)
        comp.backend["mchist"] = mc_data
        comp.backend["mchist_th1"] = hist_mc
        mc_result = comp.backend["pdf"].fitTo(mc_data, RooFit.Range(range_name), RooFit.Save(),
                                              RooFit.PrintLevel(1 if s.verbose else -1),
                                              RooFit.PrintEvalErrors(1 if s.verbose else 0))
        pars = {k[4:].lower(): par.getVal() for k, par in comp.backend.items() if k.startswith("par_")}
        s.mc_pars[comp.label] = pars

        # Summary, taken now: the parameters are shared with the data fit and change when it runs.
        # The MC yield is the number of MC entries in the fit range (the MC pdf is not extended)
        n_mc = mc_data.sumEntries("1", range_name)
        info = {'params': dict(pars),
                'params_unc': {k[4:].lower(): par.getError() for k, par in comp.backend.items() if k.startswith("par_")},
                'ry': n_mc, 'ry_unc': float(np.sqrt(n_mc)), 'chi2_over_ndf': float('nan')}
        try:
            chi2 = comp.backend["pdf"].createChi2(mc_data, RooFit.Range(range_name), RooFit.NumCPU(1)).getVal()
            ax = hist_mc.GetXaxis()
            n_bins = ax.FindBin(min(mass + 0.2, s.fit_range_max) - 1e-9) - ax.FindBin(max(mass - 0.2, s.fit_range_min) + 1e-9) + 1
            ndf = max(n_bins - int(mc_result.floatParsFinal().getSize()), 1)
            info['chi2_over_ndf'] = float(chi2) / ndf
        except Exception as exc:  # pylint: disable=broad-except
            s.log(f"MC prefit of {comp.label}: could not get chi2: {exc}", "WARNING")
        s.mc_info[comp.label] = info

        return pars


    # --- fit ----------------------------------------------------------------------
    def _rebin(self, hist, factor=None):
        """Clone of ``hist`` rebinned by ``factor`` (default: the rebin of the settings); ``hist`` itself if factor <= 1."""
        factor = self.s.rebin if factor is None else factor
        if factor in (None, 1) or not isinstance(hist, ROOT.TH1):
            return hist
        h_reb = hist.Clone(f"{hist.GetName()}_reb{factor}")
        h_reb.SetDirectory(0)
        n_orig = h_reb.GetNbinsX()
        h_reb.Rebin(factor)
        n_lost = n_orig - h_reb.GetNbinsX() * factor
        if n_lost > 0:
            _env.logger(f"Rebin({factor}) of {hist.GetName()}: {n_lost} trailing bins dropped "
                        f"({100. * n_lost / n_orig:.2f}%)", "WARNING")
        return h_reb

    def _rebinned_data(self):
        """Rebin the input histogram: the rebinned one is what is fitted, plotted and used for chi2/ndf."""
        self.fit_hist = self._rebin(self.hist)
        if self.fit_hist is not self.hist:
            self.data = self._make_dataset("data_rebinned", self.fit_hist)
        if isinstance(self.fit_hist, ROOT.TH1):  # the MC and template datasets changed the binning of fM
            self._impose_binning(self.fit_hist)

    def _plot_binning(self, hist=None):
        """
        Binning of the fitted histogram (``hist`` if given) in the fit range, so that frame, data points, pulls,
        curves (normalised to the bin width of the frame) and chi2/ndf all see the same bins.
        Returns (number of bins, bin width in MeV, maximum bin content in the fit range)
        """
        s = self.s
        hist = self.fit_hist if hist is None else hist
        if not isinstance(hist, ROOT.TH1):            # unbinned input: nothing to read the binning from
            return int(round((s.fit_range_max - s.fit_range_min) / (0.001 * (s.rebin or 2)))), 1000. * 0.001 * (s.rebin or 2), 0.
        width = hist.GetXaxis().GetBinWidth(1)
        first, last, low, high = self._bin_window(hist)
        n_bins = last - first + 1      # the bins of the dataset
        if abs((high - low) - (s.fit_range_max - s.fit_range_min)) > 1e-6:
            s.log(f"Fit range {s.fit_range_min}-{s.fit_range_max} does not match the bin edges of {hist.GetName()}: "
                  f"the bins cover {low}-{high}", "WARNING")
        ymax = max(hist.GetBinContent(i) for i in range(first, last + 1))
        return n_bins, 1000. * width, ymax

    def fit(self):
        s = self.s
        s.log(f"Performing RooFit fit on data with fit range {s.fit_range_min} - {s.fit_range_max} GeV/c")
        self._ensure_built()
        self.apply_constraints(collect_constraints(s, self.model))

        if self.roo_model is None:
            labels = " + ".join(c.label for c in self.model)
            self.roo_model = ROOT.RooAddPdf(labels, labels,
                                            ROOT.RooArgList(*[c.backend["pdf"] for c in self.model]),
                                            ROOT.RooArgList(*[self._yield_of(c) for c in self.model]))
            if s.verbose:
                for comp in self.model:
                    y = self._yield_of(comp)
                    s.log(f"Component {comp.label}: yield variable = {y.GetName()}, value = {y.getVal()}")
            self.var.setRange("fit", s.fit_range_min, s.fit_range_max)

        self._rebinned_data()
        self.fit_result = self.roo_model.fitTo(
            self.data, RooFit.Extended(True), RooFit.Range("fit"), RooFit.SumW2Error(True), RooFit.Save(True),
            RooFit.PrintLevel(1 if s.verbose else -1), RooFit.PrintEvalErrors(1 if s.verbose else 0))

        if s.verbose:
            r = self.fit_result
            s.log("=== Fit status ===", "WARNING")
            s.log(f"status = {r.status()}, covQual = {r.covQual()}, edm = {r.edm()}, minNll = {r.minNll()}")
            s.log("=== Floating parameters ===", "WARNING")
            r.floatParsFinal().Print("v")
            s.log("=== Constant parameters ===", "WARNING")
            r.constPars().Print("v")
            s.log("=== Correlation matrix ===", "WARNING")
            r.correlationMatrix().Print()

        # Covariance matrix status from TMinuit documentation
        # 0= not calculated at all
        # 1= approximation only, not accurate
        # 2= full matrix, but forced positive-definite
        # 3= full accurate covariance matrix 

        return self.fit_result.status() == 0, self.fit_result.covQual() == 3

    # --- results ------------------------------------------------------------------
    def get_bkg_yield(self, mass_min, mass_max):
        comb = self.model.comb_bkg()
        self.var.setRange("subrange", mass_min, mass_max)
        frac = comb.backend["pdf"].createIntegral(ROOT.RooArgSet(self.var), RooFit.NormSet(self.var),
                                                  RooFit.Range("subrange")).getVal()
        nbkg = comb.backend["yield"].getVal()
        bkg_in_range = ROOT.RooFormulaVar("bkg_in_range", "@0 * @1",
                                          ROOT.RooArgList(RooFit.RooConst(frac), comb.backend["yield"]))
        err = bkg_in_range.getPropagatedError(self.fit_result) if self.fit_result else 0.0
        return frac * nbkg, err

    def get_result(self):
        res = FitResult(valid=self.fit_result.status(), converged=self.fit_result.covQual())
        try:
            chi2 = float(self.roo_model.createChi2(self.data, RooFit.Range("fit"), RooFit.NumCPU(1)).getVal())
            if not isinstance(self.fit_hist, ROOT.TH1):
                raise RuntimeError("ndf needs a binned input histogram")
            n_bins = self._plot_binning()[0]
            ndf = max(n_bins - int(self.fit_result.floatParsFinal().getSize()), 1)
            res.chi2, res.ndf, res.chi2_over_ndf = chi2, ndf, chi2 / ndf
        except Exception as exc:  # pylint: disable=broad-except
            self.s.log(f"Could not get chi2: {exc}", "WARNING")

        comb_yield = self.model.comb_bkg().backend["yield"].getVal()
        for comp in self.model:
            pars, uncs = ((res.signal_pars, res.signal_pars_uncs) if comp.is_signal
                          else (res.bkg_pars, res.bkg_pars_uncs))
            for par in comp.backend["pdf"].getParameters(self.data):
                pars[par.GetName()] = par.getVal()
                uncs[par.GetName()] = par.getError()

        for comp in self.model:
            for key, par in comp.backend.items():
                if key.startswith("par_"):
                    res.params.setdefault(comp.label, {})[key[4:].lower()] = par.getVal()
                    res.params_unc.setdefault(comp.label, {})[key[4:].lower()] = par.getError()

        for comp in self.model.signals():
            b = comp.backend
            sgn = SignalResult()
            sgn.ry, sgn.ry_unc = b["yield"].getVal(), b["yield"].getError()
            sgn.signif = sgn.ry / np.sqrt(sgn.ry + comb_yield)     # S / sqrt(S + B); uncertainty TODO
            sgn.signif_unc = 0.0
            sgn.mean, sgn.mean_unc = b["par_mu"].getVal(), b["par_mu"].getError()
            sgn.sigma, sgn.sigma_unc = b["par_sigma"].getVal(), b["par_sigma"].getError()
            res.signals[comp.label] = sgn
        return res

    # --- plotting -----------------------------------------------------------------
    def _plot_style(self, comp):
        if comp.is_template:
            color = CORR_BKGS_COLORS[comp.cocktail_pos]
            return dict(fill_color=color, fill_style=1001, line_color=color,
                        line_width=2, draw_option="F")
        if comp.is_signal:
            color = TColor.GetColorTransparent(ROOT.kAzure + 4 + 2 * comp.order, 0.6)
            return dict(fill_color=color, fill_style=3145, line_color=ROOT.kAzure + 4,
                        line_width=2, draw_option="F")
        return dict(line_color=ROOT.kOrange + 1 + 2 * comp.order, line_width=2,
                    line_style=9 if comp.label == "Comb. bkg" else 1, draw_option="L")

    def _make_template_plot_hist(self, comp):
        """Create a TH1 clone scaled to the fitted template yield."""
        source = comp.template
        if source is None:
            self.s.log(f"{comp.label}: missing template histogram", "WARNING")
            return None

        hist = source.Clone(f"{comp.label}_plot_hist")
        hist.SetDirectory(0)
        # same bin width as the fitted data (= the rebin factor if template and data were binned alike)
        factor = int(round(self._plot_binning()[1] / (1000. * hist.GetXaxis().GetBinWidth(1))))
        if factor > 1:
            hist.Rebin(factor)
        integral = hist.Integral()
        if integral <= 0:
            self.s.log(f"{comp.label}: template has zero integral", "WARNING")
            return None

        hist.Scale(float(self._yield_of(comp).getVal()) / integral)
        info = self._plot_style(comp)
        hist.SetFillColor(info["fill_color"])
        hist.SetFillStyle(info["fill_style"])
        hist.SetLineColor(info["line_color"])
        hist.SetLineWidth(info["line_width"])
        hist.GetXaxis().SetRangeUser(self.s.fit_range_min, self.s.fit_range_max)
        hist.SetStats(0)
        hist.SetTitle(";;")
        return hist

    def plot_fit(self, logy, show_extra_info, loc=None, path=None, out_file=None):
        """Draw and save the fit with a pull distribution."""

        self.s.log(f"Plotting RooFit fit with logy={logy}, show_extra_info={show_extra_info}, "
                   f"loc={loc}, path={path}, out_file={out_file}")

        s = self.s
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # binning of the data that were fitted (rebinned if requested), restored on fM (see _impose_binning)
        if isinstance(self.fit_hist, ROOT.TH1):
            self._impose_binning(self.fit_hist)
        n_bins_plot, bin_width, ymax = self._plot_binning()
        x_min, x_max = self.var.getMin(), self.var.getMax()  # range of the frame

        frame = self.var.frame(
            RooFit.Bins(n_bins_plot),
            RooFit.Title(f";M(#pi K#pi) (GeV/#it{{c}}^{{2}});Counts per {bin_width:g} MeV/#it{{c}}^{{2}}")
        )

        keep_alive = []

        template_hists = [
            h for comp in self.model if comp.is_template
            for h in [self._make_template_plot_hist(comp)] if h is not None
        ]
        keep_alive.extend(template_hists)

        if ymax > 0:
            frame.SetMaximum(1.5 * ymax)

        # Legend
        legend = TLegend(0.65, 0.80 - 0.05 * len(self.model), 0.80, 0.85)
        legend.SetBorderSize(0)
        legend.SetFillStyle(0)
        legend.SetTextSize(0.03)

        data_dummy = ROOT.TGraph(1)
        data_dummy.SetMarkerStyle(ROOT.kFullCircle)
        data_dummy.SetMarkerColor(ROOT.kBlack)
        data_dummy.SetMarkerSize(0.6)

        legend.AddEntry(data_dummy, "Data", "pe")
        keep_alive.append(data_dummy)

        # Data
        self.data.plotOn(
            frame,
            RooFit.Range("fit"),
            RooFit.Binning(n_bins_plot),
            RooFit.MarkerStyle(ROOT.kFullCircle),
            RooFit.MarkerSize(0.6),
            RooFit.LineColor(ROOT.kBlack),
            RooFit.DrawOption("PE0"),
            RooFit.Name("data_points")
        )

        # Individual fit components
        for comp in self.model:
            print(f"  {comp.label}")

            info = self._plot_style(comp)

            if comp.is_template:
                dummy = TBox(0, 0, 1, 1)
                dummy.SetFillColor(info["fill_color"])
                dummy.SetFillStyle(info["fill_style"])
                legend.AddEntry(dummy, comp.label, "f")
                keep_alive.append(dummy)
                continue

            args = [
                frame,
                RooFit.Components(comp.label),
                RooFit.Range("fit")
            ]

            if "line_color" in info: args.append(RooFit.LineColor(info["line_color"]))
            if "line_width" in info: args.append(RooFit.LineWidth(info["line_width"]))
            if "line_style" in info: args.append(RooFit.LineStyle(info["line_style"]))
            if "fill_color" in info: args.append(RooFit.FillColor(info["fill_color"]))
            if "fill_style" in info: args.append(RooFit.FillStyle(info["fill_style"]))
            args.extend([
                RooFit.DrawOption(info["draw_option"]),
                RooFit.Name(f"curve_{comp.label}")
            ])

            self.roo_model.plotOn(*args)

            curve = frame.findObject(f"curve_{comp.label}")

            if curve and info["draw_option"] == "F":
                curve.SetFillColor(info["fill_color"])
                curve.SetFillStyle(info["fill_style"])
                curve.SetLineColor(info["line_color"])
                curve.SetLineWidth(info["line_width"])

            if info["draw_option"] == "F":
                dummy = TBox(0, 0, 1, 1)
                dummy.SetFillColor(info["fill_color"])
                dummy.SetFillStyle(info["fill_style"])
                legend.AddEntry(dummy, comp.label, "f")

            else:
                dummy = TLine(0, 0, 1, 1)
                dummy.SetLineColor(info["line_color"])
                dummy.SetLineWidth(info.get("line_width", 2))
                dummy.SetLineStyle(info.get("line_style", 1))
                legend.AddEntry(dummy, comp.label, "l")

            keep_alive.append(dummy)

        # Total fit
        self.roo_model.plotOn(
            frame,
            RooFit.Range("fit"),
            RooFit.LineColor(ROOT.kAzure + 4),
            RooFit.LineWidth(4),
            RooFit.Name("total_fit")
        )

        # Redraw data on top
        self.data.plotOn(
            frame,
            RooFit.Range("fit"),
            RooFit.Binning(n_bins_plot),
            RooFit.MarkerStyle(ROOT.kFullCircle),
            RooFit.MarkerSize(0.6),
            RooFit.LineColor(ROOT.kBlack),
            RooFit.DrawOption("PE0")
        )

        total = TLine(0, 0, 1, 1)
        total.SetLineColor(ROOT.kAzure + 4)
        total.SetLineWidth(4)

        legend.AddEntry(total, "Total fit", "l")
        keep_alive.append(total)

        # Pull distribution
        pull_hist = frame.pullHist("data_points", "total_fit")
        pull_hist.SetStats(0)
        pull_hist.SetMarkerStyle(ROOT.kFullCircle)
        pull_hist.SetMarkerSize(0.6)
        pull_hist.SetMarkerColor(ROOT.kBlack)
        pull_hist.SetLineColor(ROOT.kBlack)
        keep_alive.append(pull_hist)

        # Canvas and pads
        canvas = TCanvas("fit_canvas", "Fit Canvas", 650, 750)

        top_pad = ROOT.TPad("top_pad", "Fit", 0., 0.30, 1., 1.)
        bottom_pad = ROOT.TPad("bottom_pad", "Pull", 0., 0., 1., 0.30)

        top_pad.SetLeftMargin(0.14)
        top_pad.SetRightMargin(0.05)
        top_pad.SetTopMargin(0.10)
        top_pad.SetBottomMargin(0.02)

        bottom_pad.SetLeftMargin(0.14)
        bottom_pad.SetRightMargin(0.05)
        bottom_pad.SetTopMargin(0.03)
        bottom_pad.SetBottomMargin(0.35)

        top_pad.SetTicks(1, 1)
        bottom_pad.SetTicks(1, 1)

        top_pad.Draw()
        bottom_pad.Draw()

        keep_alive.extend([top_pad, bottom_pad])

        # TOP PANEL: Fit
        top_pad.cd()

        if template_hists:

            # The axes of the pad are defined by an empty histogram on the range of the frame (= of the pull panel).
            # They must not come from the first template: it covers its own range, which can be narrower than the fit range
            axis_hist = ROOT.TH1D("axis_hist", "", n_bins_plot, x_min, x_max)
            axis_hist.SetStats(0)
            axis_hist.SetMinimum(0)
            if ymax > 0:
                axis_hist.SetMaximum(1.5 * ymax)

            axis_hist.GetXaxis().SetTitle("")
            axis_hist.GetXaxis().SetLabelSize(0)

            axis_hist.GetYaxis().SetTitle(
                f"Counts per {bin_width:g} MeV/#it{{c}}^{{2}}"
            )
            axis_hist.GetYaxis().SetTitleOffset(1.35)
            axis_hist.GetYaxis().SetTitleSize(0.045)
            axis_hist.GetYaxis().SetLabelSize(0.04)
            axis_hist.GetYaxis().SetMaxDigits(3)

            axis_hist.Draw("AXIS")
            keep_alive.append(axis_hist)

            for hist in template_hists:
                hist.Draw("HIST SAME")

            frame.SetFillStyle(0)
            frame.SetFillColor(0)
            frame.GetXaxis().SetLabelSize(0)
            frame.GetXaxis().SetTitle("")
            frame.Draw("SAME")

        else:
            frame.GetXaxis().SetLabelSize(0)
            frame.GetXaxis().SetTitle("")
            frame.Draw()

        legend.Draw()

        # Fit information
        latex = ROOT.TLatex()
        latex.SetNDC()
        latex.SetTextFont(42)
        latex.SetTextSize(0.045)
        latex.SetTextAlign(22)
        latex.DrawLatex(0.5, 0.94, f"{s.pt_min} < #it{{p}}_{{T}} < {s.pt_max} GeV/#it{{c}}")

        results = self.get_result()

        latex.SetTextAlign(11)
        latex.SetTextSize(0.03)

        latex.DrawLatexNDC(0.70, 0.40, f"#chi^{{2}}/ndf: {results.chi2:.2f} / {getattr(results, 'ndf', -1):.2f}")
        
        # Now, for each signal component, plot its mean, sigma, signal and significance
        y_offset = 0.82
        for comp in self.model.signals():
            print(f"Drawing fit results of comp.label = {comp.label}")
            sgn = results.signals[comp.label]
            latex.DrawLatexNDC(0.17, y_offset, comp.label)
            y_offset -= 0.03
            latex.DrawLatexNDC(0.19, y_offset, f"#mu = {sgn.mean:.4f} #pm {sgn.mean_unc:.4f}")
            y_offset -= 0.03
            latex.DrawLatexNDC(0.19, y_offset, f"#sigma = {sgn.sigma:.4f} #pm {sgn.sigma_unc:.4f}")
            y_offset -= 0.03
            latex.DrawLatexNDC(0.19, y_offset, f"S = {sgn.ry:.2f} #pm {sgn.ry_unc:.2f}")
            y_offset -= 0.03
            latex.DrawLatexNDC(0.19, y_offset, f"Significance = {sgn.signif:.2f} #pm {sgn.signif_unc:.2f}")
            y_offset -= 0.04

        keep_alive.append(latex)

        # BOTTOM PANEL: Pull distribution
        bottom_pad.cd()

        # Split "(Data - Fit) / #sigma_{data}", over two lines to avoid the #sigma_{data} being cut off in the plot
        pull_frame = ROOT.TH1D(
            "pull_frame", ";M(#pi K#pi) (GeV/#it{c}^{2});"
            "#frac{Data - Fit}{#sigma_{data}}",
            n_bins_plot, x_min, x_max
        )
        pull_frame.SetStats(0)
        pull_frame.GetYaxis().CenterTitle(True)
        pull_frame.GetYaxis().SetTitleOffset(0.55)
        pull_frame.SetMinimum(-10)
        pull_frame.SetMaximum(10)

        pull_frame.GetXaxis().SetTitleSize(0.12)
        pull_frame.GetXaxis().SetLabelSize(0.10)
        pull_frame.GetXaxis().SetTitleOffset(1.1)
        pull_frame.GetXaxis().SetLabelOffset(0.02)

        pull_frame.GetYaxis().SetTitleSize(0.10)
        pull_frame.GetYaxis().SetLabelSize(0.09)
        pull_frame.GetYaxis().SetTitleOffset(0.55)
        pull_frame.GetYaxis().SetNdivisions(505)

        pull_frame.Draw("AXIS")

        pull_hist.Draw("P SAME")

        # Reference lines
        line_zero = TLine(x_min, 0, x_max, 0)
        line_plus3 = TLine(x_min, 3, x_max, 3)
        line_minus3 = TLine(x_min, -3, x_max, -3)
        line_zero.SetLineColor(ROOT.kBlack)
        line_zero.SetLineWidth(2)

        for line in (line_plus3, line_minus3):
            line.SetLineColor(ROOT.kGray + 2)
            line.SetLineStyle(2)
            line.SetLineWidth(1)

        line_zero.Draw("SAME")
        line_plus3.Draw("SAME")
        line_minus3.Draw("SAME")

        keep_alive.extend([pull_frame, line_zero, line_plus3, line_minus3])

        # Save canvas
        canvas.cd()
        canvas.Update()
        canvas.SaveAs(path)

        if out_file is not None:
            out_file.cd()
            canvas.Write(f"fit_canvas_{s.fit_name}")

        if s.verbose:
            frame.Print("v")

        s.log(f"Plot saved to {path}")

        canvas.keep_alive = keep_alive
        canvas.template_plot_hists = template_hists

        return canvas

    def plot_mc_prefit(self, logy, show_extra_info, loc=None, path=None, out_file=None):
        """Draw and save MC prefit plots with pull distributions."""

        os.makedirs(path, exist_ok=True)

        keep_alive = []
        for comp in self.model.signals():

            if "mchist" not in comp.backend:
                continue

            self.s.log(f"Plotting MC prefit for {comp.label} ...", "INFO")

            mchist = comp.backend["mchist"]
            pdf = comp.backend["pdf"]

            # Plot configuration: binning of the (rebinned) MC histogram, set on fM
            hist_th1 = comp.backend.get("mchist_th1")
            if isinstance(hist_th1, ROOT.TH1):
                self._impose_binning(hist_th1)
            n_bins_plot, bin_width, _ = self._plot_binning(hist_th1)
            x_min, x_max = self.var.getMin(), self.var.getMax()

            frame = self.var.frame(
                RooFit.Bins(n_bins_plot),
                RooFit.Title(
                    f";M(#pi K#pi) (GeV/#it{{c}}^{{2}});"
                    f"Counts per {bin_width:g} MeV/#it{{c}}^{{2}}"
                )
            )

            # Plot MC PDF
            info = self._plot_style(comp)
            pdf.plotOn(
                frame,
                RooFit.Range(f"mc_fit_{comp.label}"),
                RooFit.Normalization(
                    mchist.sumEntries(),
                    ROOT.RooAbsReal.NumEvent
                ),
                RooFit.FillColor(info["fill_color"]),
                RooFit.FillStyle(info["fill_style"]),
                RooFit.LineColor(info["line_color"]),
                RooFit.LineWidth(info["line_width"]),
                RooFit.DrawOption("F"),
                RooFit.Name("mc_pdf")
            )

            # Plot MC histogram
            mchist.plotOn(
                frame,
                RooFit.MarkerStyle(ROOT.kFullCircle),
                RooFit.MarkerSize(0.6),
                RooFit.MarkerColor(ROOT.kBlack),
                RooFit.LineColor(ROOT.kBlack),
                RooFit.DrawOption("PE0"),
                RooFit.Name("mc_points")
            )

            # Pull distribution
            pull_hist = frame.pullHist("mc_points", "mc_pdf")
            pull_hist.SetStats(0)
            pull_hist.SetMarkerStyle(ROOT.kFullCircle)
            pull_hist.SetMarkerSize(0.6)
            pull_hist.SetMarkerColor(ROOT.kBlack)
            pull_hist.SetLineColor(ROOT.kBlack)

            keep_alive.extend([frame, pull_hist])

            # Legend
            legend = TLegend(0.60, 0.70, 0.80, 0.80)
            legend.SetBorderSize(0)
            legend.SetFillStyle(0)
            legend.SetTextSize(0.035)

            mc_dummy = ROOT.TGraph(1)
            mc_dummy.SetMarkerStyle(ROOT.kFullCircle)
            mc_dummy.SetMarkerColor(ROOT.kBlack)
            mc_dummy.SetMarkerSize(0.6)

            pdf_dummy = TBox(0, 0, 1, 1)
            pdf_dummy.SetFillColor(info["fill_color"])
            pdf_dummy.SetFillStyle(info["fill_style"])
            pdf_dummy.SetLineColor(info["line_color"])

            legend.AddEntry(mc_dummy, f"MC {comp.label}", "pe")
            legend.AddEntry(pdf_dummy, "MC PDF", "f")

            keep_alive.extend([legend, mc_dummy, pdf_dummy])

            # Canvas and pads
            canvas = TCanvas(
                f"mc_prefit_canvas_{comp.label}",
                "MC Prefit Canvas", 650, 750
            )

            top_pad = ROOT.TPad("mc_top_pad", "MC Fit", 0., 0.30, 1., 1.)
            bottom_pad = ROOT.TPad("mc_bottom_pad", "MC Pull", 0., 0., 1., 0.30)

            top_pad.SetLeftMargin(0.14)
            top_pad.SetRightMargin(0.05)
            top_pad.SetTopMargin(0.10)
            top_pad.SetBottomMargin(0.02)

            bottom_pad.SetLeftMargin(0.14)
            bottom_pad.SetRightMargin(0.05)
            bottom_pad.SetTopMargin(0.03)
            bottom_pad.SetBottomMargin(0.35)

            top_pad.SetTicks(1, 1)
            bottom_pad.SetTicks(1, 1)

            top_pad.Draw()
            bottom_pad.Draw()

            keep_alive.extend([top_pad, bottom_pad])

            # TOP PANEL: MC prefit
            top_pad.cd()

            frame.GetXaxis().SetTitle("")
            frame.GetXaxis().SetLabelSize(0)

            frame.GetYaxis().SetTitle(f"Counts per {bin_width:g} MeV/#it{{c}}^{{2}}")
            frame.GetYaxis().SetTitleOffset(1.35)
            frame.GetYaxis().SetTitleSize(0.045)
            frame.GetYaxis().SetLabelSize(0.04)
            frame.GetYaxis().SetMaxDigits(3)

            frame.SetMinimum(0)

            ymax = frame.GetMaximum()
            if ymax > 0:
                frame.SetMaximum(1.5 * ymax)

            if logy:
                top_pad.SetLogy()

            frame.Draw()
            legend.Draw()

            # MC information
            latex = ROOT.TLatex()
            latex.SetNDC()
            latex.SetTextFont(42)
            latex.SetTextAlign(22)
            latex.SetTextSize(0.045)

            latex.DrawLatex(0.5, 0.94, f"{self.s.pt_min} < #it{{p}}_{{T}} < {self.s.pt_max} GeV/#it{{c}}")
            latex.SetTextAlign(11)
            latex.SetTextSize(0.035)

            keep_alive.append(latex)

            # BOTTOM PANEL: Pull distribution
            bottom_pad.cd()

            pull_frame = ROOT.TH1D(
                "mc_pull_frame",
                ";M(#pi K#pi) (GeV/#it{c}^{2});"
                "#frac{MC - PDF}{#sigma_{MC}}",
                n_bins_plot,
                x_min,
                x_max
            )

            pull_frame.SetStats(0)
            pull_frame.GetYaxis().CenterTitle(True)
            pull_frame.GetYaxis().SetTitleOffset(0.55)
            pull_frame.SetMinimum(-10)
            pull_frame.SetMaximum(10)

            pull_frame.GetXaxis().SetTitleSize(0.12)
            pull_frame.GetXaxis().SetLabelSize(0.10)
            pull_frame.GetXaxis().SetTitleOffset(1.1)
            pull_frame.GetXaxis().SetLabelOffset(0.02)

            pull_frame.GetYaxis().SetTitleSize(0.10)
            pull_frame.GetYaxis().SetLabelSize(0.09)
            pull_frame.GetYaxis().SetTitleOffset(0.55)
            pull_frame.GetYaxis().SetNdivisions(505)

            pull_frame.Draw("AXIS")
            pull_hist.Draw("P SAME")

            # Reference lines
            line_zero = TLine(x_min, 0, x_max, 0)
            line_plus3 = TLine(x_min, 3, x_max, 3)
            line_minus3 = TLine(x_min, -3, x_max, -3)

            line_zero.SetLineColor(ROOT.kBlack)
            line_zero.SetLineWidth(2)

            for line in (line_plus3, line_minus3):
                line.SetLineColor(ROOT.kGray + 2)
                line.SetLineStyle(2)
                line.SetLineWidth(1)

            line_zero.Draw("SAME")
            line_plus3.Draw("SAME")
            line_minus3.Draw("SAME")

            keep_alive.extend([pull_frame, line_zero, line_plus3, line_minus3])

            # Save canvas
            canvas.cd()
            canvas.Update()

            output_path = (f"{path}/{comp.label}_mc_prefit_{self.s.pt_label}.pdf")
            canvas.SaveAs(output_path)

            if out_file is not None:
                out_file.cd()
                canvas.Write(f"{comp.label}_mc_prefit")

            self.s.log(f"MC prefit plot saved to {output_path}")

            canvas.keep_alive = keep_alive

            # Avoid ROOT objects being garbage collected
            # while the canvas is still needed.
            if not hasattr(self, "_mc_prefit_canvases"):
                self._mc_prefit_canvases = []

            self._mc_prefit_canvases.append(canvas)

            keep_alive = []
