"""Backend-independent fit results (no ROOT dependency)."""
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, Optional

# Backend-neutral parameter names are the lower-case flarefly ones: mu, sigma, alphal, nl, alphar, nr,
# lambda, c0, c1, ..., frac. Legacy config names are accepted and mapped.
_PAR_ALIASES = {"mean": "mu", "alpha1": "alphal", "alpha2": "alphar", "n1": "nl", "n2": "nr", "tau1": "taul", "tau2": "taur"}


def canonical_par_name(name: str) -> str:
    name = name.lower()
    return _PAR_ALIASES.get(name, name)


@dataclass
class SignalResult:
    ry: float = -1.
    ry_unc: float = -1.
    ry_bin_counting: float = -1.
    ry_bin_counting_unc: float = -1.
    signif: float = -1.
    signif_unc: float = -1.
    s_over_b: float = -1.
    s_over_b_unc: float = -1.
    mean: float = -1.
    mean_unc: float = -1.
    sigma: float = -1.
    sigma_unc: float = -1.

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class FitResult:
    chi2: float = -1.
    ndf: int = -1
    chi2_over_ndf: float = -1.
    valid: Optional[bool] = None            # flarefly: valid / RooFit: minimizer status
    converged: Optional[bool] = None        # flarefly: converged / RooFit: covariance quality
    signals: Dict[str, SignalResult] = field(default_factory=dict)
    signal_pars: Dict[str, float] = field(default_factory=dict)
    signal_pars_uncs: Dict[str, float] = field(default_factory=dict)
    bkg_pars: Dict[str, float] = field(default_factory=dict)
    bkg_pars_uncs: Dict[str, float] = field(default_factory=dict)
    # Per-component parameters with backend-neutral names: {label: {par_name: value}}
    params: Dict[str, Dict[str, float]] = field(default_factory=dict)
    params_unc: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def get_pars(self, labels: Optional[Iterable[str]] = None, pars: Optional[Iterable[str]] = None,
                 exclude: Iterable[str] = ("frac",)) -> Dict[str, Dict[str, float]]:
        """Select fitted parameters as {label: {par_name: value}}, ready to be fixed in another fit.

        labels:  keep only these components (default all)
        pars:    keep only these parameter names (default all)
        exclude: parameter names to drop (fractions are dropped by default)
        """
        labels = None if labels is None else set(labels)
        pars = None if pars is None else {canonical_par_name(p) for p in pars}
        exclude = {canonical_par_name(p) for p in exclude}
        out = {}
        for label, values in self.params.items():
            if labels is not None and label not in labels:
                continue
            sel = {k: v for k, v in values.items() if k not in exclude and (pars is None or k in pars)}
            if sel:
                out[label] = sel
        return out

    def fit_info(self) -> dict:
        """Legacy nested dict: {'chi2', 'chi2_over_ndf', <signal label>: {...}}."""
        info = {"chi2": self.chi2, "chi2_over_ndf": self.chi2_over_ndf}
        for label, sgn in self.signals.items():
            info[label] = sgn.as_dict()
        return info

    def as_legacy_tuple(self):
        return (self.fit_info(), self.signal_pars, self.signal_pars_uncs,
                self.bkg_pars, self.bkg_pars_uncs)
