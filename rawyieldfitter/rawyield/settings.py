"""Mutable fit settings shared between the facade and the backends."""
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .constraints import ParSpec
from .particles import Particle


@dataclass
class FitSettings:
    fit_name: str
    particle: Particle
    pt_min: float
    pt_max: float
    verbose: bool = True
    fit_range_min: Optional[float] = None
    fit_range_max: Optional[float] = None
    rebin: Optional[int] = None
    # Constraint case 1: signal parameters from the MC prefit, {signal label: {parameter: value}}.
    # fix_sgn_to_mc_prefit: True fixes them, False only uses them as starting values.
    mc_pars: dict = field(default_factory=dict)
    # Summary of the MC prefit of each signal, {label: {'params', 'params_unc', 'ry', 'ry_unc', 'chi2_over_ndf', 'hist'}}
    mc_info: dict = field(default_factory=dict)
    fix_sgn_to_mc_prefit: bool = False
    templates_type: str = "raw"  # 'raw', 'smear', 'shift', 'smear_shift'
    # Constraint case 2: explicit constraints, (label, parameter) -> ParSpec
    constraints: Dict[Tuple[str, str], ParSpec] = field(default_factory=dict)

    @property
    def pt_label(self) -> str:
        return f"pt_{int(self.pt_min * 100)}_{int(self.pt_max * 100)}"

    @property
    def fit_range(self):
        return self.fit_range_min, self.fit_range_max

    def log(self, msg: str, level: str = "INFO"):
        """Logger that respects the verbosity flag."""
        if self.verbose:
            from . import _env
            _env.logger(msg, level)
