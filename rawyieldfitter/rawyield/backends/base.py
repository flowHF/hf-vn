"""Interface every fitting backend implements."""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from ..constraints import ParSpec
from ..model import FitComponent, FitModel
from ..results import FitResult
from ..settings import FitSettings


class FitBackend(ABC):
    name = "base"

    def __init__(self, settings: FitSettings, model: FitModel):
        self.s = settings
        self.model = model

    # --- data ---------------------------------------------------------------------
    @abstractmethod
    def set_data_hist(self, hist): ...

    @abstractmethod
    def set_data_df(self, df, var_name: str = "fM"): ...

    @abstractmethod
    def set_data_tree(self, tree, var_name: str): ...

    @property
    @abstractmethod
    def is_unbinned(self) -> bool:
        """True when the data (and hence the correlated templates) are unbinned."""

    @abstractmethod
    def get_data(self): ...

    def on_fit_range_changed(self):
        """Hook called when the fit range is (re)defined."""

    # --- life cycle ---------------------------------------------------------------
    @abstractmethod
    def setup(self): ...

    @abstractmethod
    def fit(self):
        """Apply the constraints, run the fit, return (valid/status, converged/covQual)."""

    @abstractmethod
    def reset(self): ...

    @abstractmethod
    def get_result(self) -> FitResult: ...

    # --- constraints --------------------------------------------------------------
    @abstractmethod
    def apply_constraints(self, specs: List[ParSpec]):
        """Apply ParSpecs to the components they name. Raises KeyError on an unknown label or parameter."""

    # --- MC prefit ----------------------------------------------------------------
    @abstractmethod
    def prefit_signal(self, comp: FitComponent, hist_mc) -> Dict[str, float]:
        """Fit the signal to its MC histogram; store and return {neutral parameter name: value}."""

    @abstractmethod
    def plot_mc_prefit(self, logy, show_extra_info, loc=None, path=None, out_file=None): ...

    def plot_mc_prefit_raw_residuals(self, path):
        self.s.log("Raw residuals of the MC prefit not implemented for this backend", "WARNING")

    def plot_mc_prefit_std_residuals(self, path):
        self.s.log("Std residuals of the MC prefit not implemented for this backend", "WARNING")

    # --- plotting -----------------------------------------------------------------
    @abstractmethod
    def plot_fit(self, logy, show_extra_info, loc=None, path=None, out_file=None): ...

    def plot_raw_residuals(self, path):
        raise NotImplementedError(f"Raw residuals not available with the {self.name} backend")

    def plot_std_residuals(self, path):
        raise NotImplementedError(f"Std residuals not available with the {self.name} backend")

    # --- extras -------------------------------------------------------------------
    def get_sweights(self, label: str):
        raise NotImplementedError(f"sWeights not available with the {self.name} backend")

    @abstractmethod
    def get_bkg_yield(self, mass_min: float, mass_max: float): ...

    @property
    def fitter(self) -> Optional[object]:
        """The underlying fitter object, when the backend has one."""
        return None
