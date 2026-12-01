"""Backend-independent description of the fit model (no ROOT dependency).

A ``FitModel`` is an ordered collection of ``FitComponent`` objects, each one a
signal or background, described either by a parametric function or by a template.
Backends translate this description into their own objects.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .particles import init_mass, pdg_mass
from .particles import pdg_id as _pdg_id

KNOWN_FUNCS = ("kGaus", "kDoubleCBAsymm", "kGausExpTails", "kExpo", "kLin", "kPol2", "kPol3")

# Keys of the old dict-based fit_model, kept so legacy scripts keep working
_LEGACY_KEYS = {"type": "kind", "data": "template"}


@dataclass
class FitComponent:
    label: str
    kind: str                               # 'sgn' or 'bkg'
    func: Optional[str] = None              # one of KNOWN_FUNCS, None for templates
    idx: int = 0                            # index inside its kind, as seen by the backend
    order: int = 0                          # insertion order inside its kind (stable, used for styling)
    particle: Optional[str] = None          # signals: particle this peak belongs to
    init_mass: float = 1.869                # signals: starting peak position
    pdg_mass: Optional[float] = None        # signals: centre of the 'mu' limits (flarefly)
    pdg_id: Optional[int] = None            # signals: PDG code, used by the MC prefit
    mc_hist: Any = None                     # signals: optional MC histogram for the MC prefit
    template: Any = None                    # histogram / dataframe for templated components
    frac: Optional[float] = None            # template fraction from simulation
    anchor_mode: Optional[str] = None       # 'fix', 'init' or 'free'
    anchor: Optional[str] = None            # label of the component the fraction refers to
    cocktail_pos: int = 0                   # position in the correlated-bkg cocktail
    backend: Dict[str, Any] = field(default_factory=dict, repr=False)  # backend-owned objects

    @property
    def is_template(self) -> bool:
        return self.template is not None

    @property
    def is_signal(self) -> bool:
        return self.kind == "sgn"

    # --- legacy dict-style access -------------------------------------------------
    def __getitem__(self, key):
        attr = _LEGACY_KEYS.get(key, key)
        if hasattr(self, attr) and not isinstance(getattr(type(self), attr, None), property):
            return getattr(self, attr)
        if attr in self.backend:
            return self.backend[attr]
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


class FitModel:
    def __init__(self):
        self.components: Dict[str, FitComponent] = {}
        self.sgn_templ_name: Optional[str] = None   # signal channel the template fractions refer to
        self.sgn_templ_frac: Optional[float] = None
        self._counters = {"sgn": 0, "bkg": 0}

    # --- building -----------------------------------------------------------------
    def _register(self, comp: FitComponent):
        if comp.label in self.components:
            raise ValueError(f"A fit component labelled {comp.label!r} already exists")
        comp.order = self._counters[comp.kind]
        comp.idx = comp.order
        self._counters[comp.kind] += 1
        self.components[comp.label] = comp
        return comp

    def add_signal(self, func: str, label: str, particle: Optional[str] = None,
                   mc_hist: Any = None) -> FitComponent:
        """Add a signal peak. All signals are equivalent: each one has a function, a label, a particle
        (defaults to the one tabulated for the label, if any) and optionally an MC histogram."""
        if func not in KNOWN_FUNCS:
            raise ValueError(f"Function {func!r} not recognized, choose among {KNOWN_FUNCS}")
        key = particle or label        # particle tables are also keyed by signal label
        comp = FitComponent(label=label, kind="sgn", func=func, particle=particle,
                            init_mass=init_mass(key), pdg_mass=pdg_mass(key), pdg_id=_pdg_id(key),
                            mc_hist=mc_hist)
        return self._register(comp)

    def add_background(self, func: str, label: str) -> FitComponent:
        if func not in KNOWN_FUNCS:
            raise ValueError(f"Function {func!r} not recognized, choose among {KNOWN_FUNCS}")
        return self._register(FitComponent(label=label, kind="bkg", func=func, init_mass=0.0))

    def add_template(self, label: str, template, frac: float, anchor_mode: Optional[str] = None,
                     anchor: Optional[str] = None, cocktail_pos: int = 0) -> FitComponent:
        if anchor_mode not in ("fix", "init", "free"):
            raise ValueError(f"anchor_mode must be 'fix', 'init', or 'free', got {anchor_mode!r}")
        comp = FitComponent(label=label, kind="bkg", template=template, frac=frac,
                            anchor_mode=anchor_mode, anchor=anchor, cocktail_pos=cocktail_pos)
        return self._register(comp)

    def remove(self, label: str) -> FitComponent:
        """Drop a component. Call before ``setup()``: backends are built from the model."""
        comp = self.components.pop(label)
        self.finalize()
        return comp

    def clear(self):
        self.components = {}
        self.sgn_templ_name = None
        self.sgn_templ_frac = None
        self._counters = {"sgn": 0, "bkg": 0}

    # --- querying -----------------------------------------------------------------
    def __iter__(self):
        return iter(self.components.values())

    def __len__(self):
        return len(self.components)

    def __getitem__(self, label) -> FitComponent:
        return self.components[label]

    def __contains__(self, label):
        return label in self.components

    def signals(self) -> List[FitComponent]:
        return sorted((c for c in self if c.is_signal), key=lambda c: c.idx)

    def backgrounds(self) -> List[FitComponent]:
        return sorted((c for c in self if not c.is_signal), key=lambda c: c.idx)

    def templates(self) -> List[FitComponent]:
        return [c for c in self.backgrounds() if c.is_template]

    def comb_bkg(self) -> FitComponent:
        """The (last) parametric background."""
        funcs = [c for c in self.backgrounds() if not c.is_template]
        if not funcs:
            raise RuntimeError("No parametric (combinatorial) background in the model")
        return funcs[-1]

    @property
    def n_sgn(self) -> int:
        return sum(1 for c in self if c.is_signal)

    @property
    def n_bkg(self) -> int:
        return sum(1 for c in self if not c.is_signal)

    def anchor_fraction(self, anchor: str) -> float:
        if anchor == self.sgn_templ_name:
            return self.sgn_templ_frac
        return self.components[anchor].frac

    # --- finalisation -------------------------------------------------------------
    def finalize(self):
        """Assign the final indices: signals in insertion order; backgrounds with templates
        first (insertion order) and the parametric background(s) last."""
        sig = sorted((c for c in self if c.is_signal), key=lambda c: c.order)
        bkg = sorted((c for c in self if not c.is_signal), key=lambda c: c.order)
        ordered_bkg = [c for c in bkg if c.is_template] + [c for c in bkg if not c.is_template]
        for i, comp in enumerate(sig):
            comp.idx = i
        for i, comp in enumerate(ordered_bkg):
            comp.idx = i
