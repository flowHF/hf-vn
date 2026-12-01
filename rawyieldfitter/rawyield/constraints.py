"""Parameter constraints: the only two ways to constrain a fit, both reduced to ``ParSpec``.

1. MC prefit   Each signal fitted to its MC histogram (``prefit_mc``) is constrained to the prefit
               parameters: fixed (``fix_sgn_to_mc_prefit``) or initialised within a window.
2. Dictionary  ``RawYieldFitter.constrain(label, {...})`` constrains named parameters of ONE component.

Dictionary format, one entry per parameter (names are backend-neutral and case-insensitive: mu, sigma,
alphal, nl, alphar, nr, lambda, c0, c1, ...)::

    {"sigma": 0.012,                                 # a number fixes the parameter
     "alphal": {"fix": 1.4},                         # same, explicit
     "mu": {"init": 1.869, "limits": [1.85, 1.89]},  # starting value (+ optional limits), stays free
     "c1": {"init": 0.}}

Backends only implement ``apply_constraints(specs)``; ``collect_constraints`` builds the list they apply.
"""
from dataclasses import dataclass
from numbers import Real
from typing import Dict, List, Optional, Tuple

from .results import canonical_par_name

# MC-prefit parameters that are never transferred to the data fit
MC_EXCLUDED = ("mu", "sigma", "frac", "yield")
# With 'init' mode the MC value is only a starting point, free within [0.1, 10] x value
MC_WINDOW = (0.1, 10.)

_DICT_KEYS = {"fix", "init", "limits"}


@dataclass(frozen=True)
class ParSpec:
    """Constraint on one parameter of one component."""
    label: str
    name: str                                   # backend-neutral, see results.canonical_par_name
    value: float
    mode: str = "fix"                           # 'fix' (constant) or 'init' (starting value, floating)
    limits: Optional[Tuple[float, float]] = None


def _is_number(x) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool)


def parse_constraints(label: str, constraints: Dict[str, object]) -> List[ParSpec]:
    """Digest a constraint dictionary of a single component into ParSpecs (format in the module doc)."""
    specs = []
    for raw_name, spec in constraints.items():
        name = canonical_par_name(raw_name)
        where = f"constraint on {label}.{raw_name}"
        if _is_number(spec):
            specs.append(ParSpec(label, name, float(spec), "fix"))
            continue
        if not isinstance(spec, dict):
            raise TypeError(f"{where}: expected a number or a dict, got {type(spec).__name__}")
        unknown = set(spec) - _DICT_KEYS
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}, allowed {sorted(_DICT_KEYS)}")
        if "fix" in spec:
            if "init" in spec or "limits" in spec:
                raise ValueError(f"{where}: 'fix' cannot be combined with 'init' or 'limits'")
            if not _is_number(spec["fix"]):
                raise TypeError(f"{where}: 'fix' must be a number")
            specs.append(ParSpec(label, name, float(spec["fix"]), "fix"))
        elif "init" in spec:
            if not _is_number(spec["init"]):
                raise TypeError(f"{where}: 'init' must be a number")
            value, limits = float(spec["init"]), spec.get("limits")
            if limits is not None:
                if len(limits) != 2 or not limits[0] < limits[1]:
                    raise ValueError(f"{where}: 'limits' must be [low, high] with low < high, got {limits}")
                limits = (float(limits[0]), float(limits[1]))
                if not limits[0] <= value <= limits[1]:
                    raise ValueError(f"{where}: 'init' {value} is outside the limits {list(limits)}")
            specs.append(ParSpec(label, name, value, "init", limits))
        else:
            raise ValueError(f"{where}: needs 'fix' or 'init'")
    return specs


def mc_prefit_specs(model, mc_pars: Dict[str, Dict[str, float]], fix: bool) -> List[ParSpec]:
    """Case 1: constraints of every signal from its MC prefit parameters ({label: {par: value}})."""
    specs = []
    for comp in model.signals():
        for raw_name, value in (mc_pars.get(comp.label) or {}).items():
            name = canonical_par_name(raw_name)
            if name in MC_EXCLUDED or not _is_number(value):
                continue
            value = float(value)
            if fix:
                specs.append(ParSpec(comp.label, name, value, "fix"))
            else:
                low, high = sorted((value * MC_WINDOW[0], value * MC_WINDOW[1]))
                specs.append(ParSpec(comp.label, name, value, "init", (low, high) if low < high else None))
    return specs


def collect_constraints(settings, model) -> List[ParSpec]:
    """Everything a backend has to apply before fitting. Explicit constraints override the MC prefit."""
    merged = {(s.label, s.name): s
              for s in mc_prefit_specs(model, settings.mc_pars, settings.fix_sgn_to_mc_prefit)}
    merged.update(settings.constraints)
    return list(merged.values())
