"""Static particle information (no ROOT dependency)."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Particle:
    name: str
    pdg: int
    sgn_label: str
    x_axis_label: str


_PARTICLES = {
    "Dplus": Particle("Dplus", 411, "DplusToPiKPi",
                      r"$M(\mathrm{\pi^+ K^- \pi^+})\ \mathrm{(GeV/}c^2)$"),
    "D0": Particle("D0", 421, "D0ToKPi",
                   r"$M(\mathrm{K^- \pi^+})\ \mathrm{(GeV/}c^2)$"),
    "Ds": Particle("Ds", 431, "DsToKKPi",
                   r"$M(\mathrm{K^+ K^- \pi^+})\ \mathrm{(GeV/}c^2)$"),
    "Dstar": Particle("Dstar", 413, "DstarD0ToPiKPi",
                      r"$M(\mathrm{K^- \pi^+ \pi^+}) - M(\mathrm{K^- \pi^+})\ \mathrm{(GeV/}c^2)$"),
}
_ALIASES = {"Dzero": "D0"}

# Starting mass used to initialise the signal peak, keyed by particle or signal-channel label
_INIT_MASS = {
    "Dplus": 1.869, "DplusToPiKPi": 1.869,
    "D0": 1.865,
    "Ds": 1.968,
    "Dstar": 2.010, "DstarD0ToPiKPi": 2.010,
}
_DEFAULT_INIT_MASS = 1.869

# PDG-like mass used to centre the 'mu' limits in the flarefly fit
_PDG_MASS = {"Dplus": 1.869, "D0": 1.865, "Ds": 1.968, "Dstar": 2.005}


def get_particle(name: str) -> Particle:
    name = _ALIASES.get(name, name)
    if name not in _PARTICLES:
        raise ValueError(f"Particle {name!r} not recognized, choose among {sorted(_PARTICLES)}")
    return _PARTICLES[name]


def init_mass(name: Optional[str]) -> float:
    """Initial peak position for a particle name or signal label (D+ mass if unknown)."""
    return _INIT_MASS.get(_ALIASES.get(name, name), _DEFAULT_INIT_MASS)


def pdg_mass(name: Optional[str]) -> Optional[float]:
    """Reference mass for the 'mu' limits, None if the particle is not tabulated."""
    return _PDG_MASS.get(_ALIASES.get(name, name))


# PDG codes, keyed like _INIT_MASS (particle name or signal-channel label)
_PDG_ID = {
    "Dplus": 411, "DplusToPiKPi": 411,
    "D0": 421, "D0ToKPi": 421,
    "Ds": 431, "DsToKKPi": 431,
    "Dstar": 413, "DstarD0ToPiKPi": 413,
}


def pdg_id(name: Optional[str]) -> Optional[int]:
    """PDG code of a particle name or signal label, None if not tabulated."""
    return _PDG_ID.get(_ALIASES.get(name, name))
