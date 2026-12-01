"""
Sequential per-axis reweighting of MC THnSparses.

Each correction is a weight depending on a single sparse axis. Weights multiply,
so applying them one after another on the sparse is equivalent to applying their
product at once: the final result does not depend on the order, which only
affects how the intermediate h<tag>Pt_after_<step> histograms read.

Public entry point:
    proj_mc(sparses, axes, level, pvContribWeights, sPtWeightsD, sPtWeightsB,
            Bspeciesweights, writeopt, save_centrality=False, write_individual=False)

Usage from proj_thn.py (utils/ is already on sys.path):
    from mc_reweighting import proj_mc
"""
from typing import Callable, Dict, NamedTuple, Sequence, Union

import numpy as np
import ROOT

from utils import logger

OVERFLOW_MODES = ('zero', 'edge', 'one')
PV_CONTRIB_AXIS = 'PvContributors'

# B-hadron species, in the order of the BeautySpeciesWeights list in the config.
B_SPECIES = ('B+', 'B0', 'Bs', 'Lb')

# ROOT bin number of each species on the FlagBHad axis.
B_SPECIES_BINS = {
    'B+': 1,
    'B0': 2,
    'Bs': 3,
    'Lb': 4,
}


class Step(NamedTuple):
    """One correction step.

    weights can be:
      - a TH1 (looked up with FindBin at the sparse-axis bin centres),
      - a callable f(bin_centre)                  (binned=False),
      - a sequence with one weight per axis bin   (binned=True),
      - a dict {ROOT bin number: weight}          (binned=True, unlisted bins -> 0).
    overflow: weight of under/overflow entries of this axis:
      'zero' -> dropped (default), 'edge' -> weight of first/last bin, 'one' -> unweighted.
    """
    name: str
    axis_name: str
    weights: Union[Callable[[float], float], Sequence[float], Dict[int, float], object]
    binned: bool = False
    overflow: str = 'zero'


# Helpers

def _project(sparse, iaxis):
    """Project one axis and detach the histogram from gDirectory."""
    histo = sparse.Projection(iaxis)
    histo.SetDirectory(0)
    return histo


def _to_weight(value, where):
    """Convert a weight to a finite, non-negative float. Returns (weight, clipped)."""
    try:
        value = float(value)
    except (TypeError, ValueError) as err:
        raise TypeError(f'{where}: weight {value!r} is not a number') from err

    if not np.isfinite(value) or value < 0.:
        return 0., True

    return value, False


def _is_histogram(obj):
    return hasattr(obj, 'FindBin') and hasattr(obj, 'GetBinContent') and hasattr(obj, 'GetNbinsX')


def _fill_lut_from_histogram(axis, histo, lut, label):
    """Fill lut[1..N] from a TH1, checking that the binnings are compatible.

    Each sparse-axis bin must fall entirely inside one bin of the weight
    histogram; otherwise the weight at the bin centre is used and a warning
    is issued. Sparse bins outside the weight-histogram range get weight 0.
    """
    n_bins = axis.GetNbins()
    n_bins_histo = histo.GetNbinsX()
    misaligned, outside, n_clipped = [], [], 0

    for i_bin in range(1, n_bins + 1):
        low, up = axis.GetBinLowEdge(i_bin), axis.GetBinUpEdge(i_bin)
        eps = 1e-6 * (up - low)
        i_histo = histo.FindBin(axis.GetBinCenter(i_bin))

        if i_histo == 0 or i_histo == n_bins_histo + 1:
            outside.append(i_bin)
            lut[i_bin] = 0.
            continue

        if histo.FindBin(low + eps) != i_histo or histo.FindBin(up - eps) != i_histo:
            misaligned.append(i_bin)

        lut[i_bin], clipped = _to_weight(histo.GetBinContent(i_histo), f'{label}, bin {i_bin}')
        n_clipped += clipped

    if misaligned:
        logger(f'{label}: {len(misaligned)} axis bin(s) straddle bin edges of weight histogram '
               f'"{histo.GetName()}" (e.g. bins {misaligned[:5]}); using the weight at the bin centre',
               level='WARNING')
    if outside:
        logger(f'{label}: {len(outside)} axis bin(s) outside the range of weight histogram '
               f'"{histo.GetName()}" (e.g. bins {outside[:5]}); weight set to 0',
               level='WARNING')

    return n_clipped


def weights_per_bin(axis, weights, binned=False, overflow='zero', label=''):
    """Build a lookup table of weights indexed by ROOT bin number (0..N+1)."""
    if overflow not in OVERFLOW_MODES:
        raise ValueError(f'{label}: overflow must be one of {OVERFLOW_MODES}, got {overflow!r}')

    n_bins = axis.GetNbins()
    lut = np.zeros(n_bins + 2)
    n_clipped = 0

    if _is_histogram(weights):
        n_clipped = _fill_lut_from_histogram(axis, weights, lut, label)

    elif binned and isinstance(weights, dict):
        for i_bin, raw in weights.items():
            if isinstance(i_bin, bool) or not isinstance(i_bin, (int, np.integer)) \
                    or not 1 <= i_bin <= n_bins:
                raise ValueError(f'{label}: bin {i_bin!r} is not a valid bin of axis '
                                 f'"{axis.GetName()}" (1..{n_bins})')
            lut[i_bin], clipped = _to_weight(raw, f'{label}, bin {i_bin}')
            n_clipped += clipped
        unmapped = [i for i in range(1, n_bins + 1) if i not in weights]
        if unmapped:
            logger(f'{label}: axis bins {unmapped} have no weight assigned and get weight 0',
                   level='INFO')

    elif binned:
        if len(weights) != n_bins:
            raise ValueError(f'{label}: {len(weights)} weights given for axis '
                             f'"{axis.GetName()}" with {n_bins} bins')
        for i_bin in range(1, n_bins + 1):
            lut[i_bin], clipped = _to_weight(weights[i_bin - 1], f'{label}, bin {i_bin}')
            n_clipped += clipped

    else:
        if not callable(weights):
            raise TypeError(f'{label}: binned=False requires a callable or a TH1, '
                            f'got {type(weights).__name__}')
        for i_bin in range(1, n_bins + 1):
            lut[i_bin], clipped = _to_weight(weights(axis.GetBinCenter(i_bin)),
                                             f'{label}, bin {i_bin}')
            n_clipped += clipped

    if n_clipped:
        logger(f'{label}: {n_clipped} bin(s) had negative or non-finite weights, set to 0',
               level='WARNING')

    if overflow == 'edge':
        lut[0], lut[n_bins + 1] = lut[1], lut[n_bins]
    elif overflow == 'one':
        lut[0] = lut[n_bins + 1] = 1.

    return lut


def _copy_axis_ranges(src, dst):
    """Make sure the clone keeps the axis selections (e.g. ScoreBkg/ScoreFD cuts)."""
    for i_axis in range(src.GetNdimensions()):
        axis = src.GetAxis(i_axis)
        if axis.TestBit(ROOT.TAxis.kAxisRange):
            dst.GetAxis(i_axis).SetRange(axis.GetFirst(), axis.GetLast())


# Sparse reweighting

def reweight_sparse(sparse, iaxis, weights, binned=False, overflow='zero', label=''):
    """Multiply every filled bin by a weight depending on one axis.

    Contents are multiplied by w, squared errors by w**2.
    Fractions refer to the full sparse content (axis ranges are ignored here);
    'overflow_frac' and 'zero_weight_frac' can overlap.
    Note: THnSparse.SetBinContent increments the entry counter, so GetEntries()
    is meaningless after reweighting; use integrals.
    """
    if not sparse.GetCalculateErrors():
        raise RuntimeError(f'{label}: Sumw2 must be enabled before reweighting')

    axis = sparse.GetAxis(iaxis)
    lut = weights_per_bin(axis, weights, binned=binned, overflow=overflow, label=label)

    last_bin = axis.GetNbins() + 1
    coords = np.zeros(sparse.GetNdimensions(), dtype=np.int32)
    total = in_overflow = zero_weighted = total_after = 0.

    # Else ROOT understands the first bin with index zero as nullptr
    set_bin_content = sparse.SetBinContent.__overload__('Long64_t,Double_t')

    for i_bin in range(sparse.GetNbins()):
        content = sparse.GetBinContent(i_bin, coords)  # fills coords
        idx = coords[iaxis]
        weight = lut[idx]

        total += content
        total_after += content * weight
        if idx == 0 or idx == last_bin:
            in_overflow += content
        if weight == 0.:
            zero_weighted += content

        set_bin_content(i_bin, content * weight)
        sparse.SetBinError2(i_bin, sparse.GetBinError2(i_bin) * weight**2)

    stats = {
        'integral_before': total,
        'integral_after': total_after,
        'overflow_frac': in_overflow / total if total > 0. else 0.,
        'zero_weight_frac': zero_weighted / total if total > 0. else 0.,
    }

    ratio = total_after / total if total > 0. else float('nan')
    logger(f'[reweight] {label}: integral ratio after/before = {ratio:.4f}, '
           f'under/overflow = {100. * stats["overflow_frac"]:.3f}% (mode: {overflow}), '
           f'zero-weight content = {100. * stats["zero_weight_frac"]:.3f}%',
           level='INFO')

    return stats


# Correction configuration

def _species_bin_weights(Bspeciesweights):
    """Map B-species weights (list in B_SPECIES order, or dict by name) to {FlagBHad bin: weight}."""
    missing_bins = [sp for sp in B_SPECIES if B_SPECIES_BINS.get(sp) is None]
    if missing_bins:
        raise ValueError(f'B_SPECIES_BINS is not filled for {missing_bins}: '
                         f'set the FlagBHad bin number of each species')

    bins = [B_SPECIES_BINS[sp] for sp in B_SPECIES]
    if len(set(bins)) != len(bins):
        raise ValueError(f'B_SPECIES_BINS has duplicated bin numbers: {B_SPECIES_BINS}')

    if isinstance(Bspeciesweights, dict):
        unknown = set(Bspeciesweights) - set(B_SPECIES)
        missing = set(B_SPECIES) - set(Bspeciesweights)
        if unknown or missing:
            raise ValueError(f'B species weights: unknown species {sorted(unknown)}, '
                             f'missing species {sorted(missing)} (expected {B_SPECIES})')
        values = [Bspeciesweights[sp] for sp in B_SPECIES]
    else:
        values = list(Bspeciesweights)
        if len(values) != len(B_SPECIES):
            raise ValueError(f'{len(values)} B species weights given, expected '
                             f'{len(B_SPECIES)} in the order {B_SPECIES}')

    return {B_SPECIES_BINS[sp]: w for sp, w in zip(B_SPECIES, values)}


def build_steps(origin, pvContribWeights=None, sPtWeightsD=None,
                sPtWeightsB=None, Bspeciesweights=None):
    """Define the corrections for Prompt or FD.

    Both origins:
        1. PV contributors
    Prompt:
        2. D-meson pT
    FD:
        2. B-mother pT
        3. B species
    """
    if origin not in ('Prompt', 'FD'):
        raise ValueError(f'origin must be "Prompt" or "FD", got {origin!r}')

    steps = []

    if pvContribWeights is not None:
        steps.append(Step('pvContrib', PV_CONTRIB_AXIS, pvContribWeights))

    if origin == 'Prompt':
        if sPtWeightsD is not None:
            steps.append(Step('ptD', 'Pt', sPtWeightsD))

    else:  # FD
        if sPtWeightsB is not None:
            steps.append(Step('ptB', 'PtBMoth', sPtWeightsB))

        if Bspeciesweights is not None:
            steps.append(Step('Bspecies', 'FlagBHad', _species_bin_weights(Bspeciesweights), binned=True))

    return steps


def _check_steps(steps, ax, tag):
    """A step whose axis is missing is a configuration error."""
    names = [step.name for step in steps]
    if len(names) != len(set(names)):
        raise ValueError(f'{tag}: duplicated correction steps: {names}')

    for step in steps:
        if step.axis_name not in ax:
            raise KeyError(f'{tag}: axis "{step.axis_name}" required by step "{step.name}" '
                           f'is missing. Available axes: {sorted(ax)}')


# Sequential application

def apply_reweights(sparse, ax, steps, tag, writeopt, write_individual=False):
    """Clone the sparse and apply the corrections sequentially.

    Written histograms (in the current directory):
        h<tag>Pt_noweights
        h<tag>Pt_after_<step>   cumulative, all steps up to <step>
        h<tag>Pt_only_<step>    each step alone (write_individual=True)
    The original sparse is never modified. Returns (reweighted clone, stats).
    """
    _check_steps(steps, ax, tag)

    rw = sparse.Clone(f'{sparse.GetName()}_rw')
    _copy_axis_ranges(sparse, rw)
    if not rw.GetCalculateErrors():
        rw.Sumw2()  # unweighted fills: err^2 = content

    _project(rw, ax['Pt']).Write(f'h{tag}Pt_noweights', writeopt)

    stats = {}
    rew_histo_name = f"h{tag}Pt"
    for step in steps:
        # Print all function arguments for debugging
        stats[step.name] = reweight_sparse(rw, ax[step.axis_name], step.weights,
                                           binned=step.binned, overflow=step.overflow,
                                           label=f'{tag}/{step.name}')
        rew_histo_name += f'_{step.name}'
        _project(rw, ax['Pt']).Write(rew_histo_name, writeopt)


    if write_individual and len(steps) > 1:
        for step in steps:
            single = sparse.Clone(f'{sparse.GetName()}_only_{step.name}')
            _copy_axis_ranges(sparse, single)
            if not single.GetCalculateErrors():
                single.Sumw2()
            reweight_sparse(single, ax[step.axis_name], step.weights,
                            binned=step.binned, overflow=step.overflow,
                            label=f'{tag}/only_{step.name}')
            _project(single, ax['Pt']).Write(f'h{tag}Pt_only_{step.name}', writeopt)
          
            del single

    return rw, stats


# MC projections

def proj_mc(sparses, axes_cfg, level, pvContribWeights, sPtWeightsD, sPtWeightsB,
            Bspeciesweights, writeopt, save_centrality=False, write_individual=False):
    """Project MC distributions and apply the sequential corrections to pT.

    sparses          : dict of THnSparse; must contain '<level>Prompt' and '<level>FD'
    axes_cfg         : dict sparse key -> {axis name: axis index}
    level            : 'Reco' or 'Gen'
    pvContribWeights : TH1 / callable / None, applied to prompt and FD
    sPtWeightsD      : D-meson pT weights (callable / TH1 / None), prompt and FD
    sPtWeightsB      : B-mother pT weights (callable / TH1 / None), FD only
    Bspeciesweights  : list in B_SPECIES order or dict by species name / None, FD only
    writeopt         : ROOT write option
    save_centrality  : also write the prompt centrality projection
    write_individual : also write h<tag>Pt_only_<step> (one extra clone per step)

    Written histograms (current directory):
      Reco: hPromptMass, hFDMass, hPromptPt, hFDPt (+ hPromptRecoCent)
      Gen : hPromptGenPt, hFDGenPt (+ hPromptGenCent)
      both: h<origin><level>Pt_noweights, h<origin><level>Pt_after_<step>,
            unweighted h<key>Mass / h<key>Pt for any other sparse key.
    Mass and centrality are projected from the original (unweighted) sparse.
    Returns (hPtPrompt, hPtFD), detached from any file.
    """
    if level not in ('Reco', 'Gen'):
        raise ValueError(f'level must be "Reco" or "Gen", got {level!r}')

    main_keys = (f'{level}Prompt', f'{level}FD')
    for key in main_keys:
        if key not in sparses:
            raise KeyError(f'Sparse "{key}" missing. Available: {sorted(sparses)}')
        if key not in axes_cfg:
            raise KeyError(f'Axis definitions for "{key}" are missing')

    # Build and validate all corrections before writing anything.
    steps = {}
    for origin in ('Prompt', 'FD'):
        key = f'{level}{origin}'
        steps[origin] = build_steps(origin, pvContribWeights=pvContribWeights,
                                    sPtWeightsD=sPtWeightsD, sPtWeightsB=sPtWeightsB,
                                    Bspeciesweights=Bspeciesweights)
        _check_steps(steps[origin], axes_cfg[key], key)

    # Other sparses: unweighted projections.
    for key, sparse in sparses.items():
        if key in main_keys:
            continue
        if key not in axes_cfg:
            raise KeyError(f'Axis definitions for "{key}" are missing')
        if level == 'Reco':
            _project(sparse, axes_cfg[key]['Mass']).Write(f'h{key}Mass', writeopt)
        _project(sparse, axes_cfg[key]['Pt']).Write(f'h{key}Pt', writeopt)

    output = {}
    suffix = 'Gen' if level == 'Gen' else ''

    for origin in ('Prompt', 'FD'):
        key = f'{level}{origin}'
        sparse = sparses[key]
        ax = axes_cfg[key]

        if level == 'Reco':
            _project(sparse, ax['Mass']).Write(f'h{origin}Mass', writeopt)

        if save_centrality and origin == 'Prompt' and 'Cent' in ax:
            _project(sparse, ax['Cent']).Write(f'hPrompt{level}Cent', writeopt)

        rw, _ = apply_reweights(sparse, ax, steps[origin], tag=f'{origin}{level}',
                                writeopt=writeopt, write_individual=write_individual)

        h_pt = _project(rw, ax['Pt'])
        h_pt.SetName(f'h{origin}{suffix}Pt')
        h_pt.Write(h_pt.GetName(), writeopt)
        output[origin] = h_pt

        del rw

    return output['Prompt'], output['FD']
