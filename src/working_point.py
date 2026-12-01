'''
Working point optimization. For each pT bin:
  1. a yaml defines the 2D scan_grid of selections: ScoreBkg in [0, x] and ScoreFD thresholds [y, 1] or slices
  2. for each selection the data mass spectrum is fitted (significance, mean, width, chi2/ndf)
     and the signal efficiency is computed from the MC sparses
  3. the maps are saved in a single ROOT file and in a multipage PDF (one page per pT bin)
The working point maximises signal efficiency x significance. The pT bins are processed in parallel.

Fit strategy, in each pT bin:
  a. the FD-inclusive spectrum (ScoreFD in [0, 1], middle ScoreBkg threshold) has the highest statistics. It is
     fitted with every signal component prefitted to its MC template and its shape parameters fixed to the prefit
  b. all the signal parameters of that fit (the lineshape) are fixed in every fit of the 2D scan, so that only the
     yields, the background and the correlated backgrounds float and low-statistics selections cannot bias the
     significance

python3 optimize_working_point.py config.yml [-w N]

Outputs in <outdir>/working_point_<suffix>/:
    scan_grids/scan_grid_<pt>.yml, working_point.root, working_point_maps.pdf, optimal_working_point.yml
'''

import argparse
import gc
import glob
import io
import os
import sys
from array import array
from multiprocessing import get_context, cpu_count
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # pylint: disable=wrong-import-position
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ROOT
from ROOT import TFile, TH2D

ROOT.gROOT.SetBatch(True)
ROOT.TH1.AddDirectory(False)

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
sys.path.append(f"{script_dir}/../rawyieldfitter")
sys.path.append(f"{script_dir}/../utils")
from utils import logger
from data_model import get_sparse_dict
from raw_yields_utils import _init_worker, _merge_pdfs, _pars_of, _per_bin, _setup_fitter, _signal_labels

EPS = 1e-6
FD_INCLUSIVE = [0.0, 1.0]  # ScoreFD window of the FD-inclusive fit that determines the lineshape
FOM = 'efficiency_times_significance'
SCORE_VARS = {'ScoreBkg': 'fMlScore0', 'ScoreFD': 'fMlScore1'}  # variables used for the correlated bkg templates
# key, ROOT axis title, matplotlib label
QUANTITIES = (
    ('significance', 'Significance (3#sigma)', r'Significance (3$\sigma$)'),
    ('signal_efficiency', 'Signal acceptance #times efficiency', 'Signal acceptance × efficiency'),
    (FOM, 'Efficiency #times significance (3#sigma)', r'Efficiency $\times$ significance (3$\sigma$)'),
    ('chi2_ndf', '#chi^{2}/ndf', r'$\chi^{2}$/ndf'),
    ('mass', 'Mass (GeV/#it{c}^{2})', r'Mass (GeV/$c^{2}$)'),
    ('width', 'Width (GeV/#it{c}^{2})', r'Width (GeV/$c^{2}$)'),
)

# Sparses
def _own(obj):
    '''Python owns (and frees) a new ROOT object that a method returns, whatever the ownership heuristics say'''
    ROOT.SetOwnership(obj, True)
    return obj


def _input_files(input_data):
    '''Input files from a file path, a glob pattern or a list of them'''
    patterns = input_data if isinstance(input_data, list) else [input_data]
    return sorted(path for pattern in patterns for path in glob.glob(pattern))


def get_inputs_sparse(files, dmeson, sparse_cfg, keep=None, pt_range=None):
    '''
        Load a sparse (summed over the input files) and its axes, with the selections of its type
        Args:
            files (list): input ROOT files
            dmeson (str): D meson
            sparse_cfg (dict): sparse configuration with the 'name' and the 'path' in the files
            keep (list or None): names of the only axes that are needed. Each file is projected on them (in this
                order) right after being read, so that the sum over the files never holds the other axes
                (None: the full sparse)
            pt_range (tuple or None): (min, max) pT selection applied before the projection (needs 'Pt' in the axes),
                so that only the pT bin of interest is kept in memory
        Returns:
            tuple: (sparse, axes) with axes the dictionary of the axis indices (of the projected sparse if keep)
    '''
    axes = get_sparse_dict(sparse_cfg['name'], dmeson)
    if keep is not None:
        dims = array('i', [axes[name] for name in keep])
    sparse = None
    for path in files:
        root_file = TFile.Open(path, 'read')
        part = root_file.Get(sparse_cfg['path'])
        if not part:
            root_file.Close()
            raise ValueError(f"Sparse {sparse_cfg['name']} not found in {path} at {sparse_cfg['path']}")
        if keep is not None:
            if pt_range is not None:
                part.GetAxis(axes['Pt']).SetRangeUser(*pt_range)
            part = _own(part.Projection(len(dims), dims, "E" if part.GetCalculateErrors() else ""))
        elif sparse is None:
            part = part.Clone(f"sparse_{sparse_cfg['name']}")  # the original is deleted with the file
        if sparse is None:
            sparse = part
            sparse.SetName(f"sparse_{sparse_cfg['name']}")
        else:
            sparse.Add(part)
        del part
        root_file.Close()

    if keep is not None:
        axes = {name: i for i, name in enumerate(keep)}

    # # TODO: safety checks for Dmeson reflection and secondary peak
    # if dmeson == 'Dzero' and sparse_cfg['name'] != 'FlowSP':
    #     if sparse_cfg['name'] not in DZERO_SELECTIONS:
    #         raise ValueError(f"Unknown sparse type for Dzero {sparse_cfg['name']}")
    #     for axis, first, last in DZERO_SELECTIONS[sparse_cfg['name']]:
    #         sparse.GetAxis(axes[axis]).SetRange(first, last)
    # # Axis selections defining each Dzero sparse type: (axis, first bin, last bin)
    # DZERO_SELECTIONS = {
    #     'RecoPrompt':     [('Origin', 2, 2), ('CandType', 1, 2)],  # prompt signal
    #     'RecoFD':         [('Origin', 3, 3), ('CandType', 1, 2)],  # non-prompt signal
    #     'RecoRefl':       [('CandType', 3, 4)],                    # reflections
    #     'RecoReflPrompt': [('CandType', 3, 4), ('Origin', 2, 2)],
    #     'RecoReflFD':     [('CandType', 3, 4), ('Origin', 3, 3)],
    #     'GenPrompt':      [('Origin', 2, 2)],
    #     'GenFD':          [('Origin', 3, 3)],
    # }
    return sparse, axes


# Grid of selections of each pT bin
def build_scan(axis_cfg, i_pt, axis_edges):
    '''
        Selections to scan on one axis:
        - sequential: thresholds taken among the axis edges [val1, val2]
        - slices: [edges[i], edges[i+1]]
    '''
    strategy = axis_cfg['strategy']

    if strategy == 'slices':
        edges = axis_cfg['edges']
        edges = edges[i_pt] if isinstance(edges[0], list) else edges
        return list(zip(edges[:-1], edges[1:]))

    elif 'sequential' in strategy:
        start, stop = _per_bin(axis_cfg['min'], i_pt), _per_bin(axis_cfg['max'], i_pt)

        if 'upper' in strategy: # scan [lim, stop] with upper lim in [start, stop]
            lim = axis_cfg['lower_limit']
            edges = [[lim, edge] for edge in axis_edges if start <= edge <= stop]
        elif 'lower' in strategy: # scan [start, lim] with lower lim in [start, stop]
            lim = axis_cfg['upper_limit']
            edges = [[edge, lim] for edge in axis_edges if start <= edge <= stop]
        else:
            raise ValueError(f"Please specify direction of sequential scan. Unknown scan strategy '{strategy}'")

        # keep the axis edges within the requested range
        n_steps = _per_bin(axis_cfg['nsteps'], i_pt)
        if n_steps == 'all':
            return edges  # all bin edges, except the first one
        elif n_steps >= len(edges):
            return edges
        else:
            # Select n steps from edges, as much as possible evenly spaced in the range [start, stop]
            step = max(1, len(edges) // n_steps)
            return [edges[i] for i in range(0, len(edges), step)]
    else:
        raise ValueError(f"Unknown scan strategy '{strategy}'")


def format_scores(vals):
    '''Labels of the scan values, with the number of decimals needed to tell them apart'''
    span = min((b - a) for a, b in zip(sorted(vals), sorted(vals)[1:])) if len(vals) > 1 else (vals[0] if vals else 1.0)
    dec = max(0, min(4, -int(np.floor(np.log10(span)))))
    return [f"{v:.{dec}f}" for v in vals]


def make_scan_grid(scan_cfg, i_pt, pt_min, pt_max, edges):
    '''
        Dictionary defining the 2D scan_grid of selections of one pT bin: ScoreBkg in [0, x] (first scan variable)
        and ScoreFD in [y, 1] or in a slice (second scan variable)
    '''
    bkg_score_var, fd_score_var = list(scan_cfg.keys())
    bkg_vals = build_scan(scan_cfg[bkg_score_var], i_pt, edges[bkg_score_var])
    fd_vals = build_scan(scan_cfg[fd_score_var], i_pt, edges[fd_score_var])
    print(f"\n\bkg_vals: {bkg_vals}")
    print(f"\n\nfd_vals: {fd_vals}\n\n")
    return {
        'pt_min': pt_min, 
        'pt_max': pt_max,
        'bkg_score': {
            'axis': bkg_score_var,
            'label': bkg_score_var,
            'intervals': bkg_vals,
            'ticks': [f"{upp:g}" for _, upp in bkg_vals]
        },
        'fd_score': {
            'axis': fd_score_var,
            'label': f"{fd_score_var}",
            'intervals': fd_vals,
            'ticks': [f"{upp:g}" for _, upp in fd_vals]
        },
        'selections': [
            {
                'i_x': i_x,
                'i_y': i_y,
                'cuts': {
                    bkg_score_var: bkg_window, fd_score_var: fd_window
                }
            }
            for i_x, bkg_window in enumerate(bkg_vals) for i_y, fd_window in enumerate(fd_vals)
        ],
    }


def extract_scan_ingredients(cfg, out_dir):
    '''
        Create a dictionary including, for all pt bins, the input files, the sparses, the fit configuration
        (same keys as the ingredients of get_raw_yields) and the yaml file with the scan_grid of selections
    '''
    cfg_ry, cfg_wp = cfg['raw_yields'], cfg['working_point']
    data_files, mc_files = _input_files(cfg_wp['input_data']), _input_files(cfg_wp['input_mc'])
    if not data_files or not mc_files:
        raise FileNotFoundError(f"No input files found for {cfg_wp['input_data']} or {cfg_wp['input_mc']}")

    # Binning of the scanned axes, from the data sparse
    sparse, axes = get_inputs_sparse(data_files[:1], cfg['Dmeson'], cfg_wp['sparses']['data'])
    edges = {var: [sparse.GetAxis(axes[var]).GetBinLowEdge(i) for i in range(1, sparse.GetAxis(axes[var]).GetNbins() + 1)] + 
                  [sparse.GetAxis(axes[var]).GetBinUpEdge(sparse.GetAxis(axes[var]).GetNbins())]
                  for var in cfg_wp['scan']}

    # Config keys that can be a list with one entry per pt bin or a single value (None if missing)
    per_bin_keys = ['BkgFunc', 'SgnFunc', 'MassFitRanges', 'InclSecPeak', 'SgnFuncSecPeak', 'SgnFuncSecPeakLabel', 'Rebin']

    ingredients = {}
    for i_pt, (pt_min, pt_max) in enumerate(zip(cfg['ptbins'][:-1], cfg['ptbins'][1:])):
        pt_str = f"pt_{int(pt_min*100)}_{int(pt_max*100)}"
        os.makedirs(f"{out_dir}/{pt_str}", exist_ok=True)

        # Grid of selections of the pt bin
        scan_file = f"{out_dir}/{pt_str}/scan.yml"
        with open(scan_file, 'w') as f:
            yaml.safe_dump(make_scan_grid(cfg_wp['scan'], i_pt, pt_min, pt_max, edges), f, sort_keys=False)

        # Only a subset of the data statistics is used
        n_jobs = _per_bin(cfg_wp.get('n_jobs'), i_pt)
        ing = {'PtMin': pt_min, 'PtMax': pt_max, 'Dmeson': cfg['Dmeson'], 'scan_file': scan_file,
               'sparses': cfg_wp['sparses'], 'data_files': data_files[:n_jobs] if n_jobs else data_files,
               'mc_files': mc_files}

        # Fit functions, range, second peak, rebin
        for key in per_bin_keys:
            ing[key] = _per_bin(cfg_ry.get(key), i_pt)
        ing['SgnFuncLabel'] = cfg_ry.get('SgnFuncLabel')  # None -> default label of the fitter for this particle

        # Correlated background templates (also used for the MC prefit)
        ing['corr_bkgs'] = cfg.get('corr_bkgs', None)
        ing['CorrBkgsDir'] = ing['corr_bkgs'].get('input_dir', f"{cfg['outdir']}/corrbkgs/")
        ing['mc_hist'] = f"{ing['CorrBkgsDir']}/templs_{pt_str}.root"

        ing['minimizer'] = cfg_wp.get('minimizer', 'flarefly')  # default

        ingredients[pt_str] = ing

        print(f"Ingredients for {pt_str}: {ing}")

    return ingredients


# Fits and efficiencies of one pT bin
def _measured(value, error):
    return {'value': float(value), 'error': float(error)}


def _efficiency(n_reco, n_gen):
    '''Binomial efficiency and uncertainty'''
    if n_gen <= 0:
        return _measured(0.0, 0.0)
    eff = n_reco / n_gen
    return _measured(eff, np.sqrt(max(eff * (1.0 - eff), 0.0) / n_gen))


def _rss_gb():
    '''Resident memory of this process in GB (nan if not available)'''
    try:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1e9
    except (OSError, ValueError):
        return float('nan')


def _release():
    '''Free what a finished fit leaves behind: reference cycles, matplotlib figures, zfit/TensorFlow graph caches'''
    plt.close('all')
    gc.collect()
    try:
        import zfit  # pylint: disable=import-outside-toplevel
        zfit.run.clear_graph_cache()
    except Exception:  # pylint: disable=broad-except
        pass


def _mass_projection(sparse, axes, cuts):
    '''Mass histogram of a sparse after the selections {axis: (low, high)}'''
    for axis, (low, high) in cuts.items():
        sparse.GetAxis(axes[axis]).SetRangeUser(low, high)
    return _own(sparse.Projection(axes['Mass']))


def _fit_point(pt_str, ing, h_mass, tag, cuts, fit_name, lineshape=None, out_dir=None):
    '''
        Fit of the mass histogram of one selection: significance, mean, width, chi2/ndf (None when the fit failed)
        Args:
            lineshape (FitResult or None):
                None: FD-inclusive fit. Every signal is prefitted to its MC template and its shape parameters
                      are fixed to the prefit values (mean and sigma float)
                FitResult of the FD-inclusive fit: all the parameters of every signal are fixed to it
        Returns:
            tuple: (fitter, results dictionary); the fitter is None if it could not be set up
    '''
    # selection string, for the correlated bkg templates
    sel_string = " && ".join(f"{SCORE_VARS[axis]} >= {low} && {SCORE_VARS[axis]} < {high}"
                             for axis, (low, high) in cuts.items())
    sel_string += f" && fM >= {ing['MassFitRanges'][0]} && fM <= {ing['MassFitRanges'][1]}"
    fitter = None
    try:
        # The MC prefit is done here, only in the FD-inclusive fit; no parameters from previous fits go through the ingredients
        fitter = _setup_fitter(pt_str, {**ing, 'FitHist': h_mass, 'SelString': sel_string, 'FitName': fit_name})
        if lineshape is None:
            if not fitter.get_mc_pars():
                fitter.prefit_mc(ing['mc_hist'])
                fitter.plot_mc_prefit(False, True, path=out_dir)
            if not fitter.get_mc_pars():
                logger(f"    No MC prefit available for {tag}: the signal shape is not constrained", "WARNING")
            fitter.set_fix_sgn_to_mc_prefit(True)
        else:
            fitter.fix_pars_from_result(lineshape, labels=list(lineshape.signals))
        valid, converged = fitter.fit()
        fit_info, sgn_pars, sgn_uncs, _, _ = fitter.get_fit_info()
        label = _signal_labels(fit_info)[0]
        info, pars, uncs = fit_info[label], _pars_of(label, sgn_pars), _pars_of(label, sgn_uncs)

    except Exception as e:  # pylint: disable=broad-except
        logger(f"    Fit failed for {tag}: {e}", "WARNING")
        return fitter, {'significance': None, 'mass': None, 'width': None, 'chi2_ndf': None, 'valid': False, 'converged': False}

    chi2 = fit_info['chi2_over_ndf']
    return fitter, {'significance': _measured(info['signif'], info['signif_unc']) if info['signif'] > 0 else None,
                    'mass': _measured(pars['mu'], uncs['mu']), 'width': _measured(pars['sigma'], uncs['sigma']),
                    'chi2_ndf': float(chi2) if np.isfinite(chi2) and chi2 > 0 else None,
                    'valid': bool(valid), 'converged': bool(converged)}


def _quantity_value(quantity, part):
    '''Value or uncertainty of a quantity. Scalars have no uncertainty, so that part is zero. None if missing'''
    if quantity is None:
        return None
    value = quantity[part] if isinstance(quantity, dict) else (0.0 if part == 'error' else quantity)
    return float(value) if value is not None and np.isfinite(value) else None


def _optimal_points(points, key):
    '''Points that maximise this quantity. A flat maximum is kept whole'''
    best, chosen = None, []
    for point in points:
        value = _quantity_value(point[key], 'value')
        if value is None:
            continue
        if best is not None and np.isclose(value, best, rtol=1e-9, atol=0.0):
            chosen.append(point)
        elif best is None or value > best:
            best, chosen = value, [point]
    return sorted(chosen, key=lambda point: (point['i_x'], point['i_y']))


def _cut_text(scan_grid, point):
    return f"{scan_grid['bkg_score']['label']} = {scan_grid['bkg_score']['ticks'][point['i_x']]}, {scan_grid['fd_score']['label']} = {scan_grid['fd_score']['ticks'][point['i_y']]}"


def _make_page(scan_grid, points):
    '''Page with the maps of all the quantities for one pT bin, as PDF bytes'''
    nx, ny = len(scan_grid['bkg_score']['ticks']), len(scan_grid['fd_score']['ticks'])
    optima = _optimal_points(points, FOM)
    fig, axs = plt.subplots(2, 3, figsize=(20, 11))
    for ax, (key, _, label) in zip(axs.flat, QUANTITIES):
        z = np.full((ny, nx), np.nan)
        for point in points:
            value = _quantity_value(point[key], 'value')
            if value is not None:
                z[point['i_y'], point['i_x']] = value

        if np.isfinite(z).any():
            im = ax.imshow(np.ma.masked_invalid(z), origin="lower", aspect="auto", cmap="coolwarm")
            fig.colorbar(im, ax=ax)
            if nx * ny <= 80:
                for i_y, i_x in np.argwhere(np.isfinite(z)):
                    ax.text(i_x, i_y, f"{z[i_y, i_x]:.3g}", ha="center", va="center", color="white", fontsize=6)
            if key == FOM and optima:
                ax.plot([p['i_x'] for p in optima], [p['i_y'] for p in optima], linestyle="none", marker="*",
                        markersize=14, color="black", markeredgecolor="white", zorder=3)
        else:
            ax.text(0.5, 0.5, "no result", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(label)
        ax.set_xticks(range(nx), scan_grid['bkg_score']['ticks'], rotation=90, fontsize=6)
        ax.set_yticks(range(ny), scan_grid['fd_score']['ticks'], fontsize=7)
        ax.set_xlabel(scan_grid['bkg_score']['label'])
        ax.set_ylabel(scan_grid['fd_score']['label'])

    title = f"{scan_grid['pt_min']:g}–{scan_grid['pt_max']:g} GeV/c"
    if optima:
        title += " — optimal cuts: " + "; ".join(_cut_text(scan_grid, point) for point in optima)
    fig.suptitle(title)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format='pdf', bbox_inches="tight")
    plt.close(fig)
    return buffer.getvalue()


def process_pt_bin(cfg, pt_str, ing):
    '''Fit and signal efficiency for each selection of the scan_grid of the pt bin (None if the lineshape fit fails)'''
    logger(f"Processing {pt_str}", "INFO")
    with open(ing['scan_file'], 'r') as f:
        scan = yaml.safe_load(f)
    pt_range, mass_range = (ing['PtMin'], ing['PtMax']), tuple(ing['MassFitRanges'])

    # Data and MC (reconstructed and generated signal): only the pT bin of this task and the needed axes are kept in memory
    scan_axes = [scan['bkg_score']['axis'], scan['fd_score']['axis']]
    keep = {'data': ['Mass', 'Pt'] + scan_axes, 'reco': ['Mass', 'Pt'] + scan_axes, 'gen': ['Pt']}
    sparses = {name: get_inputs_sparse(ing['data_files' if name == 'data' else 'mc_files'], ing['Dmeson'],
                                       ing['sparses'][name], keep=keep[name], pt_range=pt_range)
               for name in ('data', 'reco', 'gen')}
    print(f"sparses: {sparses}")
    (data, data_axes), (reco, reco_axes), (gen, gen_axes) = sparses['data'], sparses['reco'], sparses['gen']

    # Apply pt selection to all sparses
    logger(f"Selecting {pt_str} GeV/c in the sparses, initial entries: {data.GetEntries():.0f}, {reco.GetEntries():.0f}, {gen.GetEntries():.0f}", "INFO")
    data.GetAxis(data_axes['Pt']).SetRangeUser(pt_range[0], pt_range[1])
    reco.GetAxis(reco_axes['Pt']).SetRangeUser(pt_range[0], pt_range[1])
    gen.GetAxis(gen_axes['Pt']).SetRangeUser(pt_range[0], pt_range[1])
    logger(f"Selected {pt_str} GeV/c in the sparses, remaining entries: {data.Projection(0).GetEntries():.0f}, {reco.Projection(0).GetEntries():.0f}, {gen.Projection(0).GetEntries():.0f}", "INFO")

    n_gen = gen.Projection(0).Integral()    
    logger(f"[{pt_str}] {len(scan['selections'])} selections, generated MC candidates: {n_gen:.0f}", "INFO")

    # Step 1: FD-inclusive spectrum (highest statistics) at the middle ScoreBkg threshold. Signals prefitted to MC, shapes fixed
    mid_bkg = scan['bkg_score']['intervals'][(len(scan['bkg_score']['intervals']) // 2) - 1]
    incl_cuts = {scan['bkg_score']['axis']: mid_bkg, scan['fd_score']['axis']: FD_INCLUSIVE}
    logger(f"[{pt_str}] Fitting the FD-inclusive selection to get the signal lineshape: {incl_cuts}", "INFO")
    h_mass_incl = _mass_projection(data, data_axes, incl_cuts)
    fitter, incl_results = _fit_point(pt_str, ing, h_mass_incl, "FD-inclusive selection", incl_cuts,
                                      f"{cfg['Dmeson']}_{pt_str}_bkg_{mid_bkg}_fd_inclusive", out_dir=f"{cfg['outdir']}/working_point_{cfg['suffix']}/{pt_str}/")
    if incl_results['mass'] is None:
        logger(f"[{pt_str}] FD-inclusive fit failed: no lineshape for the scan, skipping the pT bin", "ERROR")
        return None
    if not (incl_results['valid'] and incl_results['converged']):
        logger(f"[{pt_str}] FD-inclusive fit not valid or not converged: the lineshape of the scan may be unreliable", "WARNING")

    # Step 2: the lineshape of this fit (all the signal parameters) is fixed in every fit of the scan
    lineshape = fitter.get_result()
    logger(f"[{pt_str}] Lineshape fixed in the scan: {lineshape.get_pars(labels=list(lineshape.signals))}", "INFO")
    # Save MC prefit and FD-inclusive fit plots
    fitter.plot_fit(False, True, path=f"{cfg['outdir']}/working_point_{cfg['suffix']}/{pt_str}/inclusive_fit.pdf")
    del fitter, h_mass_incl
    _release()

    points = []
    for i_sel, sel in enumerate(scan['selections']):
        cuts = {axis: tuple(window) for axis, window in sel['cuts'].items()}
        tag = ", ".join(f"{axis} [{low:g}, {high:g}]" for axis, (low, high) in cuts.items())

        # Apply BDT selections
        for axis, (low, high) in cuts.items():
            logger(f"    [{pt_str}] {tag}: applying cut on axis {axis} with limits [{low:g}, {high:g}] to data and reco sparses ... ", "INFO")
            data.GetAxis(data_axes[axis]).SetRangeUser(low, high)
            reco.GetAxis(reco_axes[axis]).SetRangeUser(low, high)

        h_mass_data = _own(data.Projection(data_axes['Mass']))
        n_data = h_mass_data.Integral()
        h_mass_reco = _own(reco.Projection(reco_axes['Mass']))
        h_mass_reco.SetName(f"hMass_{pt_str}_{sel['i_x']}_{sel['i_y']}")
        n_reco = h_mass_reco.Integral()
        logger(f"    [{pt_str}] {tag}: Data entries after BDT selection = {n_data:.0f}", "INFO")
        logger(f"    [{pt_str}] {tag}: MC reco entries after BDT selection = {n_reco:.0f}", "INFO")

        fit_name = f"{cfg['Dmeson']}_{pt_str}_bkg_{sel['cuts']['ScoreBkg'][0]}_{sel['cuts']['ScoreBkg'][1]}_fd_{sel['cuts']['ScoreFD'][0]}_{sel['cuts']['ScoreFD'][1]}"

        print(f"fit_name: {fit_name}")
        fit_fitter, fit_results = _fit_point(pt_str, ing, h_mass_data, tag, cuts, fit_name, lineshape)
        del fit_fitter, h_mass_data, h_mass_reco
        _release()

        point = {'i_x': sel['i_x'], 'i_y': sel['i_y'], 'cuts': sel['cuts'],
                 'data_entries': n_data, 'reco_entries': n_reco, 'gen_entries': n_gen,
                 'signal_efficiency': _efficiency(n_reco, n_gen),
                 **fit_results}
        signif = point['significance']
        point[FOM] = point['signal_efficiency']['value'] * signif['value'] if signif else None
        points.append(point)
        logger(f"    [{pt_str}] {tag}: signif={signif['value'] if signif else -1:.2f} "
               f"eff={point['signal_efficiency']['value']:.4f} fom={point[FOM] or 0:.4f} chi2={point['chi2_ndf']} "
               f"[{_rss_gb():.1f} GB]", "INFO")

    return {'pt_str': pt_str, 'scan': scan, 'points': points, 'page': _make_page(scan, points)}


# Outputs
def _hist2d(name, z_title, scan_grid, points, key, part):
    nx, ny = len(scan_grid['bkg_score']['ticks']), len(scan_grid['fd_score']['ticks'])
    hist = TH2D(name, f";{scan_grid['bkg_score']['label']};{scan_grid['fd_score']['label']};{z_title}", nx, 0, nx, ny, 0, ny)
    for i_bin, label in enumerate(scan_grid['bkg_score']['ticks'], start=1):
        hist.GetXaxis().SetBinLabel(i_bin, label)
    for i_bin, label in enumerate(scan_grid['fd_score']['ticks'], start=1):
        hist.GetYaxis().SetBinLabel(i_bin, label)
    for point in points:
        value = _quantity_value(point[key], part)
        if value is not None:
            hist.SetBinContent(point['i_x'] + 1, point['i_y'] + 1, value)
    return hist


def write_root(path, results):
    '''Maps of all the quantities and of their uncertainties, for each pT bin'''
    out_file = TFile.Open(path, "recreate")
    for i_pt, res in results:
        for key, title, _ in QUANTITIES:
            _hist2d(f"h{key}_pt{i_pt}", title, res['scan'], res['points'], key, 'value').Write()
            _hist2d(f"h{key}_error_pt{i_pt}", f"{title} uncertainty", res['scan'], res['points'], key, 'error').Write()
    out_file.Close()


def write_optimal_working_point(path, results):
    '''Cuts that maximise efficiency x significance in each pT bin'''
    optimal = []
    for _, res in results:
        scan_grid = res['scan']
        optimal.append({'pt_min': scan_grid['pt_min'], 'pt_max': scan_grid['pt_max'],
                        'cuts': [{'cuts': p['cuts'], 'signal_efficiency': p['signal_efficiency'],
                                  'significance': p['significance'], FOM: p[FOM]}
                                 for p in _optimal_points(res['points'], FOM)]})
        for point in _optimal_points(res['points'], FOM):
            logger(f"Optimal {scan_grid['pt_min']:g}-{scan_grid['pt_max']:g} GeV/c: {_cut_text(scan_grid, point)}, "
                   f"efficiency × significance {point[FOM]:.4f}", "INFO")
        if not optimal[-1]['cuts']:
            logger(f"No optimal working point for {scan_grid['pt_min']:g}-{scan_grid['pt_max']:g} GeV/c", "WARNING")
    with open(path, 'w') as f:
        yaml.safe_dump(optimal, f, sort_keys=False)


# Driver
def optimize_working_point(cfg_file, workers):
    with open(cfg_file, 'r') as f:
        cfg = yaml.safe_load(f)

    out_dir = f"{cfg['outdir']}/working_point_{cfg['suffix']}"
    os.makedirs(out_dir, exist_ok=True)
    ingredients = extract_scan_ingredients(cfg, out_dir)

    # Scans, in parallel over the pt bins (the output order follows the pt bins)
    jobs = [(cfg, pt_str, ing) for pt_str, ing in ingredients.items()]
    n_workers = max(1, min(workers, len(jobs)))
    tf_threads = max(1, cpu_count() // n_workers)
    if n_workers == 1:
        _init_worker(tf_threads)
        outputs = [process_pt_bin(*job) for job in jobs]
    else:
        # spawn: TensorFlow/zfit and ROOT are not fork-safe
        # maxtasksperchild=1: a fresh process for each pt bin, so ROOT/TensorFlow memory is returned to the system
        with get_context('spawn').Pool(n_workers, initializer=_init_worker, initargs=(tf_threads,),
                                       maxtasksperchild=1) as pool:
            outputs = pool.starmap(process_pt_bin, jobs, chunksize=1)

    results = [(i_pt, out) for i_pt, out in enumerate(outputs) if out is not None]  # pt bin index, output
    if not results:
        raise RuntimeError("The scan failed for all the pt bins")

    write_root(f"{out_dir}/working_point.root", results)
    _merge_pdfs([res['page'] for _, res in results], f"{out_dir}/working_point_maps.pdf")
    write_optimal_working_point(f"{out_dir}/optimal_working_point.yml", results)
    logger(f"Done. Results saved in {out_dir}", "INFO")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scan BDT scores and map efficiency x significance")
    parser.add_argument("config_file", help="path to the yml configuration file")
    parser.add_argument("-w", "--workers", type=int, default=1, help="parallel pt-bin workers")
    args = parser.parse_args()
    optimize_working_point(args.config_file, args.workers)
