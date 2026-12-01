'''
Raw-yield extraction from the mass spectra stored in the projection files.

Two modes (exclusive):
  --central   one selection ("cutset_central"), all the pT intervals
  --cutvar    cut variation: ~30 cutsets, each with a projection file storing the mass histograms of all the pT bins

Each pT bin is fitted by one worker, which goes through the cutsets IN ORDER:
  - the first cutset (the central one, or '00' in cut variation) is the reference: every signal component is
    prefitted to its MC template and its shape parameters are fixed to the prefit values
  - in cut variation, all the other cutsets fix ALL the signal parameters to the results of the reference fit,
    so that low-statistics selections cannot destabilise the signal shape
If the reference fit of a pT bin fails, the other cutsets of that pT bin cannot be anchored and are not fitted.

python3 get_raw_yields.py config.yml --central|--cutvar [-w N]

Inputs (from the config, <yields> = <outdir>/yields_<suffix>):
    central:  <yields>/cutset_central.yml                    + <yields>/proj_central.root
    cutvar:   <yields>/cut_variation/cutsets/cutset_<tag>.yml + <yields>/cut_variation/projs/proj_<tag>.root
Outputs (same folder as the cutset files with 'cutset' -> 'raw_yield', 'cutsets' -> 'raw_yields'):
    per cutset:   raw_yield_<tag>.root, raw_yield_<tag>.yml
    PDFs, one multipage file for each of fits, fit_residuals, mc_prefit, mc_prefit_residuals:
        central:  raw_yield_central_<plot>.pdf          one page per pT bin
        cutvar:   raw_yield_<pt bin>_<plot>.pdf         one page per cutset, in fit order, for each pT bin
              (the MC prefit plots are made by the reference fit only, so they have a single page per pT bin)
'''

import argparse
import array
import io
import os
import sys
import tempfile
from multiprocessing import get_context, cpu_count
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # pylint: disable=wrong-import-position
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ROOT
from ROOT import TFile, TH1, TH1D
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
sys.path.append(f"{script_dir}/../rawyieldfitter")
sys.path.append(f"{script_dir}/../utils")
from utils import logger
ROOT.gROOT.SetBatch(True)
from raw_yields_utils import _init_worker, _merge_pdfs, _pars_of, _per_bin, _setup_fitter, _signal_labels

COMB_BKG = "Comb. bkg"
PDF_NAMES = ('fits', 'fit_residuals', 'mc_prefit', 'mc_prefit_residuals')
CENTRAL_TAG = 'central'
REFERENCE_TAG = '00'  # cut variation: the cutset whose fit gives the signal lineshape of all the others
LOC = ["lower left", "upper left"]

# Small helpers
def _plain(obj):
    '''Convert numpy scalars and containers to plain python objects (picklable, yaml friendly)'''
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, str):
        return obj
    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)


def _fig(plot_output):
    '''Figure from the output of a flarefly plot function, which can be fig or (fig, axs) depending on the version'''
    return plot_output[0] if isinstance(plot_output, tuple) else plot_output


def _write_labelled_hist(name, entries):
    '''Write in the current ROOT directory a histogram with one labelled bin per (label, value, uncertainty)'''
    hist = TH1D(name, name, len(entries), 0, len(entries))
    for i_bin, (label, val, unc) in enumerate(entries, start=1):
        hist.GetXaxis().SetBinLabel(i_bin, label)
        hist.SetBinContent(i_bin, float(val))
        hist.SetBinError(i_bin, float(unc))
    hist.Write()


def _mc_info_plain(mc_info):
    '''MC prefit summary of each signal (parameters, yield, chi2) as plain python objects, so that it can be sent back by
       a worker, with the MC mass histogram as arrays of bin edges, contents and errors'''
    out = {}
    for label, info in mc_info.items():
        hist = info.get('hist')
        out[label] = _plain({key: val for key, val in info.items() if key != 'hist'})
        if isinstance(hist, TH1):
            n_bins = hist.GetNbinsX()
            out[label]['hist'] = {
                'name': hist.GetName(),
                'edges': [hist.GetBinLowEdge(i) for i in range(1, n_bins + 1)] + [hist.GetBinLowEdge(n_bins) + hist.GetBinWidth(n_bins)],
                'contents': [hist.GetBinContent(i) for i in range(1, n_bins + 1)],
                'errors': [hist.GetBinError(i) for i in range(1, n_bins + 1)]}
    return out


def _plot_bytes(make_plot, path, title):
    '''
        PDF bytes of one plot: the matplotlib figure returned by flarefly, or the file saved at path by RooFit.
        None (and a warning) if the plot is not available, so that one missing plot does not drop the others
    '''
    try:
        fig = _fig(make_plot())
        if hasattr(fig, 'savefig'):
            fig.suptitle(title, fontsize=10)
            buffer = io.BytesIO()
            fig.savefig(buffer, format='pdf', dpi=300, bbox_inches="tight")
            plt.close(fig)
            return buffer.getvalue()
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return f.read()
    except Exception as e:  # pylint: disable=broad-except
        logger(f"Could not make the plot {os.path.basename(path)}: {e}", "ERROR")
    return None


def _make_mc_pdfs(fitter):
    '''
        MC prefit plots as lists of PDF bytes (one entry per page). To be called right after the MC prefit and before the fit
        to data: RooFit uses the same pdf for MC and data, so its parameters are updated by the fit
    '''
    pdfs = {'mc_prefit': [], 'mc_prefit_residuals': []}
    with tempfile.TemporaryDirectory() as tmp_dir:  # the fitter plot functions need a path, one file per signal
        mc_dir = f"{tmp_dir}/mc"
        try:
            fitter.plot_mc_prefit(False, True, loc=LOC, path=mc_dir)
            fitter.plot_mc_prefit_raw_residuals(path=f"{mc_dir}/mc_prefit_residuals.pdf")
            for file_name in sorted(os.listdir(mc_dir)):
                with open(f"{mc_dir}/{file_name}", 'rb') as f:
                    pdfs['mc_prefit_residuals' if 'residuals' in file_name else 'mc_prefit'].append(f.read())
        except Exception as e:  # pylint: disable=broad-except
            logger(f"Could not make the MC prefit plots: {e}", "ERROR")
    return pdfs


def _make_pdfs(fitter, title):
    '''Plots of one fit as lists of PDF bytes (one entry per page), to be merged in multipage PDFs'''
    pdfs = {name: [] for name in PDF_NAMES}
    with tempfile.TemporaryDirectory() as tmp_dir:  # the fitter plot functions need a path
        fit_path, res_path = f"{tmp_dir}/fit.pdf", f"{tmp_dir}/fit_residuals.pdf"
        for name, path, make_plot in (('fits', fit_path, lambda: fitter.plot_fit(False, True, loc=LOC, path=fit_path)),
                                      ('fit_residuals', res_path, lambda: fitter.plot_raw_residuals(res_path))):
            page = _plot_bytes(make_plot, path, title)
            if page is not None:
                pdfs[name].append(page)
    return pdfs


# Fits of one pT bin
def _fit_cutset(pt_str, ing, tag, cutset, lineshape):
    '''
        Fit of one cutset of a pT bin
        Args:
            lineshape (FitResult or None):
                None: reference fit. Every signal is prefitted to its MC template and its shape parameters
                      are fixed to the prefit values (mean and sigma float)
                FitResult of the reference fit: all the parameters of every signal are fixed to it
        Returns:
            tuple: (fitter, results dictionary, MC prefit plots as PDF bytes (empty for non-reference fits))
    '''
    is_reference = lineshape is None
    fitter = _setup_fitter(pt_str, {**ing, 'FitHist': cutset['FitHist'], 'SelString': cutset['SelString'],
                                    'FitName': f"{ing['Dmeson']}_{pt_str}_{tag}"})
    mc_pdfs = {}
    # Parameters, set explicitly here
    if is_reference:
        print(f"[{pt_str}] Prefitting the signals to their MC templates: {ing['MCTemplFile']}")
        if not fitter.get_mc_pars():
            fitter.prefit_mc(ing['MCTemplFile'])
        if not fitter.get_mc_pars():
            logger(f"    [{pt_str}] No MC prefit available for cutset {tag}: the signal shape is not constrained", "WARNING")
        mc_pdfs = _make_mc_pdfs(fitter)  # before the fit to data, which updates the parameters of the shared pdf
        fitter.set_fix_sgn_to_mc_prefit(True)
    else:
        print(f"[{pt_str}] Fixing the signal parameters to the reference fit: {lineshape}")
        fitter.fix_pars_from_result(lineshape, labels=list(lineshape.signals))

    valid, converged = fitter.fit()
    fit_info, sgn_pars, sgn_uncs, bkg_pars, bkg_uncs = fitter.get_fit_info()
    results = _plain({'cutset': tag, 'pt_min': ing['PtMin'], 'pt_max': ing['PtMax'], 'valid': valid,
                      'converged': converged, 'fit_info': fit_info, 'signal_pars': sgn_pars,
                      'signal_pars_uncs': sgn_uncs, 'bkg_pars': bkg_pars, 'bkg_pars_uncs': bkg_uncs})
    return fitter, results, mc_pdfs


def process_pt_bin(pt_str, ing):
    '''
        Fit of the mass histograms of one pT bin, going through its cutsets in order: the first one is the reference,
        anchored to the MC prefit; the others (cut variation) fix all the signal parameters to the reference fit.
        Returns, for each cutset, the fit results (None if the fit failed) and the plots (as PDF bytes).
    '''
    logger(f"Fitting {pt_str}", "INFO")
    base_ing = {key: val for key, val in ing.items() if key != 'cutsets'}
    title = f"{ing['PtMin']} < $p_{{T}}$ < {ing['PtMax']} GeV/$c$"

    out = {}
    lineshape = None  # FitResult of the reference fit
    mc_info = None  # summary of the MC prefit of the reference fit
    for i_cutset, (tag, cutset) in enumerate(ing['cutsets'].items()):
        is_reference = i_cutset == 0
        if not is_reference and lineshape is None:
            logger(f"[{pt_str}] Cutset {tag} not fitted: the reference fit failed, no signal lineshape", "ERROR")
            out[tag] = {'results': None, 'pdfs': {}, 'mc': mc_info}
            continue

        logger(f"[{pt_str}] Fitting cutset {tag}{' (reference)' if is_reference else ''}: {cutset['SelString']}", "INFO")
        try:
            fitter, results, mc_pdfs = _fit_cutset(pt_str, base_ing, tag, cutset, None if is_reference else lineshape)
        except Exception as e:  # pylint: disable=broad-except
            logger(f"[{pt_str}] Fit failed for cutset {tag}: {e}", "ERROR")
            out[tag] = {'results': None, 'pdfs': {}, 'mc': mc_info}
            continue

        if is_reference:
            lineshape = fitter.get_result()
            mc_info = _mc_info_plain(fitter.get_mc_info())
            if not (results['valid'] and results['converged']):
                logger(f"[{pt_str}] Reference fit not valid or not converged: the lineshape of the other cutsets may be unreliable", "WARNING")
            logger(f"[{pt_str}] Lineshape fixed in the other cutsets: {lineshape.get_pars(labels=list(lineshape.signals))}", "INFO")

        try:
            pdfs = {**_make_pdfs(fitter, f"{title} - cutset {tag}"), **mc_pdfs}
        except Exception as e:  # pylint: disable=broad-except
            logger(f"[{pt_str}] Could not make the plots of cutset {tag}: {e}", "ERROR")
            pdfs = {}

        signal_labels = _signal_labels(results['fit_info'])

        if signal_labels:
            signal_infos = {label: results['fit_info'].get(label, None) for label in signal_labels}
            if signal_infos is not None:
                signal_info = signal_infos[signal_labels[0]]
            else:
                signal_info = {'ry': -1, 'ry_unc': -1, 'signif': -1, 'sigma': -1}
        else:
            signal_info = {'ry': -1, 'ry_unc': -1, 'signif': -1, 'sigma': -1}

        logger(f"[{pt_str}] {tag}: valid={results['valid']} converged={results['converged']} ry={signal_info['ry']:.1f}+-{signal_info['ry_unc']:.1f} "
               f"signif={signal_info['signif']:.2f} sigma={signal_info['sigma']:.4f} "
               f"chi2/ndf={results['fit_info']['chi2_over_ndf']:.2f}", "INFO")
        out[tag] = {'results': results, 'pdfs': pdfs, 'mc': mc_info}

    return {'pt_str': pt_str, 'cutsets': out}


# Outputs
def _save_root(out_file_name, ptbins, hists, fit_results, mc_infos=None):
    '''
        ROOT file of one cutset with the summary histograms vs pt (raw yield, mean, sigma, chi2/ndf), the same for the MC
        used for the prefit (names ending with MC) and their differences (mean and sigma of data minus MC) and, for each
        pt bin, a directory with the mass histograms of data and MC, the signal and background parameters and the raw yields
        Args:
            hists (dict): pt_str -> mass histogram of this cutset
            fit_results (dict): pt_str -> fit results of this cutset (None for failed fits)
            mc_infos (dict): pt_str -> MC prefit summary of each signal (None if not available)
    '''
    mc_infos = mc_infos or {}
    titles = {
        'hRawYields': 'Raw yield', 'hMean': 'Mean (GeV/#it{c}^{2})', 'hSigma': 'Sigma (GeV/#it{c}^{2})', 'hChi2OverNdf': '#chi^{2}/ndf',
        'hRawYieldsMC': 'Raw yield', 'hMeanMC': 'Mean (GeV/#it{c}^{2})', 'hSigmaMC': 'Sigma (GeV/#it{c}^{2})', 'hChi2OverNdfMC': '#chi^{2}/ndf',
        'hMeanDataMinusMC': '#mu_{data} #minus #mu_{MC} (GeV/#it{c}^{2})',
        'hSigmaDataMinusMC': '#sigma_{data} #minus #sigma_{MC} (GeV/#it{c}^{2})',
        'hSmearingFactorsDataMC': '#sqrt{#sigma_{data}^2 - #sigma_{MC}^2} (GeV/#it{c}^{2})'
    }
    edges = array.array('d', ptbins)
    summary = {}
    out_file = TFile.Open(out_file_name, "recreate")

    for i_pt, (pt_str, res) in enumerate(fit_results.items(), start=1):
        if res is None:  # failed fit
            continue
        out_file.mkdir(pt_str).cd()
        hists[pt_str].Clone('hMassData').Write()
        fit_info = res['fit_info']

        for i_sgn, label in enumerate(_signal_labels(fit_info)):
            pars, uncs = _pars_of(label, res['signal_pars']), _pars_of(label, res['signal_pars_uncs'])
            integral = (fit_info[label]['ry'], fit_info[label]['ry_unc'])
            mean, sigma = (pars['mu'], uncs['mu']), (pars['sigma'], uncs['sigma'])

            entries = [('integral', *integral), ('mean', *mean), ('sigma', *sigma)]
            entries += [(par, val, uncs[par]) for par, val in pars.items() if par not in ('mu', 'sigma', 'frac')]
            _write_labelled_hist('hist_signal_func' if i_sgn == 0 else f'hist_signal_func_{label}', entries)

            # values of this signal vs pt: data, MC used for the prefit and data - MC
            values = {'hRawYields': integral, 'hMean': mean, 'hSigma': sigma}
            if i_sgn == 0:
                values['hChi2OverNdf'] = (fit_info['chi2_over_ndf'], 0.)
            mc = (mc_infos.get(pt_str) or {}).get(label)
            if mc is not None:
                mc_mean, mc_sigma = (mc['params']['mu'], mc['params_unc']['mu']), (mc['params']['sigma'], mc['params_unc']['sigma'])
                values.update({'hRawYieldsMC': (mc['ry'], mc['ry_unc']), 'hMeanMC': mc_mean, 'hSigmaMC': mc_sigma,
                               'hChi2OverNdfMC': (mc['chi2_over_ndf'], 0.)})
                for name, (val, unc), (mc_val, mc_unc) in (('hMeanDataMinusMC', mean, mc_mean), ('hSigmaDataMinusMC', sigma, mc_sigma)):
                    values[name] = (val - mc_val, float(np.hypot(unc, mc_unc)))  # data and MC are independent
                # smearing to apply to the MC to match the data width: sqrt(sigma_data^2 - sigma_MC^2), 0 if the data are narrower
                smearing = np.sqrt(max(sigma[0]**2 - mc_sigma[0]**2, 0.))
                smearing_unc = np.sqrt((sigma[0] * sigma[1])**2 + (mc_sigma[0] * mc_sigma[1])**2) / smearing if smearing > 0 else 0.
                values['hSmearingFactorsDataMC'] = (float(smearing), float(smearing_unc))

                mc_entries = [('integral', mc['ry'], mc['ry_unc']), ('mean', *mc_mean), ('sigma', *mc_sigma)]
                mc_entries += [(par, val, mc['params_unc'][par]) for par, val in mc['params'].items() if par not in ('mu', 'sigma', 'frac')]
                _write_labelled_hist('hist_signal_func_MC' if i_sgn == 0 else f'hist_signal_func_MC_{label}', mc_entries)
                if 'hist' in mc:  # mass distribution of the MC
                    hist_mc = TH1D('hMassMC' if i_sgn == 0 else f'hMassMC_{label}', mc['hist']['name'],
                                   len(mc['hist']['contents']), array.array('d', mc['hist']['edges']))
                    for i_bin, (content, error) in enumerate(zip(mc['hist']['contents'], mc['hist']['errors']), start=1):
                        hist_mc.SetBinContent(i_bin, content)
                        hist_mc.SetBinError(i_bin, error)
                    hist_mc.Write()

            for name, (val, unc) in values.items():  # summary vs pt
                hist_name = name if i_sgn == 0 else f"{name}_{label}"
                if hist_name not in summary:
                    summary[hist_name] = TH1D(hist_name, f";#it{{p}}_{{T}} (GeV/#it{{c}});{titles[name]}",
                                              len(ptbins) - 1, edges)
                    summary[hist_name].SetDirectory(out_file)
                summary[hist_name].SetBinContent(i_pt, val)
                summary[hist_name].SetBinError(i_pt, unc)

        pars, uncs = _pars_of(COMB_BKG, res['bkg_pars']), _pars_of(COMB_BKG, res['bkg_pars_uncs'])
        _write_labelled_hist('hist_bkg_func', [(par, val, uncs[par]) for par, val in pars.items()])
        _write_labelled_hist('hist_raw_yields', [(label, fit_info[label]['ry'], fit_info[label]['ry_unc'])
                                                 for label in _signal_labels(fit_info)])

    out_file.cd()
    for hist in summary.values():
        hist.Write()
    out_file.Close()


# Ingredients and driver
def _cutset_files(yields_dir, do_central):
    '''Cutset configuration files in fit order: the central one, or the cut variation ones with the reference first'''
    if do_central:
        return [f"{yields_dir}/cutset_central.yml"]
    cutsets_dir = f"{yields_dir}/cut_variation/cutsets"
    files = sorted(f"{cutsets_dir}/{f}" for f in os.listdir(cutsets_dir) if f.endswith('.yml'))
    reference = f"{cutsets_dir}/cutset_{REFERENCE_TAG}.yml"
    if reference not in files:
        raise FileNotFoundError(f"Reference cutset {reference} not found: the other cutsets are anchored to it")
    return [reference] + [f for f in files if f != reference]


def _output_base(cutset_file):
    '''Output path without extension: cutsets/cutset_<tag>.yml -> raw_yields/raw_yield_<tag>'''
    folder, name = os.path.split(cutset_file)
    return os.path.join(folder.replace('cutsets', 'raw_yields'), name[:-len('.yml')].replace('cutset', 'raw_yield', 1))


def extract_fit_ingredients(cfg, do_central):
    '''
        Create a dictionary including, for all pt bins, every detail of the fit configuration and,
        in the order they are fitted, the cutsets with their mass histogram and selection
    '''
    cfg_ry = cfg['raw_yields']
    pt_bins = list(zip(cfg["ptbins"][:-1], cfg["ptbins"][1:]))
    yields_dir = f"{cfg['outdir']}/yields_{cfg['suffix']}"
    cutset_files = _cutset_files(yields_dir, do_central)

    # Config keys that can be a list with one entry per pt bin or a single value (None if missing)
    per_bin_keys = ['BkgFunc', 'SgnFunc', 'SgnFuncLabel', 'InclSecPeak', 'SgnFuncSecPeak', 'SgnFuncSecPeakLabel', 'MassFitRanges', 'Rebin']

    fit_ingredients = {}
    for i_pt_bin, (pt_min, pt_max) in enumerate(pt_bins):
        pt_str = f"pt_{int(pt_min*100)}_{int(pt_max*100)}"
        ing = {'PtMin': pt_min, 'PtMax': pt_max, 'Dmeson': cfg['Dmeson'],
               'minimizer': cfg_ry.get('minimizer', 'flarefly')}  # default to flarefly

        # Fit functions, range, second peak, rebin
        for key in per_bin_keys:
            ing[key] = _per_bin(cfg_ry.get(key), i_pt_bin)

        # Correlated background templates (also used for the MC prefit), selected with the cutset
        ing['corr_bkgs'] = cfg.get('corr_bkgs', None)
        ing['CorrBkgsDir'] = cfg.get('corr_bkgs', {}).get('input_dir', f"{cfg['outdir']}/corrbkgs/")
        ing['MCTemplFile'] = f"{ing['CorrBkgsDir']}/templs_{pt_str}.root"
        ing['Outdir'] = f"{cfg['outdir']}/"

        ing['cutsets'] = {}  # filled below, in fit order
        fit_ingredients[pt_str] = ing

    # One projection file per cutset, with the mass histograms of all the pt bins
    for cutset_file in cutset_files:
        tag = os.path.basename(cutset_file).replace('.yml', '').replace('cutset_', '')
        with open(cutset_file, 'r') as cfg_file:
            cutset_cfg = yaml.safe_load(cfg_file)
        bkg, fd = cutset_cfg['ScoreBkg'], cutset_cfg['ScoreFD']

        proj_file = TFile.Open(cutset_file.replace('.yml', '.root').replace('cutset', 'proj'), 'r')
        try:
            for i_pt_bin, (pt_str, ing) in enumerate(fit_ingredients.items()):
                hist = proj_file.Get(f"{pt_str}/hMassData")
                if not isinstance(hist, TH1):
                    logger(f"Could not get histogram for pt bin {pt_str} of cutset {tag} from file, check the input file ... ", "ERROR")
                    raise ValueError(f"Could not get histogram for pt bin {pt_str} of cutset {tag} from file, check the input file ... ")
                hist.SetDirectory(0)

                # Selections for correlated backgrounds
                sel_string = (f"fMlScore0 >= {bkg['min'][i_pt_bin]} && fMlScore0 < {bkg['max'][i_pt_bin]} && "
                              f"fMlScore1 >= {fd['min'][i_pt_bin]} && fMlScore1 < {fd['max'][i_pt_bin]} && "
                              f"fM >= {ing['MassFitRanges'][0]} && fM <= {ing['MassFitRanges'][1]}")
                ing['cutsets'][tag] = {'Tag': tag, 'FitHist': hist, 'SelString': sel_string,
                                       'Output': _output_base(cutset_file)}
        finally:
            proj_file.Close()

    return fit_ingredients


def _write_pdfs(outputs, cutsets, central):
    '''
        Multipage PDFs of the fits
            central: one PDF per plot type with a page per pT bin
            cut variation: one PDF per plot type and pT bin with a page per cutset, in fit order
        A failed fit has no page; the title of each page tells the pT bin and the cutset
    '''
    ref_tag = next(iter(cutsets))  # the reference cutset is the first one
    for name in PDF_NAMES:
        if name.startswith('mc_prefit'):  # MC prefit: reference cutset only, all pT bins in one PDF
            pages = [page for out in outputs for page in out['cutsets'][ref_tag]['pdfs'].get(name, [])]
            if pages:
                out_base = cutsets[ref_tag]['Output']  # same naming as the other PDFs of the reference cutset
                os.makedirs(os.path.dirname(out_base), exist_ok=True)
                _merge_pdfs(pages, f"{out_base}_{name}.pdf")
            continue
        if central:
            for tag, cutset in cutsets.items():
                pages = [page for out in outputs for page in out['cutsets'][tag]['pdfs'].get(name, [])]
                if pages:
                    _merge_pdfs(pages, f"{cutset['Output']}_{name}.pdf")
        else:
            out_dir = os.path.dirname(next(iter(cutsets.values()))['Output'])
            os.makedirs(out_dir, exist_ok=True)
            for out in outputs:
                pages = [page for tag in cutsets for page in out['cutsets'][tag]['pdfs'].get(name, [])]
                if pages:
                    _merge_pdfs(pages, f"{out_dir}/raw_yield_{out['pt_str']}_{name}.pdf")


def fit_mass(cfg, fit_ingredients, n_workers=1, central=False):
    # Fits, in parallel over the pt bins (the output order follows the pt bins)
    jobs = list(fit_ingredients.items())
    n_workers = max(1, min(n_workers, len(jobs)))
    tf_threads = max(1, cpu_count() // n_workers)
    if n_workers == 1:
        _init_worker(tf_threads)
        outputs = [process_pt_bin(*job) for job in jobs]
    else:
        # spawn: TensorFlow/zfit and ROOT are not fork-safe
        with get_context('spawn').Pool(n_workers, initializer=_init_worker, initargs=(tf_threads,)) as pool:
            outputs = pool.starmap(process_pt_bin, jobs)

    # Outputs, one set of files per cutset: ROOT file, yaml with all fit results, one multipage PDF per plot type
    for tag, cutset in next(iter(fit_ingredients.values()))['cutsets'].items():
        fit_results = {out['pt_str']: out['cutsets'][tag]['results'] for out in outputs}
        for pt_str, res in fit_results.items():
            if res is None or not (res['valid'] and res['converged']):
                logger(f"Fit of {pt_str}, cutset {tag} failed, not valid or not converged", "WARNING")

        out_base = cutset['Output']
        os.makedirs(os.path.dirname(out_base), exist_ok=True)
        hists = {pt_str: ing['cutsets'][tag]['FitHist'] for pt_str, ing in fit_ingredients.items()}
        mc_infos = {out['pt_str']: out['cutsets'][tag].get('mc') for out in outputs}
        _save_root(f"{out_base}.root", cfg['ptbins'], hists, fit_results, mc_infos)
        with open(f"{out_base}.yml", 'w') as f:
            yaml.dump({pt_str: res for pt_str, res in fit_results.items() if res}, f,
                      default_flow_style=False, sort_keys=False)
        logger(f"Results of cutset {tag} saved in {out_base}.*", "INFO")

    _write_pdfs(outputs, next(iter(fit_ingredients.values()))['cutsets'], central)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fit the mass spectra of all pt bins with flarefly/roofit')
    parser.add_argument('config_file', help='Path to the input configuration file')
    parser.add_argument("--central", "-central", action="store_true", help="Fit for central values")
    parser.add_argument("--cutvar", "-cutvar", action="store_true", help="Fit for cut variations")
    parser.add_argument("--workers", "-w", type=int, default=1, help="number of workers")
    args = parser.parse_args()

    if args.central and args.cutvar:
        logger("Cannot specify both --central and --cutvar", "ERROR")
        sys.exit(1)
    if not args.central and not args.cutvar:
        logger("Must specify either --central or --cutvar", "ERROR")
        sys.exit(1)

    with open(args.config_file, 'r') as cfg_file:
        cfg = yaml.safe_load(cfg_file)

    # Fetch all histograms to be fitted: one per pt bin for the central value, one per pt bin and cutset for the variations
    fit_ingredients = extract_fit_ingredients(cfg, args.central)

    fit_mass(cfg, fit_ingredients, args.workers, central=args.central)
