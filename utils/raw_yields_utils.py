import io
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # pylint: disable=wrong-import-position

import ROOT
from ROOT import TH1, gROOT
gROOT.SetBatch(True)
TH1.AddDirectory(False)

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
sys.path.append(f"{script_dir}/../rawyieldfitter")
from rawyield import RawYieldFitter
sys.path.append(f"{script_dir}/../utils")
from utils import logger
import tensorflow as tf
from pypdf import PdfReader, PdfWriter

COMB_BKG = "Comb. bkg"

def _init_worker(n_threads):
    '''Limit TensorFlow (zfit) threads so that parallel workers do not oversubscribe the CPUs'''
    tf.config.threading.set_intra_op_parallelism_threads(n_threads)
    tf.config.threading.set_inter_op_parallelism_threads(n_threads)

# Outputs
def _merge_pdfs(pages, path):
    '''Merge PDF pages (bytes) in a multipage PDF'''
    writer = PdfWriter()
    for page in pages:
        writer.append(PdfReader(io.BytesIO(page)))
    with open(path, 'wb') as f:
        writer.write(f)
    logger(f"Saved multipage PDF to {path}", "INFO")

def _pars_of(label, pars):
    '''Parameters of one fit component, from the "<par>_<label>" keys returned by get_fit_info'''
    return {k[:-len(label) - 1]: v for k, v in pars.items() if k.endswith(f"_{label}")}

def _per_bin(value, i_pt_bin):
    '''Entry of the pt bin if the config value is a list, the value itself otherwise'''
    return value[i_pt_bin] if isinstance(value, list) else value

def _signal_labels(fit_info):
    '''Labels of the signal functions in fit_info, main signal first'''
    return [label for label, val in fit_info.items() if isinstance(val, dict)]

def _setup_fitter(pt_str, cfg):
    '''
        Fitter of one pt bin with data, fit range and fit model in place, ready for the parameters to be set.
        Nothing is prefitted or constrained here: the calling script does it explicitly
        (prefit_mc, set_fix_sgn_to_mc_prefit, constrain, fix_pars_from_result)
    '''
    fitter = RawYieldFitter(cfg['Dmeson'], cfg['PtMin'], cfg['PtMax'], pt_str, cfg['minimizer'], verbose=True)

    if cfg.get('FitName') is not None:
        fitter.set_name(cfg['FitName'])

    fitter.set_fit_range(*cfg['MassFitRanges'])

    if cfg.get('FitHist') is not None:
        fitter.set_data_to_fit_hist(cfg['FitHist'])
        if cfg['Rebin']:
            fitter.set_rebin(cfg['Rebin'])
    else:
        logger(f"Taking tree inputs still to be implemented!", "WARNING")

    # Fit functions: background, main signal, secondary signal, correlated backgrounds (if any)
    fitter.add_bkg_func(cfg['BkgFunc'], COMB_BKG)
    fitter.add_sgn_func(cfg['SgnFunc'], cfg['SgnFuncLabel'], cfg['Dmeson'])
    if cfg['InclSecPeak']:
        fitter.add_sgn_func(cfg['SgnFuncSecPeak'], cfg['SgnFuncSecPeakLabel'], 'Dplus' if cfg['Dmeson'] == 'Ds' else 'Dstar')
    if cfg['corr_bkgs']:
        fitter.add_corr_bkgs(cfg['corr_bkgs'], cfg['CorrBkgsDir'], cfg['SelString'], cfg['PtMin'], cfg['PtMax'])

    fitter.setup()
    return fitter
