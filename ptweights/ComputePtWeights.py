'''
Compute pT-shape weights: FONLL (pp reference, fixed) x RAA, for every RAA model in the config.
run: python ./compute_pt_weights.py <cfg>

ptWeights:
  CharmPtShapeFONLL: path            # FONLL inputs
  BeautyPtShapeFONLL: path
  BeautySpecie: B                    # optional (B, BsBmix): no beauty weights if absent
  Rebin: 1                           # optional
  Smooth: 100                        # optional
  Suffix: ''                         # optional
  RaaModels:
    TAMU:                            # alphanumeric: used in folder and histogram names
      Reader: TAMU                   # optional: ReadModel.Read<Reader> (default TAMU)
      Prediction: yCent              # optional (default yCent)
      Charm: path                    # mandatory
      Beauty: path                   # optional: no beauty weights for this model if absent
      Bs: path                       # required for Ds with BeautySpecie BsBmix
The legacy keys CharmRaaTAMU / BeautyRaaTAMU / BsRaaTAMU are read as model TAMU.

Output <outdir>/ptweights/<D>/<cent>/pTweight_<D>_<cent><suffix>.root:
  Generated/            hPtGenPrompt, hPtGenB
  FONLL/{charm,beauty}/ hPt{Charm,BeautyB}FONLL..., hPtWeights...       (model independent)
  FONLLtimes<M>/{charm,beauty}/ hPtCharmFONLLtimes<M>{cent,min,max}, hPtWeights..., ...B{cent,min,max}
  FONLLtimes<M>/pTshape, pTshapeB (canvases); images in <outdir>/.../<M>/
'''
import os
import re
import sys
import argparse
import yaml
from ROOT import TFile, TCanvas, TLegend, kBlack, kRed  # pylint: disable=import-error,no-name-in-module
work_dir = os.path.dirname(os.path.realpath(__file__))
for path in ('../', f'{work_dir}/../', f'{work_dir}/../utils', f'{work_dir}/../src'):
    sys.path.append(path)
# pylint: disable=wrong-import-position,import-error
from utils import logger
import ReadModel
from StyleFormatter import SetObjectStyle
from pre_process import get_inputs_sparse, get_input_paths
from mc_reweighting import B_SPECIES_BINS

PREDICTIONS = {'cent': 'yCent', 'min': 'yMin', 'max': 'yMax'}  # FONLL variation: suffix -> key
FLAVOURS = {'charm': ('Charm', 'hPtCharm{tag}{var}'), 'beauty': ('Beauty', 'hPtBeauty{tag}B{var}')}


def fail(msg):
    logger(msg, level='ERROR')
    sys.exit(1)


def clamp(func, pt_min, pt_max):
    """func(pt), saturated at the edges of its validity range."""
    return lambda pt: func(min(max(pt, pt_min), pt_max))


# Inputs
#___________________________________________________________________________________________________________________________

def get_raa_models(cfg_ptw):
    """{model name: settings} from ptWeights/RaaModels, or from the legacy TAMU keys."""
    models = cfg_ptw.get('RaaModels')
    if not models:
        fail('ptWeights/RaaModels not found in the config!')
    if not isinstance(models, dict) or not models:
        fail('ptWeights/RaaModels must be a non-empty dictionary {model name: settings}!')
    for name, model_cfg in models.items():
        if not re.fullmatch(r'[A-Za-z0-9]+', str(name)):
            fail(f'RAA model name "{name}" must be alphanumeric!')
        if not isinstance(model_cfg, dict) or not model_cfg.get('Charm'):
            fail(f'RAA model "{name}": the "Charm" input is mandatory!')
    return models


def read_raa(name, model_cfg, key):
    """RAA(pt) of one model and species (saturated outside its range), or None if not configured."""
    if not model_cfg.get(key):
        return None
    reader_name = f"Read{model_cfg.get('Reader', 'TAMU')}"
    reader = getattr(ReadModel, reader_name, None) or fail(f'RAA model "{name}": no {reader_name} in ReadModel!')
    spline, _, pt_min, pt_max = reader(model_cfg[key])
    pred = model_cfg.get('Prediction', 'yCent')
    if pred not in spline:
        fail(f'RAA model "{name}": prediction "{pred}" not in {model_cfg[key]} (available: {list(spline)})')
    return clamp(spline[pred], pt_min, pt_max)


def beauty_raa(name, model_cfg, use_bs_mix):
    """Beauty RAA, or the average of the B and Bs RAA (each within its own range) for Ds + BsBmix."""
    raa_b = read_raa(name, model_cfg, 'Beauty')
    if raa_b is None or not use_bs_mix:
        return raa_b
    raa_bs = read_raa(name, model_cfg, 'Bs') or fail(f'RAA model "{name}": "Bs" is required for Ds + BsBmix!')
    return lambda pt: (raa_b(pt) + raa_bs(pt)) / 2


def load_gen_sparses(cfg):
    """{'GenPrompt': (sparse, axes), 'GenFD': (sparse, axes)}, each read from its own input file."""
    found = {}
    for inp in cfg['preprocess']['inputs']:
        for sparse_cfg in inp.get('sparses', []):
            for key in ('GenPrompt', 'GenFD'):
                if key in sparse_cfg['name']:
                    found[key] = (sparse_cfg, get_input_paths(inp['files'], 'AnalysisResults')[0])
    if set(found) != {'GenPrompt', 'GenFD'}:
        fail(f'GenPrompt/GenFD sparses not found in preprocess/inputs (found: {list(found)})')
    sparses = {}
    for key, (sparse_cfg, path) in found.items():
        infile = TFile.Open(path, 'read')
        sparses[key] = get_inputs_sparse(infile, cfg, sparse_cfg)
        infile.Close()
    return sparses


def project(sparse, iaxis, flag_axis=None, species=None):
    """Projection on iaxis, optionally summing only the given B species (FlagBHad bins)."""
    histo = None
    for sp in species or [None]:
        sel = sparse
        if sp is not None:
            sel = sparse.Clone()
            sel.GetAxis(flag_axis).SetRange(B_SPECIES_BINS[sp], B_SPECIES_BINS[sp])
        proj = sel.Projection(iaxis)
        proj.SetDirectory(0)
        if histo is None:
            histo = proj
        else:
            histo.Add(proj)
    return histo


def normalise(histo, name, rebin):
    histo.SetName(name)
    histo.Sumw2()
    histo.Rebin(rebin)
    histo.Scale(1. / histo.Integral())
    return histo


# Spectra and weights
#___________________________________________________________________________________________________________________________

def model_spectrum(h_gen, name, title, fonll, fonll_min, fonll_max, raa=None, warn=False):
    """FONLL (x RAA) integrated in the bins of h_gen and normalised to unity.
    Bins outside the FONLL range are empty (weight 0 there). The model has no
    uncertainty, so the weight errors come from the MC statistics only."""
    histo = h_gen.Clone(name)
    histo.Reset()
    histo.SetTitle(title)
    n_out = 0
    for i in range(1, histo.GetNbinsX() + 1):
        pt = histo.GetBinCenter(i)
        if not fonll_min <= pt <= fonll_max:
            n_out += h_gen.GetBinContent(i) > 0
            continue
        value = fonll.integral(histo.GetBinLowEdge(i), histo.GetBinLowEdge(i + 1))
        histo.SetBinContent(i, value * (raa(pt) if raa else 1.))
    if n_out and warn:
        logger(f'{h_gen.GetName()}: {n_out} populated bin(s) outside the FONLL range [{fonll_min}, {fonll_max}] '
               'get weight 0', level='WARNING')
    histo.Scale(1. / histo.Integral())
    return histo


def compute_set(flavour, h_gen, fonll, smooth, model=None, raa=None):
    """Spectra and weights for the three FONLL variations. Returns (spectra, weights)."""
    label, name_fmt = FLAVOURS[flavour]
    tag, desc = ('FONLL', 'FONLL') if model is None else (f'FONLLtimes{model}', f'FONLL #times {model}')
    splines, fonll_min, fonll_max = fonll
    spectra, weights = [], []
    for var, pred in PREDICTIONS.items():
        name = name_fmt.format(tag=tag, var=var)
        h_model = model_spectrum(h_gen, name, f'{label} {desc} #it{{p_{{T}}}} shape;#it{{p_{{T}}}} (GeV/c);Norm. Counts',
                                 splines[pred], fonll_min, fonll_max, raa, warn=model is None and var == 'cent')
        h_weights = h_model.Clone(name.replace('Pt', 'PtWeights', 1))
        h_weights.Divide(h_model, h_gen)
        h_weights.Smooth(smooth)
        h_weights.SetTitle(f'{label} #it{{p_{{T}}}} weights {desc};#it{{p_{{T}}}} (GeV/c);Weights')
        spectra.append(h_model)
        weights.append(h_weights)
    return spectra, weights


def draw_pt_shape(name, h_gen, h_model, h_weights, gen_label, model_label, frame_title, ratio_title, pt_max, ratio_max):
    """Generated vs model pT shape (left) and weights (right)."""
    canv = TCanvas(name, name, 2000, 900)
    canv.Divide(2, 1)
    canv.legends = []
    for pad, frame, ymin, ymax, entries in ((1, frame_title, 1e-7, 1, [(h_gen, gen_label, kRed, 1.0), (h_model, model_label, kBlack, 1.0)]),
                                            (2, ratio_title, 0., ratio_max, [(h_weights, model_label, kBlack, 1)])):
        canv.cd(pad).DrawFrame(0, ymin, pt_max, ymax, frame)
        canv.cd(pad).SetLogy(pad == 1)
        leg = TLegend(0.5, 0.63, 0.7, 0.83)
        leg.SetFillStyle(0)
        leg.SetBorderSize(0)
        leg.SetTextSize(0.04)
        for histo, label, color, size in entries:
            print(f'{histo.GetName()}: {histo.Integral()} entries, color: {color}, size: {size}')
            SetObjectStyle(histo, color=color, markersize=size)
            leg.AddEntry(histo, label, 'lp')
        debug_file = TFile(f'{work_dir}/debug_{name}.root', 'update')
        debug_file.cd()
        for histo, *_ in reversed(entries):
            histo.Draw('same pe')
            histo.Write()
        debug_file.Close()
        leg.Draw()
        canv.legends.append(leg)
    return canv


# Main
#___________________________________________________________________________________________________________________________

def compute_pt_weights(cfg_path):
    with open(cfg_path, 'r') as ymlCfgFile:
        cfg = yaml.load(ymlCfgFile, yaml.FullLoader)

    cfg_ptw = cfg['ptWeights']
    charm = cfg['Dmeson']
    if charm not in ['Ds', 'Dplus', 'Dzero', 'Lc']:
        fail(f'D specie {charm} not supported! Only Ds, Dplus, Dzero, Lc are supported!')
    cent = cfg['centrality']
    beauty = cfg_ptw.get('BeautySpecie')
    use_bs_mix = charm == 'Ds' and beauty == 'BsBmix'
    rebin, smooth = cfg_ptw.get('Rebin', 1), cfg_ptw.get('Smooth', 100)
    suffix = f"_{cfg_ptw['Suffix']}" if cfg_ptw.get('Suffix') else ''
    raa_models = get_raa_models(cfg_ptw)

    # Generated MC pT shapes
    sparses = load_gen_sparses(cfg)
    sparse_prompt, axes_prompt = sparses['GenPrompt']
    sparse_fd, axes_fd = sparses['GenFD']
    gen = {'charm': normalise(project(sparse_prompt, axes_prompt['Pt']), 'hPtGenPrompt', rebin)}

    if beauty:
        if use_bs_mix:  # 50% Bs, 50% (B+, B0, Lb): reasonable for non-prompt Ds
            h_b = project(sparse_fd, axes_fd['PtBMoth'], axes_fd['FlagBHad'], ['Lb', 'B+', 'B0'])
            h_bs = project(sparse_fd, axes_fd['PtBMoth'], axes_fd['FlagBHad'], ['Bs'])
            h_b.Scale(0.5 / h_b.Integral())
            h_b.Add(h_bs, 0.5 / h_bs.Integral())
        else:  # Inclusive projection on the B-meson species axis (B0, B+, Bs, Lb)
            h_b = project(sparse_fd, axes_fd['PtBMoth'])
        gen['beauty'] = normalise(h_b, 'hPtGenB', rebin)
    logger('MC input loaded', level='INFO')

    # FONLL (model independent), then FONLL x RAA for each model
    fonll = {'charm': ReadModel.ReadFONLL(cfg_ptw['CharmPtShapeFONLL'], True, charm)}
    if beauty:
        fonll['beauty'] = ReadModel.ReadFONLL(cfg_ptw['BeautyPtShapeFONLL'], True, 'B')
    fonll = {fl: (res[0], res[2], res[3]) for fl, res in fonll.items()}  # (splines, pt min, pt max)

    # Flavour is charm and beauty
    output = {f'FONLL/{flavour}': sum(compute_set(flavour, gen[flavour], fonll[flavour], smooth), []) for flavour in gen}
    canvases = {}
    for model, model_cfg in raa_models.items():
        raa = {'charm': read_raa(model, model_cfg, 'Charm')}
        if beauty:
            raa['beauty'] = beauty_raa(model, model_cfg, use_bs_mix)
            if raa['beauty'] is None:
                logger(f'RAA model "{model}": no "Beauty" input, beauty weights not computed', level='WARNING')
        for fl, raa_fl in raa.items():
            if raa_fl is None:
                continue
            spectra, weights = compute_set(fl, gen[fl], fonll[fl], smooth, model, raa_fl)
            output[f'FONLLtimes{model}/{fl}'] = spectra + weights
            canvases[(model, fl)] = (spectra[0], weights[0])
        logger(f'pT weights calculated for model {model}', level='INFO')

    # Save
    out_dir = f"{cfg.get('outdir', work_dir)}/ptweights/{charm}/{cent}/"
    os.makedirs(out_dir, exist_ok=True)
    out_name = f'pTweight_{charm}_{cent}{suffix}'
    outfile = TFile(f'{out_dir}/{out_name}.root', 'recreate')
    folders = {'Generated': list(gen.values()), 'FONLL/charm': [], 'FONLL/beauty': []}
    folders.update({f'FONLLtimes{m}/{fl}': [] for m in raa_models for fl in FLAVOURS})
    folders.update(output)
    for folder, histos in folders.items():
        outfile.mkdir(folder, '', True)
        outfile.cd(folder)
        for histo in histos:
            histo.Write()

    canvas_cfg = {'charm': ('pTshape', 'pTweight', 'Gen Prompt', f';#it{{p_{{T}}}} (GeV/c);Prompt {charm}',
                            ';#it{p_{T}} (GeV/c);Ratio', 36, 5),
                  'beauty': ('pTshapeB', 'pTweightB', 'Gen B', ';#it{p_{T}^{B}} (GeV/c); B hadron',
                             ';#it{p_{T}}^{B} (GeV/c);Ratio', 72, 10)}
    for (model, fl), (h_model, h_weights) in canvases.items():
        canv_name, image, gen_label, frame, ratio, pt_max, ratio_max = canvas_cfg[fl]
        canv = draw_pt_shape(f'{canv_name}_{model}', gen[fl], h_model, h_weights, gen_label,
                             f'FONLL #times {model} (R_{{AA}})', frame, ratio, pt_max, ratio_max)
        outfile.cd(f'FONLLtimes{model}')
        canv.Write(canv_name)
        os.makedirs(f'{out_dir}/{model}', exist_ok=True)
        for ext in ('png', 'pdf'):
            canv.SaveAs(f'{out_dir}/{model}/{image}_{charm}_{cent}{suffix}.{ext}')

    outfile.Close()
    logger(f'pT weights saved in {out_dir}/{out_name}.root', level='INFO')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments')
    parser.add_argument('cfg', type=str, help='cfg file')
    compute_pt_weights(parser.parse_args().cfg)
