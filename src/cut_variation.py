'''
Script to perform cut variation, outputs are saved in the same directory as the input efficiency files
'''
import argparse
import yaml
import sys
import os
import numpy as np # type: ignore
from itertools import product
from ROOT import TFile, TH1, TH1F, TH2F, TCanvas, TLegend, TLatex, gROOT, gStyle, gRandom  # pylint: disable=import-error,no-name-in-module
from ROOT import kBlack, kRed, kAzure, kGreen, kRainBow # pylint: disable=import-error,no-name-in-module
from ROOT import kFullCircle, kFullSquare, kOpenSquare, kOpenCircle # pylint: disable=import-error,no-name-in-module
script_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'utils'))
from utils import logger, suggest_skip_cuts
from frac_utils import GetMinimisation
from load_utils import load_root_files
from StyleFormatter import SetGlobalStyle, SetObjectStyle

TH1.AddDirectory(False)

# name, y-axis title, style of each per-pt summary histogram (in the order they are written to file)
HIST_SPECS = {
    'RawYield':   ('hRawYieldsVsCutPt',   'raw yield',                dict(linecolor=kBlack, markercolor=kBlack, markerstyle=kFullCircle)),
    'Prompt':     ('hRawYieldPromptVsCut', 'raw yield',               dict(color=kRed+1, fillcolor=kRed+1, markerstyle=kOpenCircle, fillalpha=0.3, fillstyle=3145)),
    'FD':         ('hRawYieldFDVsCut',     'raw yield',               dict(color=kAzure+4, fillcolor=kAzure+4, markerstyle=kOpenSquare, fillalpha=0.3, fillstyle=3154)),
    'ReSum':      ('hRawYieldsVsCutReSum', 'raw yield',               dict(linecolor=kGreen+2)),
    'EffPrompt':  ('hEffPromptVsCut',      'efficiency',              dict(color=kRed+1, markerstyle=kFullCircle)),
    'EffFD':      ('hEffFDVsCut',          'efficiency',              dict(color=kAzure+4, markerstyle=kFullSquare)),
    'FracPrompt': ('hPromptFracVsCut',     '#it{f}_{prompt}',         dict(color=kRed+1, markerstyle=kFullCircle)),
    'FracFD':     ('hFDFracVsCut',         '#it{f}_{FD}',             dict(color=kAzure+4, markerstyle=kFullSquare)),
}


def minimise_chi2(ptMin, ptMax, data, oCuts=None, systematics=None):
    """
    Cut-variation minimisation for a single pt bin (no ROOT object is created here).
    data: dictionary of arrays (one entry per cut set) with keys
          'ry', 'ry_unc', 'eff_p', 'eff_p_unc', 'eff_fd', 'eff_fd_unc'
    Returns a dictionary with the (possibly reduced) inputs, the corrected yields, the covariance and correlation
    matrices, the chi2 and, for each cut set, the prompt/non-prompt raw yields and fractions.
    """
    nIn = len(data['ry'])
    oCuts = np.arange(nIn) if oCuts is None else np.asarray(oCuts)

    # systematics: select the cut sets to keep
    keep = np.arange(nIn)
    if systematics:
        logger(f'Applying systematics: {systematics}', level='WARNING')
        if systematics in ('minus3low', 'minus3'):         # remove the loosest cuts
            keep = keep[2:]
        if systematics in ('minus3high', 'minus3'):        # remove the tightest cuts
            keep = keep[:-3]
        if 'even' in systematics:                          # remove even-indexed elements
            keep = keep[1::2]
        if 'odd' in systematics:                           # remove odd-indexed elements
            keep = keep[0::2]
        if 'random' in systematics:                        # remove elements randomly
            keep = keep[[gRandom.Uniform() > 0.5 for _ in keep]]
        if '1in3' in systematics:                          # keep 1 element every 3
            keep = keep[::3]
        if '1in4' in systematics:                          # keep 1 element every 4
            keep = keep[::4]

    oCuts = oCuts[keep]
    d = {key: np.asarray(vals, dtype=float)[keep] for key, vals in data.items()}
    nSets = len(keep)
    logger(f'Pt: {ptMin:.1f}-{ptMax:.1f}, number of cut sets: {nSets}', level='INFO')
    for i in range(nSets):
        logger(f'({oCuts[i]}, {i+1}) Eff Prompt: {d["eff_p"][i]:.6f}    Eff FD: {d["eff_fd"][i]:.6f}    Raw Yield: {d["ry"][i]:.2f}', level='DEBUG')

    corrYields, covMatrixCorrYields, chiSquare, matrices = \
        GetMinimisation(d['eff_p'].tolist(), d['eff_fd'].tolist(), d['ry'].tolist(),
                        d['eff_p_unc'].tolist(), d['eff_fd_unc'].tolist(), d['ry_unc'].tolist())

    nPrompt, nFD = corrYields.item(0), corrYields.item(1)
    cov = np.asarray(covMatrixCorrYields)
    effP, effF = d['eff_p'], d['eff_fd']

    # prompt and feed-down fractions (and uncertainties) of each cut set
    den = effP * nPrompt + effF * nFD
    dPromptdNP = effP * effF * nFD / den**2         # d f_prompt / d N_prompt
    dPromptdNF = -effF * effP * nPrompt / den**2    # d f_prompt / d N_FD
    dFDdNP = -effF * effP * nFD / den**2            # d f_FD / d N_prompt
    dFDdNF = effF * effP * nPrompt / den**2         # d f_FD / d N_FD

    return {
        'ptMin': ptMin, 'ptMax': ptMax, 'oCuts': oCuts, 'nSets': nSets, **d,
        'corrYieldPrompt': nPrompt, 'corrYieldPromptUnc': np.sqrt(cov[0, 0]),
        'corrYieldFD': nFD, 'corrYieldFDUnc': np.sqrt(cov[1, 1]),
        'cov': cov, 'corrMatrix': np.asarray(matrices['corrMatrix']), 'chiSquare': chiSquare,
        'rawYieldPrompt': nPrompt * effP, 'rawYieldPromptUnc': np.sqrt(cov[0, 0]) * effP,
        'rawYieldFD': nFD * effF, 'rawYieldFDUnc': np.sqrt(cov[1, 1]) * effF,
        'fPrompt': effP * nPrompt / den,
        'fPromptUnc': np.sqrt(dPromptdNP**2 * cov[0, 0] + dPromptdNF**2 * cov[1, 1] + 2 * dPromptdNP * dPromptdNF * cov[1, 0]),
        'fFD': effF * nFD / den,
        'fFDUnc': np.sqrt(dFDdNF**2 * cov[1, 1] + dFDdNP**2 * cov[0, 0] + 2 * dFDdNF * dFDdNP * cov[1, 0]),
    }


def draw_summary(canvas, pads, h, hCorrMatrix, nSets, commonString, legs, chi2=None, corrMargin=None):
    """Draws correlation matrix, raw yields, efficiencies and fractions in four pads of a canvas"""
    padCorr, padRaw, padEff, padFrac = pads
    legDistr, legEff, legFrac = legs

    # correlation
    pad = canvas.cd(padCorr)
    if corrMargin is not None:
        pad.SetRightMargin(corrMargin)
    hCorrMatrix.Draw('colz text')
    # raw yields
    hFrame = canvas.cd(padRaw).DrawFrame(0.5, 0., nSets + 0.5, h['RawYield'].GetMaximum() * 1.2, f'{commonString};raw yield')
    hFrame.GetYaxis().SetDecimals()
    h['RawYield'].Draw('same')
    h['Prompt'].DrawCopy('histsame')
    h['FD'].DrawCopy('histsame')
    h['ReSum'].Draw('same')
    legDistr.Draw()

    if chi2 is not None:
        chi2Info = TLatex()
        chi2Info.SetNDC()
        chi2Info.SetTextSize(0.045)
        chi2Info.SetTextFont(42)
        chi2Info.SetTextColor(1)
        chi2Info.DrawLatex(0.47, 0.64, f'#chi^{{2}} / ndf = {chi2:.3f}')

    # efficiency
    pad = canvas.cd(padEff)
    pad.DrawFrame(0.5, h['EffPrompt'].GetMinimum()/5, nSets + 0.5, 1., f'{commonString};efficiency')
    pad.SetLogy()
    h['EffPrompt'].DrawCopy('same')
    h['EffFD'].DrawCopy('same')
    legEff.Draw()
    # fraction
    canvas.cd(padFrac).DrawFrame(0.5, 0., nSets + 0.5, 1.8, f'{commonString};fraction')
    h['FracPrompt'].DrawCopy('Esame')
    h['FracFD'].DrawCopy('Esame')
    legFrac.Draw()

    canvas.Update()


def run_minimisation(config, ptmins, ptmaxs, hRawYields, hEffPrompt, hEffFD, inputPath, cutsetFiles, systematics):

    hPt, hCorrMatrixCutSets, cFinalResPt = [], [], []
    cFinalResAllPt = TCanvas('cFinalResAllPt', '', 1400, 800)
    cFinalResAllPt.Divide(6, int(np.ceil(len(ptmins)*2 / 3)))

    hCorrYieldPrompt = hRawYields[0].Clone('hCorrYieldPrompt')
    hCorrYieldPrompt.SetTitle(';#it{p}_{T} (GeV/#it{c}); #it{N}_{prompt}')
    SetObjectStyle(hCorrYieldPrompt, color=kRed+1, fillcolor=kRed+1, markerstyle=kFullCircle)

    hCorrYieldFD = hRawYields[0].Clone('hCorrYieldFD')
    hCorrYieldFD.SetTitle(';#it{p}_{T} (GeV/#it{c}); #it{N}_{non-prompt}')
    SetObjectStyle(hCorrYieldFD, color=kAzure+4, fillcolor=kAzure+4, markerstyle=kFullSquare)

    hCovCorrYields = [[hRawYields[0].Clone('hCovPromptPrompt'), hRawYields[0].Clone('hCovPromptFD')],
                      [hRawYields[0].Clone('hCovFDPrompt'), hRawYields[0].Clone('hCovFDFD')]]

    suggested_skipped_cuts_pts = suggest_skip_cuts(hRawYields, hEffPrompt, hEffFD, len(ptmins))
    skip_cuts_pts = config.get('minimisation', {}).get('skip_cuts', [])

    for iRow, row in enumerate(hCovCorrYields):
        for iCol, hCov in enumerate(row):
            SetObjectStyle(hCov, linecolor=kBlack)
            rowName = '#it{N}_{prompt}' if iRow == 0 else '#it{N}_{non-prompt}'
            colName  = '#it{N}_{prompt}' if iCol == 0   else '#it{N}_{non-prompt}'
            hCov.SetTitle(f';#it{{p}}_{{T}} (GeV/#it{{c}}); #sigma({rowName}, {colName})')

    # loop over the pt bins: collect the inputs of each pt bin and minimise
    ptResults = []
    for iPt, (ptMin, ptMax) in enumerate(zip(ptmins, ptmaxs)):
        data = {key: [] for key in ('ry', 'ry_unc', 'eff_p', 'eff_p_unc', 'eff_fd', 'eff_fd_unc')}
        oCuts = []
        last_FD_score_cut = None
        for iCut, (hRaw, hEffP, hEffF, cutsetFile) in enumerate(zip(hRawYields, hEffPrompt, hEffFD, cutsetFiles)):
            with open(cutsetFile, 'r') as csFile:
                cutsetConfig = yaml.safe_load(csFile)
                if last_FD_score_cut is None:
                    last_FD_score_cut = cutsetConfig['ScoreFD']['min'][iPt]
                else:
                    if last_FD_score_cut == cutsetConfig['ScoreFD']['min'][iPt]:
                        logger(f'Skipping the duplicate cut set {iCut} for pt {ptMin:.1f}-{ptMax:.1f}', level='WARNING')
                        continue
                    last_FD_score_cut = cutsetConfig['ScoreFD']['min'][iPt]

            # also skip cuts as suggested by the check
            if iCut in suggested_skipped_cuts_pts[iPt] and config.get('minimisation', {}).get('apply_suggested_skips', False):
                logger(f'Skipping cut set {iCut} for pt {ptMin:.1f}-{ptMax:.1f} as suggested by check', level='WARNING')
                continue

            Raw = hRaw.GetBinContent(iPt+1)
            EffP = hEffP.GetBinContent(iPt+1)
            EffF = hEffF.GetBinContent(iPt+1)

            # if skip_cuts is defined check if the cut number is present for that pt
            if iPt < len(skip_cuts_pts) and iCut in skip_cuts_pts[iPt]:
                logger(f'Skipping cut set {iCut} for pt {ptMin:.1f}-{ptMax:.1f} with raw yield {Raw}, eff prompt {EffP}, eff FD {EffF}', level='WARNING')
                continue

            for key, h in zip(data, (hRaw, hRaw, hEffP, hEffP, hEffF, hEffF)):
                data[key].append(h.GetBinError(iPt+1) if key.endswith('_unc') else h.GetBinContent(iPt+1))
            oCuts.append(iCut)

        ptResults.append(minimise_chi2(ptMin, ptMax, data, oCuts, systematics))

    # summary histograms and figures from the results of each pt bin
    for iPt, res in enumerate(ptResults):
        ptMin, ptMax, nSets = res['ptMin'], res['ptMax'], res['nSets']

        hCorrYieldPrompt.SetBinContent(iPt+1, res['corrYieldPrompt'])
        hCorrYieldPrompt.SetBinError(iPt+1, res['corrYieldPromptUnc'])
        hCorrYieldFD.SetBinContent(iPt+1, res['corrYieldFD'])
        hCorrYieldFD.SetBinError(iPt+1, res['corrYieldFDUnc'])
        for iRow, iCol in product(range(2), range(2)):
            hCovCorrYields[iRow][iCol].SetBinContent(iPt+1, res['cov'][iRow, iCol])
            hCovCorrYields[iRow][iCol].SetBinError(iPt+1, 0.)

        ptString = f'pT{ptMin:.1f}_{ptMax:.1f}'
        commonString = f'{ptMin:.1f} < #it{{p}}_{{T}} < {ptMax:.1f}  GeV/#it{{c}};cut set'
        h = {key: TH1F(f'{name}_{ptString}', f'{commonString};{yTitle}', nSets, 0.5, nSets + 0.5)
             for key, (name, yTitle, _) in HIST_SPECS.items()}
        for key, (_, _, style) in HIST_SPECS.items():
            SetObjectStyle(h[key], **style)
        hPt.append(h)

        hCorrMatrixCutSets.append(TH2F(f'hCorrMatrixCutSets_{ptString}', f'{commonString};cut set',
                                       nSets, 0.5, nSets + 0.5, nSets, 0.5, nSets + 0.5))
        for iX, iY in product(range(nSets), range(nSets)):
            hCorrMatrixCutSets[iPt].SetBinContent(iX+1, iY+1, res['corrMatrix'][iX, iY])

        for key, (vals, uncs) in {'RawYield': (res['ry'], res['ry_unc']),
                                  'Prompt': (res['rawYieldPrompt'], res['rawYieldPromptUnc']),
                                  'FD': (res['rawYieldFD'], res['rawYieldFDUnc']),
                                  'EffPrompt': (res['eff_p'], res['eff_p_unc']),
                                  'EffFD': (res['eff_fd'], res['eff_fd_unc']),
                                  'FracPrompt': (res['fPrompt'], res['fPromptUnc']),
                                  'FracFD': (res['fFD'], res['fFDUnc'])}.items():
            for iCutSet, (val, unc) in enumerate(zip(vals, uncs)):
                h[key].SetBinContent(iCutSet+1, val)
                h[key].SetBinError(iCutSet+1, unc)
        for iCutSet in range(nSets):
            h['ReSum'].SetBinContent(iCutSet+1, h['Prompt'].GetBinContent(iCutSet+1) + h['FD'].GetBinContent(iCutSet+1))

        if iPt == 0:
            legDistr, legEff, legFrac = (TLegend(*box) for box in ((0.45, 0.68, 0.75, 0.89), (0.2, 0.2, 0.4, 0.4), (0.2, 0.79, 0.4, 0.89)))
            for leg in (legDistr, legEff, legFrac):
                leg.SetFillStyle(0)
                leg.SetBorderSize(0)
                leg.SetTextSize(0.045)
            legDistr.AddEntry(h['RawYield'],   'Measured raw yield',  'lpe')
            legDistr.AddEntry(h['Prompt'],     'Prompt',              'f')
            legDistr.AddEntry(h['FD'],         'Non-prompt',          'f')
            legDistr.AddEntry(h['ReSum'],      'Prompt + non-prompt', 'l')
            legEff.AddEntry(h['EffPrompt'],    'Prompt',              'lpe')
            legEff.AddEntry(h['EffFD'],        'Non-prompt',          'lpe')
            legFrac.AddEntry(h['FracPrompt'],  'Prompt',              'lpe')
            legFrac.AddEntry(h['FracFD'],      'Non-prompt',          'lpe')

        # one canvas per pt bin, and the pads of the canvas with all pt bins
        cFinalResPt.append(TCanvas(f'cFinalRes_{ptString}', '', 800, 800))
        cFinalResPt[-1].Divide(2, 2)
        draw_summary(cFinalResPt[-1], (1, 2, 3, 4), h, hCorrMatrixCutSets[iPt], nSets, commonString,
                     (legDistr, legEff, legFrac), chi2=res['chiSquare'], corrMargin=0.14)
        topPadIndex = iPt + 1*(1 + iPt) + 6*(iPt // 3)
        draw_summary(cFinalResAllPt, (topPadIndex, topPadIndex+1, topPadIndex+6, topPadIndex+7), h,
                     hCorrMatrixCutSets[iPt], nSets, commonString, (legDistr, legEff, legFrac))

    nPtBins = hCorrYieldPrompt.GetNbinsX()
    cCorrYield = TCanvas('cCorrYield', '', 800, 800)
    cCorrYield.DrawFrame(hCorrYieldPrompt.GetBinLowEdge(1), 1.,
                        hCorrYieldPrompt.GetBinLowEdge(nPtBins) + hCorrYieldPrompt.GetBinWidth(nPtBins),
                        hCorrYieldPrompt.GetMaximum() * 1.2, ';#it{p}_{T} (GeV/#it{c});corrected yield')
    cCorrYield.SetLogy()
    hCorrYieldPrompt.Draw('same')
    hCorrYieldFD.Draw('same')
    legEff.Draw()

    outDir = os.path.join(os.path.dirname(inputPath), 'cutVar') if not systematics else \
             os.path.join(os.path.dirname(inputPath), f'cutVar_{systematics}')
    os.makedirs(outDir, exist_ok=True)
    outFileName = os.path.join(outDir, 'cutVar.root')
    outFile = TFile(outFileName, 'recreate')
    cCorrYield.Write()
    hCorrYieldPrompt.Write()
    hCorrYieldFD.Write()
    for iRow, iCol in product(range(2), range(2)):
        hCovCorrYields[iRow][iCol].Write()
    for iPt, (ptmin, ptmax) in enumerate(zip(ptmins, ptmaxs)):
        logger(f'Saving cut variation results for pt {ptmin:.1f}-{ptmax:.1f} GeV/c')
        outFile.mkdir(f"pt{ptmin:.1f}_{ptmax:.1f}")
        outFile.cd(f"pt{ptmin:.1f}_{ptmax:.1f}")
        cFinalResPt[iPt].Write()
        for hist in hPt[iPt].values():
            hist.Write()
        hCorrMatrixCutSets[iPt].Write()
    outFile.Close()

    for iPt in range(len(ptmins)):
        if iPt == 0:
            cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt.pdf[')
        cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt.pdf')
        if iPt == hRawYields[0].GetNbinsX() - 1:
            cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt.pdf]')
        cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt_pt{ptmins[iPt]}_{ptmaxs[iPt]}.png')
    cFinalResAllPt.SaveAs(f'{outDir}/FinalResAllPt.png')
    cFinalResAllPt.SaveAs(f'{outDir}/FinalResAllPt.pdf')

    return ptResults


def get_mimimisation_inputs(ryFiles, effFile, inputType):

    rawYieldFiles = load_root_files(ryFiles, 'raw_yields_' if inputType == 'vn' else 'raw_yield_')
    effFiles = load_root_files(effFile, 'eff_')
    if len(effFiles) != len(rawYieldFiles):
        logger(f'Number of efficiency files ({len(effFiles)}) does not match number of raw yield files ({len(rawYieldFiles)}).', level='ERROR')
        raise ValueError(f'Number of efficiency files ({len(effFiles)}) does not match number of raw yield files ({len(rawYieldFiles)}).')

    effFiles.sort()
    rawYieldFiles.sort()

    hRawYields, hEffPrompt, hEffFD = [], [], []

    # load inputs raw yields and efficiencies
    for inFileNameRawYield, inFileNameEff in zip(rawYieldFiles, effFiles):

        inFileRawYield = TFile.Open(inFileNameRawYield)
        rawYieldsHistName = 'hRawYieldsSimFit' if inputType == 'vn' else 'hRawYields'
        # if hRawYieldsSimFit not in file, skip it
        if not inFileRawYield.GetListOfKeys().Contains(rawYieldsHistName):
            logger(f'File {inFileNameRawYield} does not contain {rawYieldsHistName}, skipping.', level='WARNING')
            continue
        hRawYields.append(inFileRawYield.Get(rawYieldsHistName))
        print(f'hRawYields: {hRawYields}')
        inFileEff = TFile.Open(inFileNameEff)
        hEffPrompt.append(inFileEff.Get('hEffPrompt'))
        hEffFD.append(inFileEff.Get('hEffFD'))

    SetGlobalStyle(padleftmargin=0.15, padtopmargin=0.08, titleoffsetx=1.,
                   titleoffsety=1.4, opttitle=1, palette=kRainBow, maxdigits=2)

    cutsetFiles = [f.replace('eff', 'cutset').replace('.root', '.yml') for f in effFiles]

    return hRawYields, hEffPrompt, hEffFD, cutsetFiles


def compute_frac_cut_var(config, inputPathRy, inputPathEff, corrected_yields=False, batch=False):

    gROOT.SetBatch(batch)
    gStyle.SetPaintTextFormat("4.2f")

    # load configuration
    with open(config, 'r') as ymlCfgFile:
        config = yaml.safe_load(ymlCfgFile)
        ptmins = config['ptbins'][:-1]
        ptmaxs = config['ptbins'][1:]

    hRawYields, hEffPrompt, hEffFD, cutsetFiles = get_mimimisation_inputs(inputPathRy, inputPathEff, 'corr_yields' if corrected_yields else 'vn')
    print(f"hRawYields: {hRawYields}, hEffPrompt: {hEffPrompt}, hEffFD: {hEffFD}, cutsetFiles: {cutsetFiles}")

    run_minimisation(config, ptmins, ptmaxs, hRawYields, hEffPrompt, hEffFD,  inputPathEff, cutsetFiles, None)
    if 'systematics' in config.get('minimisation', {}):
        logger('Starting systematics variations', level='WARNING')
        for syst in config['minimisation']['systematics']:
            logger(f'Running systematics: {syst}', level='WARNING')
            run_minimisation(config, ptmins, ptmaxs, hRawYields, hEffPrompt, hEffFD,  inputPathEff, cutsetFiles, syst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Arguments')
    parser.add_argument("config", metavar="text",
                        default="config.yaml", help="flow configuration file")
    parser.add_argument("infilePathRy", metavar="text",
                        default="input", help="input path to the raw yields")
    parser.add_argument("infilePathEff", metavar="text",
                        default="input", help="input path to the efficiencies")
    parser.add_argument("--corrected_yields", "-corr_yields", action="store_true",
                        help="Use inputs from corrected yields analysis")
    parser.add_argument("--batch", "-b", action="store_true",
                        help="run in batch mode")
    args = parser.parse_args()

    compute_frac_cut_var(args.config, args.infilePathRy, args.infilePathEff,
                         args.corrected_yields, batch=args.batch)










# def minimise_chi2(config, ptmins, ptmaxs, hRawYields, hEffPrompt, hEffFD, inputPath, cutsetFiles, systematics):

#     hRawYieldsVsCut, hRawYieldsVsCutReSum, hRawYieldPromptVsCut, hRawYieldFDVsCut = [], [], [], []
#     hEffPromptVsCut, hEffFDVsCut = [], []
#     hPromptFracVsCut, hFDFracVsCut = [], []
#     hCorrMatrixCutSets = []
#     cFinalResPt = []
#     cFinalResAllPt = TCanvas('cFinalResAllPt', '', 1400, 800)
#     cFinalResAllPt.Divide(6, int(np.ceil(len(ptmins)*2 / 3)))

#     hCorrYieldPrompt = hRawYields[0].Clone('hCorrYieldPrompt')
#     hCorrYieldPrompt.SetTitle(';#it{p}_{T} (GeV/#it{c}); #it{N}_{prompt}')
#     SetObjectStyle(hCorrYieldPrompt, color=kRed+1, fillcolor=kRed+1, markerstyle=kFullCircle)

#     hCorrYieldFD = hRawYields[0].Clone('hCorrYieldFD')
#     hCorrYieldFD.SetTitle(';#it{p}_{T} (GeV/#it{c}); #it{N}_{non-prompt}')
#     SetObjectStyle(hCorrYieldFD, color=kAzure+4, fillcolor=kAzure+4, markerstyle=kFullSquare)

#     hCovCorrYields = [[hRawYields[0].Clone('hCovPromptPrompt'), hRawYields[0].Clone('hCovPromptFD')],
#                       [hRawYields[0].Clone('hCovFDPrompt'), hRawYields[0].Clone('hCovFDFD')]]

#     suggested_skipped_cuts_pts = suggest_skip_cuts(hRawYields, hEffPrompt, hEffFD, len(ptmins))
#     skip_cuts_pts = config.get('minimisation', {}).get('skip_cuts', [])

#     for iRow, row in enumerate(hCovCorrYields):
#         for iCol, hCov in enumerate(row):
#             SetObjectStyle(hCov, linecolor=kBlack)
#             rowName = '#it{N}_{prompt}' if iRow == 0 else '#it{N}_{non-prompt}'
#             colName  = '#it{N}_{prompt}' if iCol == 0   else '#it{N}_{non-prompt}'
#             hCov.SetTitle(f';#it{{p}}_{{T}} (GeV/#it{{c}}); #sigma({rowName}, {colName})')

#     for iPt, (ptMin, ptMax) in enumerate(zip(ptmins, ptmaxs)):
#         listRawYield, listRawYieldUnc, listEffPrompt,\
#         listEffPromptUnc, listEffFD, listEffFDUnc = ([] for i in range(6))

#         oCuts = []
#         last_FD_score_cut = None
#         for iCut, (hRaw, hEffP, hEffF, cutsetFile) in enumerate(zip(hRawYields, hEffPrompt, hEffFD, cutsetFiles)):
#             with open(cutsetFile, 'r') as csFile:
#                 cutsetConfig = yaml.safe_load(csFile)
#                 if last_FD_score_cut is None:
#                     last_FD_score_cut = cutsetConfig['ScoreFD']['min'][iPt]
#                 else:
#                     if last_FD_score_cut == cutsetConfig['ScoreFD']['min'][iPt]:
#                         logger(f'Skipping the duplicate cut set {iCut} for pt {ptMin:.1f}-{ptMax:.1f}', level='WARNING')
#                         continue
#                     last_FD_score_cut = cutsetConfig['ScoreFD']['min'][iPt]

#             # also skip cuts as suggested by the check
#             if iCut in suggested_skipped_cuts_pts[iPt] and config.get('minimisation', {}).get('apply_suggested_skips', False):
#                 logger(f'Skipping cut set {iCut} for pt {ptMin:.1f}-{ptMax:.1f} as suggested by check', level='WARNING')
#                 continue

#             Raw = hRaw.GetBinContent(iPt+1)
#             EffP = hEffP.GetBinContent(iPt+1)
#             EffF = hEffF.GetBinContent(iPt+1)

#             # if skip_cuts is defined check if the cut number is present for that pt
#             if iPt < len(skip_cuts_pts) and iCut in skip_cuts_pts[iPt]:
#                 logger(f'Skipping cut set {iCut} for pt {ptMin:.1f}-{ptMax:.1f} with raw yield {Raw}, eff prompt {EffP}, eff FD {EffF}', level='WARNING')
#                 continue

#             listRawYield.append(hRaw.GetBinContent(iPt+1))
#             listRawYieldUnc.append(hRaw.GetBinError(iPt+1))
#             listEffPrompt.append(hEffP.GetBinContent(iPt+1))
#             listEffPromptUnc.append(hEffP.GetBinError(iPt+1))
#             listEffFD.append(hEffF.GetBinContent(iPt+1))
#             listEffFDUnc.append(hEffF.GetBinError(iPt+1))
#             oCuts.append(iCut)

#         if systematics:
#             logger(f'Applying systematics: {systematics}', level='WARNING')
#             # Remove the loosest 3 cuts if 'minus3low' or 'minus' is in systematics
#             if systematics == 'minus3low' or systematics == 'minus3':
#                 listRawYield     = listRawYield[2:]
#                 listRawYieldUnc  = listRawYieldUnc[2:]
#                 listEffPrompt    = listEffPrompt[2:]
#                 listEffPromptUnc = listEffPromptUnc[2:]
#                 listEffFD        = listEffFD[2:]
#                 listEffFDUnc     = listEffFDUnc[2:]
#             # Remove the tightest 3 cuts if 'minus3high' or 'minus' is in systematics
#             if systematics == 'minus3high' or systematics == 'minus3':
#                 listRawYield     = listRawYield[:-3]
#                 listRawYieldUnc  = listRawYieldUnc[:-3]
#                 listEffPrompt    = listEffPrompt[:-3]
#                 listEffPromptUnc = listEffPromptUnc[:-3]
#                 listEffFD        = listEffFD[:-3]
#                 listEffFDUnc     = listEffFDUnc[:-3]
#             # Remove even-indexed elements if 'even' is in systematics
#             if 'even' in systematics:
#                 listRawYield     = [x for i, x in enumerate(listRawYield) if i % 2 != 0]
#                 listRawYieldUnc  = [x for i, x in enumerate(listRawYieldUnc) if i % 2 != 0]
#                 listEffPrompt    = [x for i, x in enumerate(listEffPrompt) if i % 2 != 0]
#                 listEffPromptUnc = [x for i, x in enumerate(listEffPromptUnc) if i % 2 != 0]
#                 listEffFD        = [x for i, x in enumerate(listEffFD) if i % 2 != 0]
#                 listEffFDUnc     = [x for i, x in enumerate(listEffFDUnc) if i % 2 != 0]
#             # Remove odd-indexed elements if 'odd' is in systematics
#             if 'odd' in systematics:
#                 listRawYield     = [x for i, x in enumerate(listRawYield) if i % 2 == 0]
#                 listRawYieldUnc  = [x for i, x in enumerate(listRawYieldUnc) if i % 2 == 0]
#                 listEffPrompt    = [x for i, x in enumerate(listEffPrompt) if i % 2 == 0]
#                 listEffPromptUnc = [x for i, x in enumerate(listEffPromptUnc) if i % 2 == 0]
#                 listEffFD        = [x for i, x in enumerate(listEffFD) if i % 2 == 0]
#                 listEffFDUnc     = [x for i, x in enumerate(listEffFDUnc) if i % 2 == 0]
#             # Remove elements randomly if 'random' is in systematics
#             if 'random' in systematics:
#                 random_bools = [gRandom.Uniform() > 0.5 for _ in range(len(listRawYield))]
#                 listRawYield     = [x for x, b in zip(listRawYield, random_bools) if b]
#                 listRawYieldUnc  = [x for x, b in zip(listRawYieldUnc, random_bools) if b]
#                 listEffPrompt    = [x for x, b in zip(listEffPrompt, random_bools) if b]
#                 listEffPromptUnc = [x for x, b in zip(listEffPromptUnc, random_bools) if b]
#                 listEffFD        = [x for x, b in zip(listEffFD, random_bools) if b]
#                 listEffFDUnc     = [x for x, b in zip(listEffFDUnc, random_bools) if b]
#             # Keep 1 element every 3 '1in3' is in systematics
#             if '1in3' in systematics:
#                 listRawYield     = [x for i, x in enumerate(listRawYield) if i % 3 == 0]
#                 listRawYieldUnc  = [x for i, x in enumerate(listRawYieldUnc) if i % 3 == 0]
#                 listEffPrompt    = [x for i, x in enumerate(listEffPrompt) if i % 3 == 0]
#                 listEffPromptUnc = [x for i, x in enumerate(listEffPromptUnc) if i % 3 == 0]
#                 listEffFD        = [x for i, x in enumerate(listEffFD) if i % 3 == 0]
#                 listEffFDUnc     = [x for i, x in enumerate(listEffFDUnc) if i % 3 == 0]
#             # Keep 1 element every 4 '1in4' is in systematics
#             if '1in4' in systematics:
#                 listRawYield     = [x for i, x in enumerate(listRawYield) if i % 4 == 0]
#                 listRawYieldUnc  = [x for i, x in enumerate(listRawYieldUnc) if i % 4 == 0]
#                 listEffPrompt    = [x for i, x in enumerate(listEffPrompt) if i % 4 == 0]
#                 listEffPromptUnc = [x for i, x in enumerate(listEffPromptUnc) if i % 4 == 0]
#                 listEffFD        = [x for i, x in enumerate(listEffFD) if i % 4 == 0]
#                 listEffFDUnc     = [x for i, x in enumerate(listEffFDUnc) if i % 4 == 0]

#         nSets = len(listRawYield)
#         logger(f'Pt: {ptMin:.1f}-{ptMax:.1f}, iPt: {iPt+1}, number of eff files: {len(listEffPrompt)}', level='INFO')
#         for i in range(len(listEffPrompt)):
#             logger(f'({oCuts[i]}, {i+1}) Eff Prompt: {listEffPrompt[i]:.6f}    Eff FD: {listEffFD[i]:.6f}    Raw Yield: {listRawYield[i]:.2f}', level='DEBUG')

#         corrYields, covMatrixCorrYields, chiSquare, matrices = \
#             GetMinimisation(listEffPrompt, listEffFD, listRawYield, listEffPromptUnc, listEffFDUnc, listRawYieldUnc)

#         hCorrYieldPrompt.SetBinContent(iPt+1, corrYields.item(0))
#         hCorrYieldPrompt.SetBinError(iPt+1, np.sqrt(covMatrixCorrYields.item(0, 0)))
#         hCorrYieldFD.SetBinContent(iPt+1, corrYields.item(1))
#         hCorrYieldFD.SetBinError(iPt+1, np.sqrt(covMatrixCorrYields.item(1, 1)))

#         for covElem in product(range(2), range(2)):
#             hCovCorrYields[covElem[0]][covElem[1]].SetBinContent(iPt+1, covMatrixCorrYields.item(covElem))
#             hCovCorrYields[covElem[0]][covElem[1]].SetBinError(iPt+1, 0.)

#         ptString = f'pT{ptMin:.1f}_{ptMax:.1f}'
#         commonString = f'{ptMin:.1f} < #it{{p}}_{{T}} < {ptMax:.1f}  GeV/#it{{c}};cut set'
#         hRawYieldsVsCut.append(TH1F(f'hRawYieldsVsCutPt_{ptString}',         f'{commonString};raw yield',           nSets, 0.5, nSets + 0.5))
#         hRawYieldsVsCutReSum.append(TH1F(f'hRawYieldsVsCutReSum_{ptString}', f'{commonString};raw yield',           nSets, 0.5, nSets + 0.5))
#         hRawYieldPromptVsCut.append(TH1F(f'hRawYieldPromptVsCut_{ptString}', f'{commonString};raw yield',           nSets, 0.5, nSets + 0.5))
#         hRawYieldFDVsCut.append(TH1F(f'hRawYieldFDVsCut_{ptString}',         f'{commonString};raw yield',           nSets, 0.5, nSets + 0.5))
#         hEffPromptVsCut.append(TH1F(f'hEffPromptVsCut_{ptString}',           f'{commonString};efficiency',          nSets, 0.5, nSets + 0.5))
#         hEffFDVsCut.append(TH1F(f'hEffFDVsCut_{ptString}',                   f'{commonString};efficiency',          nSets, 0.5, nSets + 0.5))
#         hPromptFracVsCut.append(TH1F(f'hPromptFracVsCut_{ptString}',         f'{commonString};#it{{f}}_{{prompt}}', nSets, 0.5, nSets + 0.5))
#         hFDFracVsCut.append(TH1F(f'hFDFracVsCut_{ptString}',                 f'{commonString};#it{{f}}_{{FD}}',     nSets, 0.5, nSets + 0.5))

#         SetObjectStyle(hRawYieldsVsCut[iPt],      linecolor=kBlack,     markercolor=kBlack, markerstyle=kFullCircle)
#         SetObjectStyle(hRawYieldsVsCutReSum[iPt], linecolor=kGreen+2)
#         SetObjectStyle(hRawYieldPromptVsCut[iPt], color=kRed+1,         fillcolor=kRed+1,   markerstyle=kOpenCircle, fillalpha=0.3, fillstyle=3145)
#         SetObjectStyle(hRawYieldFDVsCut[iPt],     color=kAzure+4,       fillcolor=kAzure+4, markerstyle=kOpenSquare, fillalpha=0.3, fillstyle=3154)
#         SetObjectStyle(hEffPromptVsCut[iPt],      color=kRed+1,         markerstyle=kFullCircle)
#         SetObjectStyle(hEffFDVsCut[iPt],          color=kAzure+4,       markerstyle=kFullSquare)
#         SetObjectStyle(hPromptFracVsCut[iPt],     color=kRed+1,         markerstyle=kFullCircle)
#         SetObjectStyle(hFDFracVsCut[iPt],         color=kAzure+4,       markerstyle=kFullSquare)

#         hCorrMatrixCutSets.append(TH2F(f'hCorrMatrixCutSets_{ptString}', f'{commonString};cut set', 
#                                        nSets, 0.5, nSets + 0.5, nSets, 0.5, nSets + 0.5))
        
#         for mEl in product(range(nSets), range(nSets)):
#             hCorrMatrixCutSets[iPt].SetBinContent(mEl[0]+1, mEl[1]+1, matrices['corrMatrix'].item(mEl[0], mEl[1]))

#         for iCutSet, (rawY, effP, effF, rawYunc, effPunc, effFunc) in enumerate(zip(listRawYield, listEffPrompt, listEffFD,
#                                                                                 listRawYieldUnc, listEffPromptUnc,
#                                                                                 listEffFDUnc)):
#             # efficiency
#             hEffPromptVsCut[iPt].SetBinContent(iCutSet+1, effP)
#             hEffPromptVsCut[iPt].SetBinError(iCutSet+1, effPunc)
#             hEffFDVsCut[iPt].SetBinContent(iCutSet+1, effF)
#             hEffFDVsCut[iPt].SetBinError(iCutSet+1, effFunc)

#             # raw yields (including prompt and non-prompt raw yields)
#             hRawYieldsVsCut[iPt].SetBinContent(iCutSet+1,       rawY)
#             hRawYieldsVsCut[iPt].SetBinError(iCutSet+1,         rawYunc)
#             hRawYieldPromptVsCut[iPt].SetBinContent(iCutSet+1,  corrYields.item(0) * effP)
#             hRawYieldPromptVsCut[iPt].SetBinError(iCutSet+1,    np.sqrt(covMatrixCorrYields.item(0, 0)) * effP)
#             hRawYieldFDVsCut[iPt].SetBinContent(iCutSet+1,      corrYields.item(1) * effF)
#             hRawYieldFDVsCut[iPt].SetBinError(iCutSet+1,        np.sqrt(covMatrixCorrYields.item(1, 1)) * effF)
#             hRawYieldsVsCutReSum[iPt].SetBinContent(iCutSet+1,  hRawYieldPromptVsCut[iPt].GetBinContent(iCutSet+1) +
#                                                                 hRawYieldFDVsCut[iPt].GetBinContent(iCutSet+1))

#             # prompt fraction
#             fPrompt    = effP * corrYields.item(0) / (effP * corrYields.item(0) + effF * corrYields.item(1))
#             defPdeNP   = (effP * (effP * corrYields.item(0) + effF * corrYields.item(1)) - effP**2 * corrYields.item(0)) \
#                        / (effP * corrYields.item(0) + effF * corrYields.item(1))**2
#             defPdeNF   = - effF * effP * corrYields.item(0) / (effP * corrYields.item(0) + effF * corrYields.item(1))**2
#             fPromptUnc = np.sqrt(defPdeNP**2 * covMatrixCorrYields.item(0, 0) +
#                                 defPdeNF**2 * covMatrixCorrYields.item(1, 1) +
#                                 2 * defPdeNP * defPdeNF * covMatrixCorrYields.item(1, 0))

#             # feed-down fraction
#             fFD      = effF * corrYields.item(1) / (effP * corrYields.item(0) + effF * corrYields.item(1))
#             defFdeNF = (effF * (effF * corrYields.item(1) + effP * corrYields.item(0)) - effF**2 * corrYields.item(1)) \
#                      / (effP * corrYields.item(0) + effF * corrYields.item(1))**2
#             defFdeNP = - effF * effP * corrYields.item(1) / (effP * corrYields.item(0) + effF * corrYields.item(1))**2
#             fFDUnc   = np.sqrt(defFdeNF**2 * covMatrixCorrYields.item(1, 1) +
#                             defFdeNP**2 * covMatrixCorrYields.item(0, 0) +
#                             2 * defFdeNF * defFdeNP * covMatrixCorrYields.item(1, 0))

#             hPromptFracVsCut[iPt].SetBinContent(iCutSet+1, fPrompt)
#             hPromptFracVsCut[iPt].SetBinError(iCutSet+1, fPromptUnc)
#             hFDFracVsCut[iPt].SetBinContent(iCutSet+1, fFD)
#             hFDFracVsCut[iPt].SetBinError(iCutSet+1, fFDUnc)

#         if iPt == 0:
#             legDistr = TLegend(0.45, 0.68, 0.75, 0.89)
#             legDistr.SetFillStyle(0)
#             legDistr.SetBorderSize(0)
#             legDistr.SetTextSize(0.045)

#             legEff = TLegend(0.2, 0.2, 0.4, 0.4)
#             legEff.SetFillStyle(0)
#             legEff.SetBorderSize(0)
#             legEff.SetTextSize(0.045)

#             legFrac = TLegend(0.2, 0.79, 0.4, 0.89)
#             legFrac.SetFillStyle(0)
#             legFrac.SetBorderSize(0)
#             legFrac.SetTextSize(0.045)

#             latInfo = TLatex()
#             latInfo.SetNDC()
#             latInfo.SetTextSize(0.045)
#             latInfo.SetTextFont(42)
#             latInfo.SetTextColor(1)

#             legDistr.AddEntry(hRawYieldsVsCut[iPt],      'Measured raw yield',  'lpe')
#             legDistr.AddEntry(hRawYieldPromptVsCut[iPt], 'Prompt',              'f')
#             legDistr.AddEntry(hRawYieldFDVsCut[iPt],     'Non-prompt',          'f')
#             legDistr.AddEntry(hRawYieldsVsCutReSum[iPt], 'Prompt + non-prompt', 'l')
#             legEff.AddEntry(hEffPromptVsCut[iPt],        'Prompt',              'lpe')
#             legEff.AddEntry(hEffFDVsCut[iPt],            'Non-prompt',          'lpe')
#             legFrac.AddEntry(hPromptFracVsCut[iPt],      'Prompt',              'lpe')
#             legFrac.AddEntry(hFDFracVsCut[iPt],          'Non-prompt',          'lpe')

#         cFinalResPt.append(TCanvas(f'cFinalRes_{ptString}', '', 800, 800))
#         cFinalResPt[-1].Divide(2, 2)
#         # top-left pad: correlation
#         cFinalResPt[-1].cd(1).SetRightMargin(0.14)
#         hCorrMatrixCutSets[iPt].Draw('colz text')
#         # top-right: template
#         hFrameDistr = cFinalResPt[-1].cd(2).DrawFrame(0.5, 0., nSets + 0.5, hRawYieldsVsCut[iPt].GetMaximum() * 1.2,
#                                                       f'{commonString};raw yield')
#         hFrameDistr.GetYaxis().SetDecimals()
#         hRawYieldsVsCut[iPt].Draw('same')
#         hRawYieldPromptVsCut[iPt].DrawCopy('histsame')
#         hRawYieldFDVsCut[iPt].DrawCopy('histsame')
#         hRawYieldsVsCutReSum[iPt].Draw('same')
#         legDistr.Draw()
#         #latInfo.DrawLatex(0.47, 0.65, f'#chi^{{2}} / ndf = {chiSquare:.3f}') # DO NOT TRUST CHI2 IN RUN 3
#         # bottom-left: efficiency
#         cFinalResPt[-1].cd(3).DrawFrame(0.5, hEffPromptVsCut[iPt].GetMinimum()/5, nSets + 0.5, 1., f'{commonString};efficiency')
#         cFinalResPt[-1].cd(3).SetLogy()
#         hEffPromptVsCut[iPt].DrawCopy('same')
#         hEffFDVsCut[iPt].DrawCopy('same')
#         legEff.Draw()
#         # bottom-right: fraction
#         cFinalResPt[-1].cd(4).DrawFrame(0.5, 0., nSets + 0.5, 1.8, f'{commonString};fraction')
#         hPromptFracVsCut[iPt].DrawCopy('Esame')
#         hFDFracVsCut[iPt].DrawCopy('Esame')
#         legFrac.Draw()
#         cFinalResPt[-1].Update()

#         # fill the canvas with all pt results
#         topPadIndex = iPt + 1*(1 + iPt) + 6*(iPt // 3)
#         bottomPadIndex = topPadIndex + 6
#         cFinalResAllPt.cd(topPadIndex)
#         hCorrMatrixCutSets[iPt].Draw('colz text')
#         hFrameDistrAllPt = cFinalResAllPt.cd(topPadIndex+1).DrawFrame(0.5, 0., nSets + 0.5, hRawYieldsVsCut[iPt].GetMaximum() * 1.2,
#                                     f'{commonString};raw yield')
#         hFrameDistrAllPt.GetYaxis().SetDecimals()
#         hRawYieldsVsCut[iPt].Draw('same')
#         hRawYieldPromptVsCut[iPt].DrawCopy('histsame')
#         hRawYieldFDVsCut[iPt].DrawCopy('histsame')
#         hRawYieldsVsCutReSum[iPt].Draw('same')
#         legDistr.Draw()
#         #latInfo.DrawLatex(0.47, 0.65, f'#chi^{{2}} / ndf = {chiSquare:.3f}') # DO NOT TRUST CHI2 IN RUN 3
#         # bottom-left: efficiency
#         cFinalResAllPt.cd(bottomPadIndex).DrawFrame(0.5, hEffPromptVsCut[iPt].GetMinimum()/5, nSets + 0.5, 1., f'{commonString};efficiency')
#         cFinalResAllPt.cd(bottomPadIndex).SetLogy()
#         hEffPromptVsCut[iPt].DrawCopy('same')
#         hEffFDVsCut[iPt].DrawCopy('same')
#         legEff.Draw()
#         # bottom-right: fraction
#         cFinalResAllPt.cd(bottomPadIndex+1).DrawFrame(0.5, 0., nSets + 0.5, 1.8, f'{commonString};fraction')
#         hPromptFracVsCut[iPt].DrawCopy('Esame')
#         hFDFracVsCut[iPt].DrawCopy('Esame')
#         legFrac.Draw()
#         cFinalResAllPt.Update()

#     nPtBins = hCorrYieldPrompt.GetNbinsX()
#     cCorrYield = TCanvas('cCorrYield', '', 800, 800)
#     cCorrYield.DrawFrame(hCorrYieldPrompt.GetBinLowEdge(1), 1.,
#                         hCorrYieldPrompt.GetBinLowEdge(nPtBins) + hCorrYieldPrompt.GetBinWidth(nPtBins),
#                         hCorrYieldPrompt.GetMaximum() * 1.2, ';#it{p}_{T} (GeV/#it{c});corrected yield')
#     cCorrYield.SetLogy()
#     hCorrYieldPrompt.Draw('same')
#     hCorrYieldFD.Draw('same')
#     legEff.Draw()

#     outDir = os.path.join(os.path.dirname(inputPath), 'cutVar') if not systematics else \
#              os.path.join(os.path.dirname(inputPath), f'cutVar_{systematics}')
#     os.makedirs(outDir, exist_ok=True)
#     outFileName = os.path.join(outDir, 'cutVar.root')
#     outFile = TFile(outFileName, 'recreate')
#     cCorrYield.Write()
#     hCorrYieldPrompt.Write()
#     hCorrYieldFD.Write()
#     for covElem in product(range(2), range(2)):
#         hCovCorrYields[covElem[0]][covElem[1]].Write()
#     for iPt, (ptmin, ptmax) in enumerate(zip(ptmins, ptmaxs)):
#         logger(f'Saving cut variation results for pt {ptmin:.1f}-{ptmax:.1f} GeV/c')
#         outFile.mkdir(f"pt{ptmin:.1f}_{ptmax:.1f}")
#         outFile.cd(f"pt{ptmin:.1f}_{ptmax:.1f}")
#         cFinalResPt[iPt].Write()
#         hRawYieldsVsCut[iPt].Write()
#         hRawYieldPromptVsCut[iPt].Write()
#         hRawYieldFDVsCut[iPt].Write()
#         hRawYieldsVsCutReSum[iPt].Write()
#         hEffPromptVsCut[iPt].Write()
#         hEffFDVsCut[iPt].Write()
#         hPromptFracVsCut[iPt].Write()
#         hFDFracVsCut[iPt].Write()
#         hCorrMatrixCutSets[iPt].Write()
#     outFile.Close()

#     for iPt in range(len(ptmins)):
#         if iPt == 0:
#             cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt.pdf[')
#         cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt.pdf')
#         if iPt == hRawYields[0].GetNbinsX() - 1:
#             cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt.pdf]')
#         cFinalResPt[iPt].SaveAs(f'{outDir}/FinalResPt_pt{ptmins[iPt]}_{ptmaxs[iPt]}.png')
#     cFinalResAllPt.SaveAs(f'{outDir}/FinalResAllPt.png')
#     cFinalResAllPt.SaveAs(f'{outDir}/FinalResAllPt.pdf')
