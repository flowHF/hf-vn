'''
python script for the computation of the fractions of prompt and feed-down D for all cutset
the output is saved in the input efficiency directory
run: python ComputeDataDrivenFraction.py --inputdir path/to/input --outputdir path/to/output --suffix text
'''

import argparse
import yaml
import os
import sys
script_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(script_dir, '..', 'utils'))
from utils import logger
from frac_utils import GetPromptFDFractionCutSet  # pylint: disable=import-error,no-name-in-module # pyignore # type: ignore
from load_utils import load_cutVar_histos, load_eff_histos, load_root_files
from ROOT import TFile, TH1, TCanvas, TLegend, gROOT, kRed, kBlue  # pylint: disable=import-error,no-name-in-module # pyignore # type: ignore
from StyleFormatter import SetGlobalStyle # pylint: disable=import-error,no-name-in-module # pyignore # type: ignore

TH1.AddDirectory(False)

def data_driven_frac(outFileName, hEffPrompt, hEffFD, \
                     hPromptFrac, hFDFrac, hPromptFracCorr, hFDFracCorr, \
                     hCorrYieldPrompt, hCorrYieldFD, hCovPromptPrompt, hCovPromptFD, hCovFDFD,
                     multitrial_dir=None):

    if multitrial_dir is not None:
        pt_min_times_100, pt_max_times_100 = multitrial_dir.split('_')[-2:]
        pt_min = float(pt_min_times_100) / 100.
        pt_max = float(pt_max_times_100) / 100.
        pt_bin_ref = hEffPrompt.GetXaxis().FindBin((pt_min + pt_max) / 2.)

    for iPt in range(hEffPrompt.GetNbinsX()):
        ptMin = hEffPrompt.GetBinLowEdge(iPt+1)
        ptMax = ptMin+hEffPrompt.GetBinWidth(iPt+1)
        ptCent = hEffPrompt.GetBinCenter(iPt+1)
        effAccPrompt = hEffPrompt.GetBinContent(iPt+1)
        effAccFD = hEffFD.GetBinContent(iPt+1)
        effAccPromptUnc = hEffPrompt.GetBinError(iPt+1)
        effAccFDUnc = hEffFD.GetBinError(iPt+1)

        if multitrial_dir is None:
            pt_bin_ref = iPt + 1

        corrYieldPrompt = hCorrYieldPrompt.GetBinContent(pt_bin_ref)
        corrYieldFD = hCorrYieldFD.GetBinContent(pt_bin_ref)
        covPromptPrompt = hCovPromptPrompt.GetBinContent(pt_bin_ref)
        covPromptFD = hCovPromptFD.GetBinContent(pt_bin_ref)
        covFDFD = hCovFDFD.GetBinContent(pt_bin_ref)

        fracPromptFD, uncFracPromptFD = GetPromptFDFractionCutSet(effAccPrompt, effAccFD, corrYieldPrompt, corrYieldFD,
                                                                  covPromptPrompt, covFDFD, covPromptFD)

        fracPromptFDcorr, uncFracPromptFDcorr = GetPromptFDFractionCutSet(1., 1., corrYieldPrompt, corrYieldFD,
                                                                          covPromptPrompt, covFDFD, covPromptFD)

        hPromptFrac.SetBinContent(iPt+1, fracPromptFD[0])
        hPromptFrac.SetBinError(iPt+1, uncFracPromptFD[0])
        hFDFrac.SetBinContent(iPt+1, fracPromptFD[1])
        hFDFrac.SetBinError(iPt+1, uncFracPromptFD[1])
        hPromptFracCorr.SetBinContent(iPt+1, fracPromptFDcorr[0])
        hPromptFracCorr.SetBinError(iPt+1, uncFracPromptFDcorr[0])
        hFDFracCorr.SetBinContent(iPt+1, fracPromptFDcorr[1])
        hFDFracCorr.SetBinError(iPt+1, uncFracPromptFDcorr[1])

    SetGlobalStyle(padleftmargin=0.18, padbottommargin=0.14)

    legFrac = TLegend(0.2, 0.84, 0.4, 0.94)
    legFrac.SetBorderSize(0)
    legFrac.SetFillStyle(0)
    legFrac.SetTextSize(0.045)
    legFrac.AddEntry(hPromptFrac, 'Prompt', 'p')
    legFrac.AddEntry(hFDFrac, 'Non-prompt', 'p')

    legEff = legFrac.Clone('legEff')
    legEff.SetY1(0.2)
    legEff.SetY2(0.4)

    ptMin = hPromptFrac.GetBinLowEdge(1)
    cFrac = TCanvas('cFrac', '', 800, 800)
    cFrac.DrawFrame(ptMin, 0., ptMax, 1.2, ';#it{p}_{T} (GeV/#it{c}); fraction')
    hPromptFrac.SetLineColor(kRed)
    hPromptFrac.Draw('same')
    hFDFrac.SetLineColor(kBlue)
    hFDFrac.Draw('same')
    legFrac.Draw()
    cFrac.Update()

    cFracCorrFrac = TCanvas('cFracCorrFrac', '', 800, 800)
    cFracCorrFrac.DrawFrame(ptMin, 0., ptMax, 1.2, ';#it{p}_{T} (GeV/#it{c}); corrected fraction')
    hPromptFracCorr.SetLineColor(kRed)
    hPromptFracCorr.Draw('same')
    hFDFracCorr.SetLineColor(kBlue)
    hFDFracCorr.Draw('same')
    legFrac.Draw()
    cFracCorrFrac.Update()

    cEff = TCanvas('cEff', '', 800, 800)
    cEff.DrawFrame(ptMin, 1.e-4, ptMax, 1., ';#it{p}_{T} (GeV/#it{c}); (Acc#times#font[152]{e})')
    cEff.SetLogy()
    hEffPrompt.SetLineColor(kRed)
    hEffPrompt.Draw('same')
    hEffFD.SetLineColor(kBlue)
    hEffFD.Draw('same')
    legEff.Draw()
    cEff.Update()

    outFile = TFile(outFileName, 'recreate')
    hEffPrompt.Write()
    hEffFD.Write()
    hPromptFrac.Write()
    hFDFrac.Write()
    hPromptFracCorr.Write()
    hFDFracCorr.Write()
    cFrac.Write()
    cFracCorrFrac.Write()
    cEff.Write()
    outFile.Close()

def main_data_driven_frac(cutVarFile, effPath, inputType, batch=False, outputDir='', multitrial_dir=None):

    if batch:
        gROOT.SetBatch()

    if inputType == "vns":
        hEffPrompts, hEffFDs, hPromptFracs, hFDFracs, hPromptFracCorrs, hFDFracCorrs = load_eff_histos(load_root_files(effPath, 'eff_'))
        outputDir = os.path.join(os.path.dirname(effPath), 'frac') if outputDir == '' else f"{outputDir}/frac"
    else:
        hEffPrompts, hEffFDs, hPromptFracs, hFDFracs, hPromptFracCorrs, hFDFracCorrs = load_eff_histos(load_root_files(effPath, 'eff_', 'central.root'))

    hCorrYieldPrompt, hCorrYieldFD, hCovPromptPrompt, hCovPromptFD, hCovFDFD = load_cutVar_histos(cutVarFile)
    logger(f'Output directory: {outputDir}', level='INFO')
    os.makedirs(outputDir, exist_ok=True)
    for iFile in range(len(hEffPrompts)):
        outFilePath = os.path.join(outputDir, f'frac_{iFile:02}.root') if inputType == "vns" else os.path.join(outputDir, 'frac_central.root')
        data_driven_frac(
            outFilePath,
            hEffPrompts[iFile],
            hEffFDs[iFile],
            hPromptFracs[iFile],
            hFDFracs[iFile],
            hPromptFracCorrs[iFile],
            hFDFracCorrs[iFile],
            hCorrYieldPrompt,
            hCorrYieldFD,
            hCovPromptPrompt,
            hCovPromptFD,
            hCovFDFD,
            multitrial_dir
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Arguments')
    parser.add_argument("cutVarFile", metavar="text",
                        help="path to the cut variation file")
    parser.add_argument("effPath", metavar="text",
                        help="path to the efficiency file")
    parser.add_argument("--outputdir", "-o", metavar="text", default='',
                        help="output directory (used for systematics)", required=False)
    parser.add_argument("--multitrial_dir", '-md', metavar="dummy_folder",
                        help="path to the multitrial directory", required=False)
    parser.add_argument("--corrected_yields", "-corr_yields", action="store_true",
                        help="Produce yml files for correlated cuts")
    parser.add_argument("--batch", '-b', action='store_true',
                        help="run in batch mode")
    args = parser.parse_args()

    main_data_driven_frac(
        cutVarFile=args.cutVarFile,
        effPath=args.effPath,
        inputType="yields" if args.corrected_yields else "vns",
        batch=args.batch,
        outputDir=args.outputdir,
        multitrial_dir= None if args.multitrial_dir == "dummy_folder" else args.multitrial_dir
    )
