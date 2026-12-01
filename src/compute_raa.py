'''
python script for the computation of the nuclear modification factor of prompt or non-prompt D mesons
run: python ComputeDataDrivenRaa.py corrYieldFile.root ppCrossSecFile.root outFile.root
                                    [--centrality] [--batch]
'''

import sys
import argparse
import numpy as np

from ROOT import gROOT, TFile, TGraphErrors, TCanvas, TLine # pylint: disable=import-error,no-name-in-module

import os
script_dir = os.path.dirname(os.path.realpath(__file__))
os.sys.path.append(os.path.join(script_dir, '..', 'utils'))
from StyleFormatter import SetGlobalStyle, SetObjectStyle, GetROOTColor

parser = argparse.ArgumentParser(description='Arguments to pass')
parser.add_argument('corrYieldFileName', metavar='text', default='corrYieldFile.root',
                    help='root file with corrected yields')
parser.add_argument('ppCrossSecFileName', metavar='text', default='ppCrossSecFile.root',
                    help='root file with pp reference cross section')
parser.add_argument('outFileName', metavar='text', default='outFile.root', help='root output file name')
parser.add_argument('--system', metavar='text', default='OO', help='system (OO)')
parser.add_argument('--energy', metavar='text', default='5.36', help='energy (5.36)')
parser.add_argument('--centrality', metavar='text', default='0100', help='centrality class (0100)')
parser.add_argument("--batch", action='store_true', help='suppress video output', default=False)
args = parser.parse_args()

if args.energy != '5.36':
    print('ERROR: Only 5.36 TeV energy implemented! Exit')
    sys.exit()

if args.system != 'OO':
    print('ERROR: Only OO system implemented! Exit')
    sys.exit()

#values from https://arxiv.org/pdf/2507.05853
if args.centrality == '0100':
    taa = 0.197 # 0.188 # 1 / mbarn
    taaUnc = 0.168
else:
    print('ERROR: Only 0-100 centrality class is implemented! Exit')
    sys.exit()

# load input file
corrYieldFile = TFile.Open(args.corrYieldFileName)
hCorrYieldIon =  corrYieldFile.Get('hCorrectedYields')
hCorrYieldIon.SetName('hCorrYieldIon')
# gCorrYieldPbPbSystTot = corrYieldFile.Get('gCorrYieldSystTot')
# gCorrYieldPbPbSystTot.SetName('gCorrYieldSystTotPbPb')
# systErrPbPb = corrYieldFile.Get('AliHFSystErr')
# systErrPbPb.SetName('AliHFSystErrPbPb')

ppCrossSecFile = TFile.Open(args.ppCrossSecFileName)
hCrossSectionReference = ppCrossSecFile.Get('hCrossSection')
hCrossSectionReference.SetName('hCrossSectionReference')
# gCrossSectionPPSystTot = ppCrossSecFile.Get('gCrossSectionSystTot')
# gCrossSectionPPSystTot.SetName('gCrossSectionSystTotPP')
# gCrossSectionPPSystLumi = ppCrossSecFile.Get('gCrossSectionSystLumi')
# systErrPP = ppCrossSecFile.Get('AliHFSystErr')
# systErrPP.SetName('AliHFSystErrPP')

# TODO: improve protection checking the limits of the bins besides the number
if hCorrYieldIon.GetNbinsX() != hCrossSectionReference.GetNbinsX():
    print('ERROR: inconsistent number of bins in input objects! Exit')
    sys.exit()

hRaa = hCorrYieldIon.Clone('hRaa')
hRaa.SetTitle(';#it{p}_{T} (GeV/#it{c}); #it{R}_{AA}')
hRaa.Divide(hCrossSectionReference)
hRaa.Scale(1.e3 / taa) #convert Taa to 1 / ub

# Print bin contents
for iPt in range(hRaa.GetNbinsX()):
    ptCent = hRaa.GetBinCenter(iPt+1)
    raa = hRaa.GetBinContent(iPt+1)
    print(f'pt: {ptCent:.2f} GeV/c, Raa: {raa:.3f}')

# gRaaSystTot = TGraphErrors(0)
# gRaaSystTot.SetName('gRaaSystTot')
# gRaaSystTot.SetTitle(';#it{p}_{T} (GeV/#it{c}); #it{R}_{AA}')
# SetObjectStyle(gRaaSystTot, color=GetROOTColor('kBlack'), fillstyle=0)
# gRaaSystTaa = TGraphErrors(0)
# gRaaSystTaa.SetName('gRaaSystTaa')
# gRaaSystTaa.SetTitle('Taa syst. unc.;;')
# gRaaSystTaa.SetPoint(0, 1., 1.)
# gRaaSystTaa.SetPointError(0, 0.4, taaUnc / taa)
# SetObjectStyle(gRaaSystTaa, color=GetROOTColor('kBlue'), fillstyle=0)
# gRaaSystNorm = TGraphErrors(0)
# gRaaSystNorm.SetName('gRaaSystNorm')
# gRaaSystNorm.SetTitle('Normalization syst. unc. (pp norm. + Taa);;')
# gRaaSystNorm.SetPoint(0, 1., 1.)
# gRaaSystNorm.SetPointError(0, 0.4, np.sqrt((taaUnc / taa)**2 + gCrossSectionPPSystLumi.GetErrorY(0)**2))
# SetObjectStyle(gRaaSystNorm, color=GetROOTColor('kAzure+4'), fillstyle=0)

# for iPt in range(hRaa.GetNbinsX()):
#     ppValue = hCrossSectionReference.GetBinContent(iPt+1)
#     # ppSystUnc = gCrossSectionPPSystTot.GetErrorY(iPt)
#     ionValue = hCorrYieldIon.GetBinContent(iPt+1)
#     # ionSystUnc = gCorrYieldPbPbSystTot.GetErrorY(iPt)

#     raa = hRaa.GetBinContent(iPt+1)
#     relRaaSystUnc = 0.0 # np.sqrt((ppSystUnc / ppValue)**2 + (ionSystUnc / ionValue)**2)
#     ptCent = hRaa.GetBinCenter(iPt+1)

#     gRaaSystTot.SetPoint(iPt, ptCent, raa)
#     gRaaSystTot.SetPointError(iPt, 0.4, relRaaSystUnc * raa)

gROOT.SetBatch(args.batch)
SetGlobalStyle(padleftmargin=0.18, padbottommargin=0.14)

cRaa = TCanvas('cRaa', '', 700, 800)
# hRaa.GetYaxis().SetRangeUser(0., 2.)
hRaa.Draw()
# gRaaSystTot.Draw('2')
line = TLine(hRaa.GetXaxis().GetXmin(), 1., hRaa.GetXaxis().GetXmax(), 1.)
line.SetLineColor(GetROOTColor('kBlack'))
line.SetLineStyle(9)
line.SetLineWidth(2)
line.Draw("same")
cRaa.Update()

outFile = TFile(args.outFileName, 'recreate')
hRaa.Write()
# gRaaSystTot.Write()
# gRaaSystNorm.Write()
# gRaaSystTaa.Write()
hCorrYieldIon.Write()
# gCorrYieldPbPbSystTot.Write()
hCrossSectionReference.Write()
# gCrossSectionPPSystTot.Write()
cRaa.Write()
# systErrPbPb.Write()
# systErrPP.Write()
outFile.Close()
