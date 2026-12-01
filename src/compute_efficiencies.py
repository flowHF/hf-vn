import ROOT
from ROOT import TCanvas, TPad, TH1F, TFile, gStyle, TH1D, TLine, TLegend, gROOT
import yaml
import argparse
import os
from array import array
from ctypes import c_double
import sys
sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../utils")
from StyleFormatter import SetGlobalStyle, SetObjectStyle

SetGlobalStyle(titleoffsety=1.1, maxdigits=3, topmargin=0.1,
               bottommargin=0.4, leftmargin=0.3, rightmargin=0.15,
               labelsizey=0.04, setoptstat=0, setopttitle=0,
               setdecimals=True, titleoffsetx=0.91, titlesizex=0.05)

gROOT.SetBatch(True)

SCENARIOS = {
    'Plain': ('_noweights', '_noweights'),
    'PvContrib': ('_only_pvContrib', '_only_pvContrib'),
    'Pt': ('_only_ptD', '_only_ptB'),
    'PvContribPt': ('_pvContrib_ptD', '_pvContrib_ptB')
}

COLORS = [ROOT.kRed+2, ROOT.kBlue+3, ROOT.kOrange+10, ROOT.kAzure+2, ROOT.kGreen+2, ROOT.kMagenta+7, ROOT.kSpring+6, ROOT.kMagenta+1]

def compare_reweightings(results, ptbins, output_file):
    scenarios = list(SCENARIOS.keys())
    labels = ['No reweighting', 'PV contributors', '#it{p}_{T} reweighting',
              'PV contributors + #it{p}_{T}']

    gStyle.SetOptStat(0)
    gStyle.SetOptTitle(0)
    gStyle.SetTextFont(42)
    gStyle.SetLabelFont(42, 'XYZ')
    gStyle.SetTitleFont(42, 'XYZ')
    gStyle.SetEndErrorSize(0)

    for species in ['Prompt', 'FD']:
        hname = f'hEff{species}'
        histograms = [results[s][hname] for s in scenarios]
        ratios = []

        for i, hist in enumerate(histograms[1:], 1):
            ratio = hist.Clone(f'hRatio{species}_{scenarios[i]}')
            ratio.SetDirectory(0)
            ratio.Divide(histograms[0])
            ratio.SetMarkerColor(COLORS[i])
            ratio.SetLineColor(COLORS[i])
            ratio.SetMarkerStyle(21)
            ratio.SetMarkerSize(1)
            ratio.SetLineWidth(2)
            ratio.SetLineStyle(1)
            ratios.append(ratio)

        deviations = [
            abs(r.GetBinContent(b) - 1.) + r.GetBinError(b)
            for r in ratios
            for b in range(1, r.GetNbinsX() + 1)
            if r.GetBinContent(b) > 0
        ]
        ratio_range = max(0.10, 1.2 * max(deviations, default=0.))

        # Canvas and pads
        canvas = TCanvas(f'cEff{species}', '', 900, 1000)
        top = TPad(f'top{species}', '', 0., 0.28, 1., 1.)
        bottom = TPad(f'bottom{species}', '', 0., 0., 1., 0.28)

        top.SetLeftMargin(0.16)
        top.SetRightMargin(0.04)
        top.SetTopMargin(0.08)
        top.SetBottomMargin(0.015)

        bottom.SetLeftMargin(0.16)
        bottom.SetRightMargin(0.04)
        bottom.SetTopMargin(0.030)
        bottom.SetBottomMargin(0.34)

        top.SetTicks(1, 1)
        bottom.SetTicks(1, 1)
        top.Draw()
        bottom.Draw()

        # Efficiency panel
        top.cd()

        ymax = max(
            h.GetBinContent(b) + h.GetBinError(b)
            for h in histograms
            for b in range(1, h.GetNbinsX() + 1)
        )

        for i, hist in enumerate(histograms):
            hist.SetTitle('')
            hist.SetMinimum(0.)
            hist.SetMaximum(1.25 * ymax)
            hist.SetMarkerColor(COLORS[i])
            hist.SetLineColor(COLORS[i])
            hist.SetMarkerStyle(21)
            hist.SetMarkerSize(1)
            hist.SetLineWidth(2)
            hist.SetLineStyle(1)

        histograms[0].GetYaxis().SetTitle('Efficiency')
        histograms[0].GetYaxis().SetTitleSize(0.065)
        histograms[0].GetYaxis().SetLabelSize(0.055)
        histograms[0].GetYaxis().SetTitleOffset(1.05)
        histograms[0].GetYaxis().SetNdivisions(505)
        histograms[0].GetYaxis().SetMaxDigits(3)
        histograms[0].GetXaxis().SetLabelSize(0)
        histograms[0].GetXaxis().SetTitleSize(0)

        # PZ: markers and vertical error bars without endcaps
        for i, hist in enumerate(histograms):
            hist.Draw('PZ' if i == 0 else 'PZ SAME')

        # Legend with efficiency header
        
        legend = TLegend(0.60, 0.20, 0.80, 0.45)
        legend.SetHeader(f'{species} Efficiency', 'C')
        legend.SetNColumns(1)
        legend.SetBorderSize(0)
        legend.SetFillStyle(0)
        legend.SetTextFont(42)
        legend.SetTextSize(0.040)
        legend.SetMargin(0.18)

        for i, hist in enumerate(histograms):
            legend.AddEntry(hist, labels[i], 'lp')

        legend.Draw()

        # Ratio panel
        bottom.cd()

        frame = TH1D(f'hFrame{species}', '', len(ptbins) - 1, array('d', ptbins))
        frame.SetDirectory(0)
        frame.SetStats(0)
        frame.SetMinimum(1. - ratio_range)
        frame.SetMaximum(1. + ratio_range)

        frame.GetXaxis().SetTitle('#it{p}_{T} (GeV/#it{c})')
        frame.GetYaxis().SetTitle('Ratio to no rew.')

        frame.GetXaxis().SetTitleFont(42)
        frame.GetYaxis().SetTitleFont(42)
        frame.GetXaxis().SetLabelFont(42)
        frame.GetYaxis().SetLabelFont(42)

        frame.GetXaxis().SetTitleSize(0.135)
        frame.GetXaxis().SetLabelSize(0.115)
        frame.GetXaxis().SetTitleOffset(1.00)
        frame.GetXaxis().SetLabelOffset(0.015)

        frame.GetYaxis().SetTitleSize(0.110)
        frame.GetYaxis().SetLabelSize(0.105)
        frame.GetYaxis().SetTitleOffset(0.62)
        frame.GetYaxis().CenterTitle(True)
        frame.GetYaxis().SetNdivisions(505)

        frame.Draw('AXIS')

        unity = TLine(ptbins[0], 1., ptbins[-1], 1.)
        unity.SetLineColor(ROOT.kGray + 2)
        unity.SetLineStyle(2)
        unity.SetLineWidth(2)
        unity.Draw('SAME')

        for ratio in ratios:
            ratio.Draw('PZ SAME')

        frame.Draw('AXIS SAME')

        # Save
        canvas.cd()
        canvas.Update()

        plot_name = output_file.replace('.root', f'_{species}.pdf')
        canvas.SaveAs(plot_name)
        print(f'Saved efficiency plot: {plot_name}')

        canvas.keep_alive = [top, bottom, legend, frame, unity, *ratios]


def eval_eff(num, den):
    hnum = TH1F('hnum_tmp', '', 1, 0, 1)
    hden = TH1F('hden_tmp', '', 1, 0, 1)
    hnum.SetBinContent(1, num[0])
    hnum.SetBinError(1, num[1])
    hden.SetBinContent(1, den[0])
    hden.SetBinError(1, den[1])
    hnum.Divide(hnum, hden, 1., 1., 'B')
    result = (hnum.GetBinContent(1), hnum.GetBinError(1))
    del hnum, hden
    return result

def get_yield(hist, ptmin, ptmax):
    ax = hist.GetXaxis()
    first = ax.FindBin(ptmin + 1.e-6)
    last = ax.FindBin(ptmax - 1.e-6)
    err = ROOT.Double(0.)
    value = hist.IntegralAndError(first, last, err)
    return value, err

def get_hist_name(tag, suffix):
    return f'{tag}{suffix}'

def compute_reweighted_eff(infile, ptbins, scenario):
    prompt_suffix, fd_suffix = SCENARIOS[scenario]
    npt = len(ptbins) - 1
    output = {
        'hEffPrompt': TH1F(f'hEffPrompt_{scenario}', '', npt, array('d', ptbins)),
        'hEffFD': TH1F(f'hEffFD_{scenario}', '', npt, array('d', ptbins)),
        'hYieldPromptGen': TH1F(f'hYieldPromptGen_{scenario}', '', npt, array('d', ptbins)),
        'hYieldFDGen': TH1F(f'hYieldFDGen_{scenario}', '', npt, array('d', ptbins)),
        'hYieldPromptReco': TH1F(f'hYieldPromptReco_{scenario}', '', npt, array('d', ptbins)),
        'hYieldFDReco': TH1F(f'hYieldFDReco_{scenario}', '', npt, array('d', ptbins))
    }

    SetObjectStyle(output['hEffPrompt'], markerstyle=20, markercolor=ROOT.kOrange+1,
                   markersize=1., linecolor=ROOT.kOrange+1)
    SetObjectStyle(output['hEffFD'], markerstyle=21, linestyle=2,
                   markercolor=ROOT.kAzure+2, markersize=1., linecolor=ROOT.kAzure+2)
    SetObjectStyle(output['hYieldPromptGen'], color=ROOT.kRed+1, markerstyle=20)
    SetObjectStyle(output['hYieldFDGen'], color=ROOT.kAzure+4, markerstyle=21,
                   markersize=1.5, linewidth=2, linestyle=7)
    SetObjectStyle(output['hYieldPromptReco'], color=ROOT.kRed+1, markerstyle=20)
    SetObjectStyle(output['hYieldFDReco'], color=ROOT.kAzure+4, markerstyle=21,
                   markersize=1.5, linewidth=2, linestyle=7)

    for i, (ptmin, ptmax) in enumerate(zip(ptbins[:-1], ptbins[1:]), 1):
        pt_str = f'pt_{int(ptmin*100)}_{int(ptmax*100)}'
        names = {
            'PromptReco': f'{pt_str}/hPromptRecoPt{prompt_suffix}',
            'FDReco': f'{pt_str}/hFDRecoPt{fd_suffix}',
            'PromptGen': f'{pt_str}/hPromptGenPt{prompt_suffix}',
            'FDGen': f'{pt_str}/hFDGenPt{fd_suffix}'
        }
        hists = {key: infile.Get(name) for key, name in names.items()}

        missing = [names[key] for key, hist in hists.items() if not hist]
        if missing:
            raise RuntimeError(f'Missing histograms for {scenario}: {missing}')

        # Each directory already corresponds to one pT bin:
        # integrate the complete histogram, including underflow and overflow.
        yields = {}
        for key, hist in hists.items():
            err = c_double(0.)
            value = hist.IntegralAndError(0, hist.GetNbinsX()+1, err)
            yields[key] = (value, err.value)

        for key, hist_key in [
            ('hYieldPromptReco', 'PromptReco'),
            ('hYieldFDReco', 'FDReco'),
            ('hYieldPromptGen', 'PromptGen'),
            ('hYieldFDGen', 'FDGen')
        ]:
            output[key].SetBinContent(i, yields[hist_key][0])
            output[key].SetBinError(i, yields[hist_key][1])

        eff_prompt = eval_eff(yields['PromptReco'], yields['PromptGen'])
        eff_fd = eval_eff(yields['FDReco'], yields['FDGen'])

        output['hEffPrompt'].SetBinContent(i, eff_prompt[0])
        output['hEffPrompt'].SetBinError(i, eff_prompt[1])
        output['hEffFD'].SetBinContent(i, eff_fd[0])
        output['hEffFD'].SetBinError(i, eff_fd[1])

    return output

def compute_eff(config, input_file):
    infile = TFile.Open(input_file, 'READ')
    if not infile or infile.IsZombie():
        raise OSError(f'Cannot open input ROOT file: {input_file}')

    ptbins = config['ptbins']
    selected = config['efficiency_type']
    if selected not in SCENARIOS:
        raise ValueError(f"Unknown efficiency_type '{selected}'. Choose from {list(SCENARIOS)}")

    results = {scenario: compute_reweighted_eff(infile, ptbins, scenario) for scenario in SCENARIOS}

    #_____________________________________________________________________________________
    # Save output
    if 'central' in os.path.basename(input_file):
        out_file_name = os.path.join(os.path.dirname(input_file), os.path.basename(input_file).replace('proj', 'eff'))
    else:
        out_file_name = os.path.join(os.path.dirname(os.path.dirname(input_file)), 'effs', os.path.basename(input_file).replace('proj', 'eff'))
    os.makedirs(os.path.dirname(out_file_name), exist_ok=True)
    outfile = TFile.Open(out_file_name, 'RECREATE')
    if not outfile or outfile.IsZombie():
        raise OSError(f'Cannot create output ROOT file: {out_file_name}')

    for scenario, histograms in results.items():
        directory = outfile.mkdir(scenario)
        directory.cd()
        for hist in histograms.values():
            hist.Write()
        outfile.cd()

    # Keep the selected scenario's histograms at the top level for compatibility.
    for key, hist in results[selected].items():
        clone = hist.Clone(key)
        outfile.cd()
        clone.Write()

    for key, hist in results[selected].items():
        clone = hist.Clone(key)
        outfile.cd()
        clone.Write()

    leg = TLegend(0.6, 0.2, 0.8, 0.4)
    leg.SetTextSize(0.045)
    leg.SetFillStyle(0)
    leg.AddEntry(results[selected]['hEffPrompt'], "Prompt", "p")
    leg.AddEntry(results[selected]['hEffFD'], "Feed-down", "p")

    cEff = TCanvas('cEff', '', 800, 800)
    cEff.DrawFrame(ptbins[0], 1.e-4, ptbins[-1], 1.2, ';#it{p}_{T} (GeV/#it{c});Efficiency;')
    cEff.SetLogy()
    results[selected]['hEffPrompt'].Draw('same')
    results[selected]['hEffFD'].Draw('same')
    leg.Draw()

    out_file_name_pdf = out_file_name.replace('.root', '.pdf')
    cEff.SaveAs(out_file_name_pdf)

    compare_reweightings(results, ptbins, out_file_name)

    outfile.Close()
    infile.Close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='YAML configuration file')
    parser.add_argument('infileName', help='Input ROOT file')
    parser.add_argument("--batch", "-b", action="store_true", help="batch mode")
    args = parser.parse_args()

    with open(args.config, 'r') as yamlfile:
        config = yaml.load(yamlfile, Loader=yaml.FullLoader)

    compute_eff(config, args.infileName)

if __name__ == '__main__':
    main()
