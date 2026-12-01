import argparse
import math
import os
import sys
from array import array

import yaml
import ROOT
from ROOT import TCanvas, TFile, TH1D, TLatex

work_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f"{work_dir}/../utils")
sys.path.append(f"{work_dir}/../luminosity")
from utils import logger

ROOT.gROOT.SetBatch(True)

BRANCHING_RATIOS = {"Dplus": 0.0938}
COLLISION_SYSTEMS = {
    "pp": "pp", "pO": "p#font[122]{-}O", "OO": "OO",
    "pPb": "p#font[122]{-}Pb", "PbPb": "Pb#font[122]{-}Pb",
}
DECAY_CHANNELS = {
    "Dplus": "D^{+} #rightarrow K^{#font[122]{-}}#pi^{+}#pi^{+} (and charge conj.)",
    "Dzero": "D^{0} #rightarrow K^{#font[122]{-}}#pi^{+} (and charge conj.)",
    "Dstar": "D^{*+} #rightarrow D^{0}#pi^{+} (and charge conj.)",
}
PT_TITLE = "#it{p}_{T} (GeV/#it{c})"
XSEC_TITLE = "d^{2}#sigma/(d#it{p}_{T}d#it{y}) (#mub (GeV/#it{c})^{-1})"
FRAC_TITLE = "Prompt fraction"


def draw_plot_labels(system, energy, decay_channel, rapidity, lumi_rel_unc=None):
    """Draw ALICE and analysis labels directly in NDC coordinates."""
    latex = TLatex()
    latex.SetNDC()
    latex.SetTextFont(42)

    latex_lines = [
        [0.22, 0.86, "ALICE work in progress", 0.05],
        [
            0.22, 0.82,
            f"{system}, #sqrt{{#it{{s}}_{{NN}}}} = {energy:g} TeV, 0-100% FT0C centrality",
            0.03,
        ],
        [0.24, 0.20, decay_channel, 0.025],
        [0.24, 0.23, rapidity_label(rapidity), 0.025],
    ]

    if lumi_rel_unc is not None:
        latex_lines.append([
            0.24, 0.26,
            f"Global norm. unc.: #pm {100 * float(lumi_rel_unc):.1f}%",
            0.025,
        ])

    for x, y, text, size in latex_lines:
        latex.SetTextSize(size)
        latex.DrawLatexNDC(x, y, text)

    return latex


def plot_vs_pt(
    hist, path, y_title, labels, log_y, y_range=None,
    system="OO", energy=5.36, rapidity=(-0.5, 0.5),
    lumi_rel_unc=None,
):
    set_alice_style()

    # Square canvas, without sacrificing plotting area for a separate header.
    canvas = TCanvas(f"c_{hist.GetName()}", "", 900, 900)
    canvas.SetLeftMargin(0.17)
    canvas.SetRightMargin(0.055)
    canvas.SetTopMargin(0.055)
    canvas.SetBottomMargin(0.14)
    canvas.SetTicks(1, 1)
    canvas.SetLogy(log_y)

    plot = hist.Clone(f"{hist.GetName()}_plot")
    plot.SetDirectory(0)
    plot.SetMarkerStyle(ROOT.kFullCircle)
    plot.SetMarkerSize(1.15)
    plot.SetMarkerColor(ROOT.kRed+1)
    plot.SetLineColor(ROOT.kRed+1)
    plot.SetLineWidth(2)

    if y_range is None:
        positive = [
            plot.GetBinContent(i)
            for i in range(1, plot.GetNbinsX() + 1)
            if plot.GetBinContent(i) > 0
        ]
        if not positive:
            raise ValueError(f"No positive bins in {hist.GetName()}")
        y_range = (
            (0.3 * min(positive), 100 * max(positive))
            if log_y else (0, 1.25 * max(positive))
        )

    plot.SetMinimum(y_range[0])
    plot.SetMaximum(y_range[1])

    x_axis, y_axis = plot.GetXaxis(), plot.GetYaxis()
    x_axis.SetTitle(PT_TITLE)
    y_axis.SetTitle(y_title)
    x_axis.SetTitleFont(42)
    y_axis.SetTitleFont(42)
    x_axis.SetLabelFont(42)
    y_axis.SetLabelFont(42)
    x_axis.SetTitleSize(0.047)
    y_axis.SetTitleSize(0.047)
    x_axis.SetLabelSize(0.040)
    y_axis.SetLabelSize(0.040)
    x_axis.SetTitleOffset(1.15)
    y_axis.SetTitleOffset(1.55)
    x_axis.SetNdivisions(510)
    y_axis.SetNdivisions(505)
    y_axis.SetMaxDigits(3)

    plot.Draw("PE")

    # ALICE identification: upper-left.
    latex = draw_plot_labels(
        system=system,
        energy=energy,
        decay_channel=labels[1],
        rapidity=rapidity,
        lumi_rel_unc=lumi_rel_unc if y_title == XSEC_TITLE else None,
    )

    canvas.RedrawAxis()
    canvas.Update()
    canvas.SaveAs(path)

    return canvas, plot, latex


def set_alice_style():
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetOptTitle(0)
    ROOT.gStyle.SetCanvasColor(ROOT.kWhite)
    ROOT.gStyle.SetPadColor(ROOT.kWhite)
    ROOT.gStyle.SetFrameFillColor(ROOT.kWhite)
    ROOT.gStyle.SetFrameBorderMode(0)
    ROOT.gStyle.SetCanvasBorderMode(0)
    ROOT.gStyle.SetPadBorderMode(0)
    ROOT.gStyle.SetFrameLineWidth(2)
    ROOT.gStyle.SetLineWidth(2)
    ROOT.gStyle.SetEndErrorSize(0)
    ROOT.gStyle.SetLabelFont(42, "XYZ")
    ROOT.gStyle.SetTitleFont(42, "XYZ")
    ROOT.gStyle.SetLabelSize(0.040, "XYZ")
    ROOT.gStyle.SetTitleSize(0.047, "XYZ")
    ROOT.gStyle.SetTitleOffset(1.20, "X")
    ROOT.gStyle.SetTitleOffset(1.65, "Y")
    ROOT.gStyle.SetNdivisions(510, "X")
    ROOT.gStyle.SetNdivisions(505, "Y")
    ROOT.gStyle.SetTickLength(0.025, "XYZ")
    ROOT.gStyle.SetPadTickX(1)
    ROOT.gStyle.SetPadTickY(1)


def correct_bin(inputs, delta_y, branching_ratio, lumi=None, n_evts=None):
    delta_pt = inputs["pt_max"] - inputs["pt_min"]
    denominator = delta_y * delta_pt * inputs["eff_prompt"] * branching_ratio * (float(lumi) if lumi is not None else int(n_evts))
    raw, raw_unc = inputs["raw_yield"], inputs["raw_yield_unc"]
    frac, frac_unc = inputs["frac_prompt"], inputs["frac_prompt_unc"]
    print(f"\npt_min: {inputs['pt_min']},\npt_max: {inputs['pt_max']},\nlumi: {lumi},\nn_evts: {n_evts},\ndelta_y: {delta_y},\ndelta_pt: {delta_pt},\neff_prompt: {inputs['eff_prompt']},\nbranching_ratio: {branching_ratio}, frac: {inputs['frac_prompt']},\nraw: {raw},\nraw_unc: {raw_unc}\n\n")
    if denominator <= 0 or raw == 0 or frac == 0:
        return None
    cross_section = 0.5 * frac * raw / denominator
    uncertainty = abs(cross_section) * math.hypot(raw_unc / raw, frac_unc / frac)
    return cross_section, uncertainty


def rapidity_label(window):
    low, high = map(float, window)
    return f"|#it{{y}}| < {high:g}" if abs(low + high) < 1e-9 else f"{low:g} < #it{{y}} < {high:g}"


def compute_corrected_quantities(config, is_cross_section=False, is_dndy=False):
    directory = os.path.join(config["outdir"], f"yields_{config['suffix']}")
    branching_ratio = BRANCHING_RATIOS[config["Dmeson"]]

    with open(os.path.join(directory, "luminosity.yml"), encoding="utf-8") as handle:
        lumi = yaml.safe_load(handle)
    print(f"luminosity: {lumi}, is_cross_section: {is_cross_section}, is_dndy: {is_dndy}")
    if is_cross_section:
        luminosity = float(lumi["luminosity"])
        n_evts = None
        lumi_rel_unc = lumi.get("relative_uncertainty")
        print(f"luminosity: {luminosity}, lumi_rel_unc: {lumi_rel_unc}")
    else:
        luminosity = None
        lumi_rel_unc = None
        n_evts = float(lumi["n_evts_corrected"])
        print(f"n_evts: {n_evts}")

    rapidity = config.get("rapidity", [-0.5, 0.5])
    # delta_y = 1.6
    delta_y = float(rapidity[1]) - float(rapidity[0])
    if delta_y <= 0:
        raise ValueError(f"Invalid rapidity interval: {rapidity}")

    frac_eff_file = TFile.Open(os.path.join(directory, "frac_central.root"), "READ")
    raw_file = TFile.Open(os.path.join(directory, "raw_yield_central.root"), "READ")
    if not frac_eff_file or frac_eff_file.IsZombie():
        raise OSError("Cannot open eff_central.root")
    if not raw_file or raw_file.IsZombie():
        raise OSError("Cannot open raw_yield_central.root")

    histograms = {
        name: frac_eff_file.Get(name)
        for name in ("hEffPrompt", "hEffFD", "hPromptFrac", "hFDFrac")
    }
    histograms["hRawYields"] = raw_file.Get("hRawYields")
    for name, hist in histograms.items():
        if not hist:
            raise ValueError(f"Histogram {name} not found")

    n_bins = histograms["hEffPrompt"].GetNbinsX()
    for name, hist in histograms.items():
        if hist.GetNbinsX() != n_bins:
            raise ValueError(f"Inconsistent binning for {name}")

    eff_prompt = histograms["hEffPrompt"]
    eff_fd = histograms["hEffFD"]
    frac_prompt = histograms["hPromptFrac"]
    frac_fd = histograms["hFDFrac"]
    raw_yields = histograms["hRawYields"]

    inputs_dict = {}
    for i in range(1, n_bins + 1):
        print(f"bin {i}: pt [{eff_prompt.GetXaxis().GetBinLowEdge(i):g}, {eff_prompt.GetXaxis().GetBinUpEdge(i):g})")
        inputs_dict[i] = {
            "pt_min": eff_prompt.GetXaxis().GetBinLowEdge(i),
            "pt_max": eff_prompt.GetXaxis().GetBinUpEdge(i),
            "eff_prompt": eff_prompt.GetBinContent(i),
            "eff_prompt_unc": eff_prompt.GetBinError(i),
            "eff_nonprompt": eff_fd.GetBinContent(i),
            "eff_nonprompt_unc": eff_fd.GetBinError(i),
            "frac_prompt": frac_prompt.GetBinContent(i),
            "frac_prompt_unc": frac_prompt.GetBinError(i),
            "frac_nonprompt": frac_fd.GetBinContent(i),
            "frac_nonprompt_unc": frac_fd.GetBinError(i),
            "raw_yield": raw_yields.GetBinContent(i),
            "raw_yield_unc": raw_yields.GetBinError(i),
        }

    edges = [inputs_dict[1]["pt_min"]] + [item["pt_max"] for item in inputs_dict.values()]
    print(f"pt bin edges: {edges}\n")
    hist_corrected_yields = TH1D("hCorrectedYields", "Cross section", n_bins, array("d", edges))
    hist_prompt_frac = TH1D("hPromptFraction", "Prompt fraction", n_bins, array("d", edges))
    hist_corrected_yields.SetDirectory(0)
    hist_prompt_frac.SetDirectory(0)

    results = {}
    for i, inputs in inputs_dict.items():
        label = f"pT [{inputs['pt_min']:g}, {inputs['pt_max']:g})"
        corrected = correct_bin(inputs, delta_y, branching_ratio,
                                lumi=luminosity, n_evts=n_evts)
        if corrected is None:
            logger(f"{label}: cannot correct raw yield, skipping", level="WARNING")
            continue

        cross_section, uncertainty = corrected
        print(f"i: {i}, {label}: cross section = {cross_section:.4g} +/- {uncertainty:.4g}, input: {inputs}\n\n")
        hist_corrected_yields.SetBinContent(i, cross_section)
        hist_corrected_yields.SetBinError(i, uncertainty)
        hist_prompt_frac.SetBinContent(i, inputs["frac_prompt"])
        hist_prompt_frac.SetBinError(i, inputs["frac_prompt_unc"])
        results[i] = {
            **inputs,
            "cross_section": cross_section,
            "cross_section_unc": uncertainty,
        }

        logger(
            f"{label}: f_prompt = {inputs['frac_prompt']:.3f} +/- "
            f"{inputs['frac_prompt_unc']:.3f}, cross section = "
            f"{cross_section:.4g} +/- {uncertainty:.4g}, delta_y = {delta_y:.3f}, delta_pt = {inputs['pt_max'] - inputs['pt_min']:.3f}, ",
            level="INFO",
        )

    if not results:
        raise ValueError("No pT bin could be corrected")

    out_file = TFile.Open(os.path.join(directory, "cross_section.root"), "RECREATE")
    hist_corrected_yields.Write()
    hist_prompt_frac.Write()
    out_file.Close()

    system = COLLISION_SYSTEMS.get(config.get("system", "pp"), config.get("system", "pp"))
    energy = config.get("energy_tev", 5.36)
    labels = [
        f"{system} collisions, #sqrt{{#it{{s}}_{{NN}}}} = {energy:g} TeV",
        DECAY_CHANNELS[config["Dmeson"]],
        rapidity_label(rapidity),
    ]

    xsec_labels = labels.copy()
    if lumi_rel_unc is not None:
        xsec_labels.append(
            f"Global norm. unc.: #pm {100 * float(lumi_rel_unc):.1f}%"
        )

    plot_vs_pt(
        hist_corrected_yields,
        os.path.join(directory, "cross_section.pdf"),
        XSEC_TITLE,
        labels,
        log_y=True,
        system=system,
        energy=energy,
        rapidity=rapidity,
        lumi_rel_unc=lumi_rel_unc,
    )

    plot_vs_pt(
        hist_prompt_frac,
        os.path.join(directory, "prompt_fraction.pdf"),
        FRAC_TITLE,
        labels,
        log_y=False,
        y_range=(0.0, 1.05),
        system=system,
        energy=energy,
        rapidity=rapidity,
    )

    frac_eff_file.Close()
    raw_file.Close()
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compute prompt fraction and corrected cross section"
    )
    parser.add_argument("-c", "--config", default="analysis.yml", help="Path to analysis.yml")
    parser.add_argument("-xsec", "--cross_section", action="store_true", help="Compute cross section")
    parser.add_argument("-dndy", "--dndy", action="store_true", help="Compute dN/dy")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    compute_corrected_quantities(config, is_cross_section=args.cross_section, is_dndy=args.dndy)


if __name__ == "__main__":
    main()
