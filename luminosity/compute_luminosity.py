"""Integrated luminosity from the data AnalysisResults.root.

    L = L_raw * (csTVX_MC / csTVX_VdM) * (N_PV_z / N_PV_chi2)

L_raw is the CBT_hadronPID row of
eventselection-run3/luminosity/hLumiTVXafterBCcutsRCT, in ub^-1.
The TVX cross sections come from lumireference.yml.
N_PV_z and N_PV_chi2 are the labelled bins of
hf-candidate-creator-3prong/hCollisions.
The result is saved as luminosity.yml in the dated analysis output folder.

Run with:

    python3 luminosity/calculate_luminosity.py -c analysis.yml
"""

import argparse
import os

import ROOT
from ROOT import TFile
import yaml

import sys
script_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f"{script_dir}/../utils/")
from utils import logger

LUMI_HIST = "eventselection-run3/luminosity/hLumiTVXafterBCcutsRCT"
RCT_LABEL = "CBT_hadronPID"
PV_Z_LABEL = "PV #it{z}"
PV_CHI2_LABEL = "PV #it{#chi}^{2}"
REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lumireference.yml")


def _bin_by_label(axis, label: str) -> int:
    for index in range(1, axis.GetNbins() + 1):
        if axis.GetBinLabel(index) == label:
            return index
    raise KeyError(label)


def calculate_luminosity(config: dict) -> dict:

    """Calculate the final TVX luminosity in ub^-1 for this collision system."""

    with open(REFERENCE, encoding="utf-8") as handle:
        reference = yaml.safe_load(handle) or {}
    ref = reference.get(config['system'])
    if not ref:
        raise ValueError(f"lumireference.yml has no entry for system '{config["system"]}'")

    COLLISIONS_HIST = f"hf-candidate-creator-{'2' if config['Dmeson'] == 'Dzero' else '3'}prong/hCollisions"

    # Retrieve the merged preprocessed AnalysisResults.root file
    # to read the luminosity and collisions histograms
    pt_bin_lumi_vals = []
    for input_cfg in config['preprocess']['inputs']:
        if input_cfg.get('savelumi'):
            for pt_min, pt_max in zip(config['ptbins'][:-1], config['ptbins'][1:]):

                pt_str = f"pt_{int(pt_min * 100)}_{int(pt_max * 100)}"
                lumi_file = TFile.Open(f"{config['outdir']}/preprocess/{pt_str}/{input_cfg['outdir']}/AnalysisResults_{pt_str}.root", "READ")
                if not lumi_file or lumi_file.IsZombie():
                    raise FileNotFoundError(f"{config['outdir']}/preprocess/{pt_str}/{input_cfg['outdir']}/AnalysisResults_{pt_str}.root")

                lumi_hist = lumi_file.Get(LUMI_HIST)
                collisions = lumi_file.Get(COLLISIONS_HIST)
                if not lumi_hist:
                    raise KeyError(LUMI_HIST)
                if not collisions:
                    raise KeyError(COLLISIONS_HIST)

                ev_sel_bin = _bin_by_label(lumi_hist.GetYaxis(), RCT_LABEL)
                raw = sum(
                    lumi_hist.GetBinContent(run_bin, ev_sel_bin)
                    for run_bin in range(1, lumi_hist.GetNbinsX() + 1)
                )
                n_pv_z = collisions.GetBinContent(_bin_by_label(collisions.GetXaxis(), PV_Z_LABEL))
                n_pv_chi2 = collisions.GetBinContent(_bin_by_label(collisions.GetXaxis(), PV_CHI2_LABEL))

                lumi_file.Close()

    cs_mc = float(ref["csTVX_MC"])
    cs_vdm = float(ref["csTVX_VdM"])
    sigma_scale = cs_mc / cs_vdm
    pvz_scale = n_pv_z / n_pv_chi2
    luminosity = raw * sigma_scale * pvz_scale
    n_evts_corrected = luminosity * float(ref["csTVX_VdM"])  # number of events in the dataset, scaled to the VdM cross section
    logger(f"L_raw {raw:.6g} ub^-1", level='INFO')
    logger(f"sigma_scale {sigma_scale:.6g}", level='INFO')
    logger(f"pvz_scale {pvz_scale:.6g}", level='INFO')
    logger(f"L {luminosity:.6g} ub^-1", level='INFO')

    luminosity = {
        "luminosity": luminosity,
        "n_evts_corrected": n_evts_corrected,
        "luminosity_unit": "ub^-1",
        "luminosity_raw": raw,
        "sigma_scale": sigma_scale,
        "pvz_scale": pvz_scale,
        "n_pv_z": n_pv_z,
        "n_pv_chi2": n_pv_chi2,
        "csTVX_MC": cs_mc,
        "csTVX_VdM": cs_vdm,
        "relative_uncertainty": float(ref["csTVX_VdM_err"]),
    }

    # Save to yaml
    path = os.path.join(config['outdir'], f"yields_{config['suffix']}/luminosity.yml")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(luminosity, handle, sort_keys=False)
    logger(f"Wrote luminosity to {path}", level='INFO')
    return luminosity


def main():
    parser = argparse.ArgumentParser(description="Integrated luminosity from the data file")
    parser.add_argument("-c", "--config", default="analysis.yml", help="Path to analysis.yml")
    args = parser.parse_args()

    # Load and copy the configuration file
    with open(args.config, 'r') as cfgFlow:
        config = yaml.safe_load(cfgFlow)

    logger("Calculating luminosity...", level='INFO')

    luminosity = calculate_luminosity(config)
    logger(f"Luminosity {luminosity['luminosity']:.6g} {luminosity['luminosity_unit']}", level='INFO')


if __name__ == "__main__":
    main()
