'''
Script for the computation of pT shape weights
run: 
python ./compute_pv_contrib_weights.py \
        <cfg>
'''
import os
import sys
import argparse
import yaml
from ROOT import TFile, TCanvas, TLegend  # pylint: disable=import-error,no-name-in-module
from ROOT import kBlack, kRed, kAzure # pylint: disable=import-error,no-name-in-module
work_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append('../')
sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../utils")
from utils import logger, make_dir_root_file
from data_model import get_pt_preprocessed_sparses
from StyleFormatter import SetObjectStyle     #pylint: disable=wrong-import-position,import-error
sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../src")
from pre_process import get_inputs_sparse, get_input_paths  #pylint: disable=wrong-import-position,import-error


def compute_pv_contrib_weights(cfg, for_corr_yields):

    # load input cfguration
    with open(cfg, 'r') as ymlCfgFile:
        cfg = yaml.load(ymlCfgFile, yaml.FullLoader)

    cfg_pt_weights = cfg['pvContribWeights']

    out_dir = cfg_pt_weights.get('output_dir', f"{cfg['outdir']}/pv_contrib_weights")
    os.makedirs(out_dir, exist_ok=True)

    out_file = TFile.Open(f"{out_dir}/pv_contrib_weights.root", "RECREATE")

    # Retrieve the pv weights distributions for all pt bins, data and MC
    pv_histos = {
        'Data': None,
        'RecoPrompt': None,
        'RecoFD': None,
        'AllReco': None,
    }
    for pt_min, pt_max in zip(cfg['ptbins'][:-1], cfg['ptbins'][1:]):
        pt_str = f"pt_{int(pt_min*100)}_{int(pt_max*100)}"

        sparse_data, sparses_reco, sparses_gen, axes = \
            get_pt_preprocessed_sparses(cfg, pt_str, "Data" if for_corr_yields else "FlowSp",
                                        operations={'proj_data': True, 'proj_mc': True})

        print(f"sparse_data: {sparse_data}")

        pv_histos[pt_str] = {}
        pv_histos[pt_str]['Data'] = sparse_data['Data'].Projection(axes['Data']['PvContributors'])
        pv_histos[pt_str]['RecoPrompt'] = sparses_reco['RecoPrompt'].Projection(axes['RecoPrompt']['PvContributors'])
        pv_histos[pt_str]['RecoFD'] = sparses_reco['RecoFD'].Projection(axes['RecoFD']['PvContributors'])
        logger(f"Retrieved pv contrib histograms for pt bin {pt_str}", "INFO")

        # Apply rebinning if requested
        if 'rebin' in cfg_pt_weights:
            rebin = cfg_pt_weights['rebin']
            pv_histos[pt_str]['Data'].Rebin(rebin)
            pv_histos[pt_str]['RecoPrompt'].Rebin(rebin)
            pv_histos[pt_str]['RecoFD'].Rebin(rebin)

        if pv_histos['Data'] is None:
            pv_histos['Data'] = pv_histos[pt_str]['Data'].Clone(f"pv_contrib_data_{pt_str}")
            pv_histos['RecoPrompt'] = pv_histos[pt_str]['RecoPrompt'].Clone(f"pv_contrib_reco_prompt_{pt_str}")
            pv_histos['RecoFD'] = pv_histos[pt_str]['RecoFD'].Clone(f"pv_contrib_reco_fd_{pt_str}")
            pv_histos['AllReco'] = pv_histos[pt_str]['RecoPrompt'].Clone(f"pv_contrib_all_reco_{pt_str}")
            pv_histos['AllReco'].Add(pv_histos[pt_str]['RecoFD'])
        else:
            pv_histos['Data'].Add(pv_histos[pt_str]['Data'])
            pv_histos['RecoPrompt'].Add(pv_histos[pt_str]['RecoPrompt'])
            pv_histos['RecoFD'].Add(pv_histos[pt_str]['RecoFD'])
            pv_histos['AllReco'].Add(pv_histos[pt_str]['RecoPrompt'])
            pv_histos['AllReco'].Add(pv_histos[pt_str]['RecoFD'])

        # Select high-stat bins
        if pt_min in (3.0, 3.5):

            # Check that the data PV contributors distribution does not
            # change when progressively tighter BDT bkg score cuts are 
            # applied, i.e. enhancing the events with signal
            pv_histos_vs_bkg = {'Data': {}, 'RecoPrompt': {}, 'RecoFD': {}}
            bkg_axis_data = sparse_data['Data'].GetAxis(axes['Data']['ScoreBkg'])
            bkg_axis_reco_prompt = sparses_reco['RecoPrompt'].GetAxis(axes['RecoPrompt']['ScoreBkg'])
            bkg_axis_reco_fd = sparses_reco['RecoFD'].GetAxis(axes['RecoFD']['ScoreBkg'])
            for i_bkg_bin in range(1, bkg_axis_data.GetNbins(), 5):
                sparse_data['Data'].GetAxis(axes['Data']['ScoreBkg']).SetRange(i_bkg_bin+5, i_bkg_bin+5)
                sparses_reco['RecoPrompt'].GetAxis(axes['RecoPrompt']['ScoreBkg']).SetRange(i_bkg_bin+5, i_bkg_bin+5)
                sparses_reco['RecoFD'].GetAxis(axes['RecoFD']['ScoreBkg']).SetRange(i_bkg_bin+5, i_bkg_bin+5)
                pv_histos_vs_bkg['Data'][i_bkg_bin] = sparse_data['Data'].Projection(axes['Data']['PvContributors'])
                pv_histos_vs_bkg['RecoPrompt'][i_bkg_bin] = sparses_reco['RecoPrompt'].Projection(axes['RecoPrompt']['PvContributors'])
                pv_histos_vs_bkg['RecoFD'][i_bkg_bin] = sparses_reco['RecoFD'].Projection(axes['RecoFD']['PvContributors'])
            bkg_axis_data.SetRange(0, 0)
            bkg_axis_reco_prompt.SetRange(0, 0)
            bkg_axis_reco_fd.SetRange(0, 0)

            # Draw a canva comparing the distributions
            for source in ['Data', 'RecoPrompt', 'RecoFD']:
                c = TCanvas(f"c_pv_contrib_vs_bkg_{pt_str}", f"c_pv_contrib_vs_bkg_{pt_str}", 800, 600)
                c.SetLogy()
                leg = TLegend(0.6, 0.6, 0.9, 0.9)
                leg.SetBorderSize(0)
                leg.SetFillStyle(0)
                make_dir_root_file(f"{source}/bkg_scan/{pt_str}", out_file)
                out_file.cd(f"{source}/bkg_scan/{pt_str}")
                for i_bkg_bin, histo in pv_histos_vs_bkg[source].items():
                    if histo.Integral() == 0:
                        logger(f"Warning: pv contrib histogram for bkg bin {i_bkg_bin} is empty, skipping", "WARNING")
                        continue
                    histo.Scale(1./histo.Integral())
                    SetObjectStyle(histo, color=kBlack if i_bkg_bin == 0 else kRed if i_bkg_bin == 1 else kAzure + i_bkg_bin - 2)
                    histo.Draw("same" if i_bkg_bin > 0 else "")
                    leg.AddEntry(histo, f"ScoreBkg bin {i_bkg_bin}", "l")

                    histo.Write(f"{source}_pv_contrib_vs_bkg_{pt_str}_bkgbin_{i_bkg_bin}")
                leg.Draw()
                c.SaveAs(f"{out_dir}/pv_contrib_vs_bkg_{pt_str}_{source}.pdf")

    # For each source (Data, MC prompt, MC FD), normalize the histograms
    # and compare across pt bins to check if the shapes are compatible
    os.makedirs(out_dir, exist_ok=True)
    for source in ['Data', 'RecoPrompt', 'RecoFD']:
        out_file.cd()
        make_dir_root_file(source, out_file)
        c = TCanvas(f"c_{source}", f"c_{source}", 800, 600)
        c.SetLogy()
        leg = TLegend(0.6, 0.6, 0.9, 0.9)
        leg.SetBorderSize(0)
        leg.SetFillStyle(0)
        for i_pt_bin, (pt_min, pt_max) in enumerate(zip(cfg['ptbins'][:-1], cfg['ptbins'][1:])):
            pt_str = f"pt_{int(pt_min*100)}_{int(pt_max*100)}"
            histo = pv_histos[pt_str][source]
            histo.Scale(1./histo.Integral())
            SetObjectStyle(histo, color=kBlack if i_pt_bin == 0 else kRed if i_pt_bin == 1 else kAzure + i_pt_bin - 2)
            histo.Draw("same" if i_pt_bin > 0 else "")
            leg.AddEntry(histo, f"{pt_min:.1f} < pT < {pt_max:.1f} GeV/c", "l")
            out_file.cd(source)
            histo.Write(f"{source}_{pt_str}")
        leg.Draw()
        c.SaveAs(f"{out_dir}/pv_contrib_{source}.pdf")

    # Now compute the pv contrib weights using the summed histograms
    out_file.cd()
    pv_histos['Data'].Scale(1./pv_histos['Data'].Integral())
    pv_histos['Data'].Write('pv_contrib_data')
    pv_histos['RecoPrompt'].Scale(1./pv_histos['RecoPrompt'].Integral())
    pv_histos['RecoPrompt'].Write('pv_contrib_reco_prompt')
    pv_histos['RecoFD'].Scale(1./pv_histos['RecoFD'].Integral())
    pv_histos['RecoFD'].Write('pv_contrib_reco_fd')
    pv_histos['AllReco'].Scale(1./pv_histos['AllReco'].Integral())
    pv_histos['AllReco'].Write('pv_contrib_all_reco')
    
    pv_histos['WeightsPrompt'] = pv_histos['Data'].Clone('pv_contrib_weights_prompt')
    pv_histos['WeightsPrompt'].Divide(pv_histos['RecoPrompt'])
    pv_histos['WeightsPrompt'].Write('pv_contrib_weights_prompt')
    pv_histos['WeightsFD'] = pv_histos['Data'].Clone('pv_contrib_weights_fd')
    pv_histos['WeightsFD'].Divide(pv_histos['RecoFD'])
    pv_histos['WeightsFD'].Write('pv_contrib_weights_fd')
    pv_histos['WeightsInclusive'] = pv_histos['Data'].Clone('pv_contrib_weights_inclusive')
    pv_histos['WeightsInclusive'].Divide(pv_histos['AllReco'])
    pv_histos['WeightsInclusive'].Write('pv_contrib_weights_inclusive')
    
    out_file.Close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments')
    parser.add_argument("cfg", type=str, help="config file")
    parser.add_argument("--corrected_yields", "-corr_yields", action="store_true",
                        help="Produce yml files for correlated cuts")
    args = parser.parse_args()

    compute_pv_contrib_weights(args.cfg, for_corr_yields=args.corrected_yields)
