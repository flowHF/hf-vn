'''
Script to project the MC distributions and apply the pt weights from the AnRes.root of Dtask
python3 proj_thn.py config_flow.yml --cutsetConfig config_cutset.yml [-c --correlated]
If the last argument is not provided, the script will project the combined cutsets.
'''
import ROOT
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import yaml
import argparse
import sys
import os
import glob
import numpy as np
from pathlib import Path
from functools import partial
from ROOT import TFile, TObject, TH1F
from alive_progress import alive_bar
from scipy.interpolate import make_interp_spline
sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../utils")
from data_model import get_pt_preprocessed_sparses
from utils import get_vn_versus_mass, profile_mass_sp, make_dir_root_file, logger, get_centrality_bins, get_ese_band_label
from mc_reweighting import proj_mc

ROOT.TH1.AddDirectory(False)

def proj_multitrial(config, multitrial_folder, workers, resolution):

    pt_bin_label = Path(multitrial_folder).name
    logger(f"Processing multitrial projections for pt bin {pt_bin_label} ...", level='INFO')

    # Load default cutsets
    cutset_dir = f"{config['outdir']}/vn_extr_{config['suffix']}_combined/cutsets"
    default_cutsets = [f"{cutset_dir}/{f}" for f in os.listdir(cutset_dir) if f.endswith('.yml')]
    # Load Mass and MassSp histos from the default cases
    default_histos = {}
    for default_cutset in default_cutsets:
        suffix = os.path.basename(default_cutset).replace(".yml", "").replace("cutset_", "")
        default_proj = TFile.Open(default_cutset.replace(".yml", ".root").replace("cutset", "proj"), "READ")
        default_histos[suffix] = {}
        default_histos[suffix]['Mass'] = default_proj.Get(f"{pt_bin_label}/hMassData")
        default_histos[suffix]['MassSp'] = default_proj.Get(f"{pt_bin_label}/hMassSpData")
        default_proj.Close()

    def process_cutset(multitrial_dir, default_cutsets, pt_bin_label, resolution):
        trial_number = Path(multitrial_dir).name.replace("trial_", "")

        with open(f"{multitrial_dir}/config_trial_{trial_number}.yml") as f:
            config_trial = yaml.safe_load(f)
        for i_cutset, default_cutset in enumerate(default_cutsets):
            suffix = Path(default_cutset).stem.replace("cutset_", "")
            default_proj = TFile.Open(default_cutset.replace(".yml",".root").replace("cutset","proj"))

            hMass = default_proj.Get(f"{pt_bin_label}/hMassData")
            hMass.SetDirectory(0)
            hMassSp = default_proj.Get(f"{pt_bin_label}/hMassSpData")
            hMassSp.SetDirectory(0)

            output_dir = f"{multitrial_dir}/projs"
            os.makedirs(output_dir, exist_ok=True)

            output_file = TFile.Open(f"{output_dir}/proj_{suffix}.root","RECREATE")
            output_file.mkdir(pt_bin_label)
            output_file.cd(pt_bin_label)

            hMass.Write("hMassData")
            hist_vn_vs_mass = profile_mass_sp(
                hMassSp,
                config_trial['projections']['VnVsMassBins'][0],
                resolution
            )
            hist_vn_vs_mass.Write("hVnVsMassData")

            output_file.Close()
            default_proj.Close()

            del hMass, hMassSp, hist_vn_vs_mass

        logger(f"[{trial_number}] Completed projections!", level='INFO')

    # Parallel execution
    multitrial_dirs = [
        d for d in glob.glob(f"{multitrial_folder}/trials/*")
        if os.path.isdir(d) and glob.glob(f"{d}/config_trial_*.yml")
    ]
    # Sort by trial number
    multitrial_dirs.sort(key=lambda x: int(Path(x).name.replace("trial_", "")))
    print(f"Found {len(multitrial_dirs)} multitrial directories in {multitrial_folder}/trials/")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        executor.map(
            partial(
                process_cutset,
                default_cutsets=default_cutsets,
                pt_bin_label=pt_bin_label,
                resolution=resolution
            ),
            multitrial_dirs
        )

def proj_data(i_bin, sparse, axes, resolution, proj_cfg, sparse_type, writeopt):

    proj_vars = list(proj_cfg.get('ProjVars', []))
    mandatory_vars = ['Mass', 'Sp'] if sparse_type == 'FlowSp' else ['Mass']
    for var in mandatory_vars:
        if var not in proj_vars:
            proj_vars.append(var)
    print(f"sparse_type: {sparse_type}, proj_vars: {proj_vars}")
    proj_axes = [axes[sparse_type][var] for var in proj_vars]

    for var, ax in zip(proj_vars, proj_axes):
        hist_var = sparse.Projection(ax)
        print(f"Projected {var} for sparse_type {sparse_type} in bin {i_bin}: {hist_var.GetName()}")
        hist_var.Write(f'h{var.capitalize()}Data', writeopt)

    if sparse_type == 'FlowSp':
        hist_vn_sp = get_vn_versus_mass(sparse, proj_cfg['VnVsMassBins'][i_bin], axes[sparse_type]['Mass'], axes[sparse_type]['Sp'])
        if resolution is not None:
            hist_vn_sp.Scale(1/resolution) # Correct for resolution
        hist_vn_sp.Write('hVnVsMassData', writeopt)

        # Save a TH2 of (Mass, Sp) for the multitrial systematic
        mass_lowest_bin, mass_highest_bin, sp_lowest_bin, sp_highest_bin = -1, 1e10, -1, 1e10
        hist_mass_sp = sparse.Projection(axes[sparse_type]['Sp'], axes[sparse_type]['Mass'])
        sp_lowest_bin = hist_mass_sp.ProjectionY().FindFirstBinAbove(0)
        sp_highest_bin = hist_mass_sp.ProjectionY().FindLastBinAbove(0)
        mass_lowest_bin = hist_mass_sp.ProjectionX().FindFirstBinAbove(0)
        mass_highest_bin = hist_mass_sp.ProjectionX().FindLastBinAbove(0)
        hist_mass_sp.GetXaxis().SetRange(mass_lowest_bin, mass_highest_bin)
        hist_mass_sp.GetYaxis().SetRange(sp_lowest_bin, sp_highest_bin)
        hist_mass_sp.Write('hMassSpData', writeopt)


def proj_mc_reco(sparses_reco, pvContribWeights, sPtWeightsD,
                 sPtWeightsB, Bspeciesweights, writeopt,
                 save_centrality=False, write_individual=True):

    return proj_mc(
        sparses=sparses_reco,
        axes_cfg=axes,
        level='Reco',
        pvContribWeights=pvContribWeights,
        sPtWeightsD=sPtWeightsD,
        sPtWeightsB=sPtWeightsB,
        Bspeciesweights=Bspeciesweights,
        writeopt=writeopt,
        save_centrality=save_centrality,
        write_individual=write_individual
    )


def proj_mc_gen(sparses_gen, pvContribWeights, sPtWeightsD,
                sPtWeightsB, Bspeciesweights, writeopt,
                save_centrality=False, write_individual=True):

    return proj_mc(
        sparses=sparses_gen,
        axes_cfg=axes,
        level='Gen',
        pvContribWeights=pvContribWeights,
        sPtWeightsD=sPtWeightsD,
        sPtWeightsB=sPtWeightsB,
        Bspeciesweights=Bspeciesweights,
        writeopt=writeopt,
        save_centrality=save_centrality,
        write_individual=write_individual
    )


def spline_from_histo(histo):
    """Cubic spline through the bin centres, saturated at the first/last bin centre
    (make_interp_spline would otherwise extrapolate freely)."""
    centers = [histo.GetBinCenter(i) for i in range(1, histo.GetNbinsX() + 1)]
    contents = [histo.GetBinContent(i) for i in range(1, histo.GetNbinsX() + 1)]
    spline = make_interp_spline(centers, contents)
    return lambda pt: float(spline(min(max(pt, centers[0]), centers[-1])))
 
 
def get_pt_weights(cfgProj):
    """Return (sPtWeightsD, sPtWeightsB, Bspeciesweights); each is None if not requested.
 
    Args:
        cfgProj (dict): projections configuration
    """
    if not cfgProj.get('PtWeightsFile'):
        logger('No pt weights for D and B mesons provided in the config file!', level='WARNING')
        return None, None, None
 
    model = cfgProj.get('PtWeightsModel', 'TAMU')
    weights_file = TFile.Open(cfgProj['PtWeightsFile'], 'r')
 
    def load(particle, options):
        for flag, path in options:
            if cfgProj.get(flag):
                histo = weights_file.Get(path)
                if not histo:
                    logger(f'{path} not found in {cfgProj["PtWeightsFile"]}', level='ERROR')
                    sys.exit(1)
                logger(f'pt weights for {particle}: {path}', level='INFO')
                return spline_from_histo(histo)
        logger(f'pt weights for {particle} will not be provided!', level='WARNING')
        return None
 
    sPtWeightsD = load('D mesons', [
        ('ApplyPtWeightsCharm', f'FONLLtimes{model}/charm/hPtWeightsCharmFONLLtimes{model}cent'),
        # ('ApplyPtWeightsD', 'hPtWeightsFONLLtimesLangevinDcent'),   # Old code
    ])
    sPtWeightsB = load('B mesons', [
        ('ApplyPtWeightsBeauty', f'FONLLtimes{model}/beauty/hPtWeightsBeautyFONLLtimes{model}Bcent'),
        # ('ApplyPtWeightsB', 'hPtWeightsFONLLtimesLangevinBcent'),   # Old code
    ])
    weights_file.Close()
 
    Bspeciesweights = None
    if cfgProj.get('ApplyBeautySpeciesWeights'):
        # BeautySpeciesWeights: in the projections section, or (legacy) at the top level of the config
        Bspeciesweights = cfgProj.get('BeautySpeciesWeights', globals().get('config', {}).get('BeautySpeciesWeights'))
        if Bspeciesweights is None:
            logger('ApplyBeautySpeciesWeights is set but BeautySpeciesWeights is missing!', level='ERROR')
            sys.exit(1)
    else:
        logger('B species weights will not be provided!', level='WARNING')
 
    return sPtWeightsD, sPtWeightsB, Bspeciesweights

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Arguments")
    parser.add_argument("config", metavar="text",
                        default="config.yaml", help="flow configuration file")
    parser.add_argument('--cutsetConfig', "-cc", metavar='text', type=str, nargs='?',
                        const=None, default='cutsetConfig.yaml',
                        help='Optional cutset configuration file (default: cutsetConfig.yaml)')
    parser.add_argument("--multitrial_folder", "-multfolder", metavar="text",
                        default="", help="Produce projection files for multitrial systematics")
    parser.add_argument("--multitrial_workers", "-multworkers", metavar="int",
                        type=int, default=1, help="Number of workers for multitrial projections")
    parser.add_argument("--outputDir", "-o", metavar="text",
                        default="", help="output directory, used only for directly running the script")
    parser.add_argument("--corrected_yields", "-corr_yields", action="store_true",
                        help="Produce yml files for correlated cuts")
    args = parser.parse_args()

    with open(args.config, 'r') as ymlCfgFile:
        config = yaml.load(ymlCfgFile, yaml.FullLoader)
    operations = config["operations"]

    proj_mc_cent_diff = True if operations.get("proj_mc") and config['projections'].get('CentDiffBinsMCYieldsStep', False) else False
    if config['projections'].get('CentDiffBinsMCYieldsStep'):
        _, (centLowLim, centMaxLim) = get_centrality_bins(config['centrality'])

    if operations.get("proj_data") or args.multitrial_folder != "":

        # Resolution was computed online on hyperloop
        if config["projections"].get("Resolution") is None:
            logger("No resolution histogram provided in the config file, will not correct for resolution!", level='WARNING')
            resolution = None
        else:
            reso_file = TFile.Open(config["projections"]["Resolution"], 'r')
            det_A = config["projections"].get('detA', 'FT0c')
            det_B = config["projections"].get('detB', 'FV0a')
            det_C = config["projections"].get('detC', 'TPCtot')
            logger(f"Getting resolution histogram from file {config['projections']['Resolution']} for triplet {det_A}_{det_B}_{det_C}",  "WARNING")
            ese_band = (config.get('ese') or {}).get('band')
            ese_sel = (get_ese_band_label(ese_band[0], ese_band[1])
                    if ese_band and ese_band != 'Inclusive' else 'Inclusive')
            reso_paths = [f'{ese_sel}/{det_A}_{det_B}_{det_C}/histo_reso_delta_cent']
            if ese_sel == 'Inclusive':  # legacy reso files without ESE directories
                reso_paths.append(f'{det_A}_{det_B}_{det_C}/histo_reso_delta_cent')
            reso_hist = None
            for reso_path in reso_paths:
                reso_hist = reso_file.Get(reso_path)
                if reso_hist:
                    logger(f"Found resolution histogram at {reso_path}", "INFO")
                    break
            if not reso_hist:
                logger(f"Resolution histogram not found in {config['projections']['Resolution']}. "
                    f"Tried: {', '.join(reso_paths)}", "ERROR")
                sys.exit(1)
            resolution = reso_hist.GetBinContent(1)
            reso_hist.SetDirectory(0)
            reso_file.Close()

    if args.multitrial_folder != "":
        logger(f"Running multitrial projections with config: {args.config}", level='INFO')
        proj_multitrial(config, args.multitrial_folder, args.multitrial_workers, resolution)
        sys.exit(0)

    with open(args.cutsetConfig, 'r') as ymlCutSetFile:
        cutSetCfg = yaml.load(ymlCutSetFile, yaml.FullLoader)
        if args.corrected_yields:
            logger("Running projections for central cutset", level='INFO')
            data_sparse_type = "Data"
        else:
            data_sparse_type = "FlowSp"

        if cutSetCfg['icutset'] == 'central':
            iCut = 'central'
        else:
            iCut = f"{int(cutSetCfg['icutset']):02d}"

    if args.outputDir == "":
        if iCut == 'central':
            outDir = os.path.join(os.path.dirname(args.cutsetConfig))
        else:
            outDir = os.path.join(os.path.dirname(os.path.dirname(args.cutsetConfig)), 'projs')
    else:
        outDir = args.outputDir
    outfilePath = os.path.join(outDir, f"proj_{iCut}.root")
    logger(f"Output file will be {outfilePath}", level='INFO')
    os.makedirs(outDir, exist_ok=True)

    if operations.get("proj_data") or operations.get("proj_mc"):
        if os.path.exists(outfilePath):
            logger(f"Found previous projection file {outfilePath}, will update it", level='INFO')
            outfile = TFile.Open(outfilePath, 'UPDATE')
        else:
            logger(f"No previous projection file found, will create a new one at {outfilePath}", level='INFO')
            outfile = TFile(outfilePath, 'RECREATE')
    else:
        sys.exit(0)

    write_opt_data = TObject.kOverwrite if operations.get("proj_data") else 0
    write_opt_mc = TObject.kOverwrite if operations.get("proj_mc") else 0

    # compute info for pt weights
    if operations.get("proj_mc"):
        sPtWeightsD, sPtWeightsB, Bspeciesweights = get_pt_weights(config["projections"]) if config['projections'].get('PtWeightsFile') else (None, None, None)
        pvContribWeights = None
        if config['projections'].get('PvContributorsPath') and config['projections'].get('PvContributorsHisto'):
            pvContribFile = TFile.Open(config['projections']['PvContributorsPath'], 'r')
            pvContribWeights = pvContribFile.Get(config['projections']['PvContributorsHisto'])
            if not pvContribWeights:
                logger(f"Pv contributors histogram {config['projections']['PvContributorsHisto']} not found in {config['projections']['PvContributorsPath']}", "ERROR")
                sys.exit(1)
            pvContribWeights.SetDirectory(0)
            pvContribFile.Close()

    if operations.get("proj_data") and resolution is not None:
        outfile.cd()
        reso_hist.Write("hResolution", write_opt_data)
        resolution = reso_hist.GetBinContent(1)

    with alive_bar(len(cutSetCfg['Pt']['min']), title='Processing pT bins') as bar:
        for i_pt, (pt_min, pt_max, bkg_min, bkg_max, fd_min, fd_max) in enumerate(zip(cutSetCfg['Pt']['min'], cutSetCfg['Pt']['max'],
                                                                                   cutSetCfg['ScoreBkg']['min'], cutSetCfg['ScoreBkg']['max'],
                                                                                   cutSetCfg['ScoreFD']['min'], cutSetCfg['ScoreFD']['max'])):

            # Cut on centrality and pt on data applied in the preprocessing
            logger(f'Projecting distributions for {pt_min:.1f} < pT < {pt_max:.1f} GeV/c')
            pt_label = f"pt_{int(pt_min*100)}_{int(pt_max*100)}"
            make_dir_root_file(pt_label, outfile)
            sparse_data, sparses_reco, sparses_gen, axes = get_pt_preprocessed_sparses(config, pt_label, data_sparse_type)
            outfile.cd(pt_label)
            if operations.get("proj_data"):
                sparse_data[data_sparse_type].GetAxis(axes[data_sparse_type]['ScoreFD']).SetRangeUser(fd_min, fd_max)
                sparse_data[data_sparse_type].GetAxis(axes[data_sparse_type]['ScoreBkg']).SetRangeUser(bkg_min, bkg_max)
                proj_data(i_pt, sparse_data[data_sparse_type], axes, resolution, config["projections"], data_sparse_type, write_opt_data)
                logger("Projected data!")

            if operations.get("proj_mc"):
                for key, i_sparse in sparses_reco.items():
                    i_sparse.GetAxis(axes[key]['ScoreBkg']).SetRangeUser(bkg_min, bkg_max)
                    i_sparse.GetAxis(axes[key]['ScoreFD']).SetRangeUser(fd_min, fd_max)

                # If PvContributors axis is not found in the sparse, cannot apply Pv contributors weights
                for key in ['RecoPrompt', 'RecoFD', 'GenPrompt', 'GenFD']:
                    if axes[key].get('PvContributors', None) is None:
                        logger(f"PvContributors axis not found in {key} sparse, cannot apply Pv contributors weights", "ERROR")
                        sys.exit(1)

                proj_mc_reco(sparses_reco, pvContribWeights, sPtWeightsD, sPtWeightsB, Bspeciesweights, write_opt_mc, save_centrality=proj_mc_cent_diff)
                logger("Projected mc reco!")
                proj_mc_gen(sparses_gen, pvContribWeights, sPtWeightsD, sPtWeightsB, Bspeciesweights, write_opt_mc, save_centrality=proj_mc_cent_diff)
                logger("Projected mc gen!\n\n")

            bar()

    outfile.Close()
    print(f"Projections completed! Output file: {outfilePath}")
