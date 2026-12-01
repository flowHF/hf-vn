import ROOT
from ROOT import TFile, THnSparse
import argparse
import yaml
import os
import sys
from array import array

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '../../utils/'))
from data_model import get_sparse_dict
from load_utils import load_tables

SPECIES = ['Pi'] # ', 'Ka', 'Pr', 'El', 'Mu']

SPARSE_NAMES = {
    'RecoTracks': 'hAssTrackReco',
    'GenTracks': 'hAssTrackGen',
    'RecoCharmPrompt': 'hCharmPromptReco',
    'GenCharmPrompt': 'hCharmPromptGen',
    'RecoCharmFD': 'hCharmFdReco',
    'GenCharmFD': 'hCharmFdGen',
}


def get_sparses():
    axes = {
        'RecoTracks': get_sparse_dict("CorrelEffTrackReco", None),
        'GenTracks': get_sparse_dict("CorrelEffTrackGen", None),
        'RecoCharmPrompt': get_sparse_dict("CorrelEffCharmReco", None),
        'GenCharmPrompt': get_sparse_dict("CorrelEffCharmGen", None),
        'RecoCharmFD': get_sparse_dict("CorrelEffCharmReco", None),
        'GenCharmFD': get_sparse_dict("CorrelEffCharmGen", None),
    }
    return {key: {'name': f"hf-task-correlations-efficiencies/{name}", 'axes': axes[key]}
            for key, name in SPARSE_NAMES.items()}


def merge_histograms(target, source, name):
    if target is None:
        target = source.Clone(name)
    else:
        try:
            target.Add(source)
        except Exception as e:
            print(f"Error merging {name}: {e}")
            raise
    return target


def get_axis_index(axes, axis):
    value = axes[axis]
    return value['index'] if isinstance(value, dict) else value


def rebin_sparse(sparse, cfg, prefix):
    print(f"Rebinning sparse {sparse} with prefix {prefix}")
    rebin = {'Pt': cfg.get(f'rebin_{prefix}_pt', 1),
             'Eta': cfg.get(f'rebin_{prefix}_eta', 1),
             'Phi': cfg.get(f'rebin_{prefix}_phi', 1)}
    if prefix == 'tracks':
        rebin['ZVtx'] = cfg.get('rebin_tracks_zvtx', 1)
        rebin['Specie'] = 1
        rebin['Origin'] = 1
    else:
        if 'RecoCharm' in prefix:
            rebin['PvContributors'] = cfg.get('rebin_charm_pvcontrib', 1)
            rebin['ScoreBkg'] = cfg.get('rebin_charm_scorebkg', 1)
            rebin['ScoreFD'] = cfg.get('rebin_charm_scorefd', 1)

    rebin_array = array('i', [factor for _, factor in rebin.items()])
    print(f"Rebinning factors for sparse {sparse}: {rebin_array}")
    rebinned_sparse = sparse.Rebin(rebin_array)
    return rebinned_sparse


def project_tracks(sparse, axes, specie):
    sparse.GetAxis(get_axis_index(axes, 'Origin')).SetRange(1, 1)
    i_specie = SPECIES.index(specie) + 1
    sparse.GetAxis(get_axis_index(axes, 'Specie')).SetRange(i_specie, i_specie)
    dimensions = array('i', range(sparse.GetNdimensions()))
    proj = sparse.Projection(sparse.GetNdimensions(), dimensions)
    proj.SetName(specie.lower())
    return proj


def write_projections(sparse, name):
    print(f"Writing projections for sparse {sparse}, name {name}")
    sparse.Write(name)
    for i_dim in range(sparse.GetNdimensions()):
        proj = sparse.Projection(i_dim)
        proj.SetName(f'{name}_proj_dim{i_dim}')
        proj.Write()
        proj.Delete()


def make_efficiency(reco, gen, axes, name):
    axis_array = array('i', axes)
    print(f"Projecting axes: {axes} for efficiency {name}")
    print(f"Reco histogram integral: {reco.Projection(0).Integral()}, Gen histogram integral: {gen.Projection(0).Integral()}")
    reco_proj = reco.Projection(len(axes), axis_array, 'E')
    gen_proj = gen.Projection(len(axes), axis_array, 'E')
    reco_proj.SetName(name.replace('eff_', 'reco_'))
    gen_proj.SetName(name.replace('eff_', 'gen_'))
    eff = reco_proj.Clone(name)
    eff.Divide(gen_proj)
    return {'eff': eff, 'reco': reco_proj, 'gen': gen_proj}


def write_efficiency(output, specie, eff_dict, name):

    output.mkdir(f'Efficiencies/Tracks/{specie}/{name}')
    output.cd(f'Efficiencies/Tracks/{specie}/{name}')

    # Project to TH1
    if eff_dict['reco'].GetNdimensions() == 1:
        eff_dict['eff'].Projection(0, 'E').Write(f"eff_{name}")
        eff_dict['reco'].Projection(0, 'E').Write(f"reco_{name}")
        eff_dict['gen'].Projection(0, 'E').Write(f"gen_{name}")
    # Project to TH2
    elif eff_dict['reco'].GetNdimensions() == 2:
        eff_dict['eff'].Projection(1, 0, 'E').Write(f"eff_{name}")
        eff_dict['reco'].Projection(1, 0, 'E').Write(f"reco_{name}")
        eff_dict['gen'].Projection(1, 0, 'E').Write(f"gen_{name}")
    elif eff_dict['reco'].GetNdimensions() == 3:
        eff_dict['eff'].Projection(2, 1, 0, 'E').Write(f"eff_{name}")
        eff_dict['reco'].Projection(2, 1, 0, 'E').Write(f"reco_{name}")
        eff_dict['gen'].Projection(2, 1, 0, 'E').Write(f"gen_{name}")
    # Project to THnSparse
    else:
        eff_dict['eff'].Write(f"eff_{name}")
        eff_dict['reco'].Write(f"reco_{name}")
        eff_dict['gen'].Write(f"gen_{name}")
        print(f"Written reco histogram integral: {eff_dict['reco'].Projection(0).Integral()}, Gen histogram integral: {eff_dict['gen'].Projection(0).Integral()}")
        

    # marginal efficiencies: project numerator and denominator, then divide
    if eff_dict['reco'].GetNdimensions() > 1:
        for i_dim in range(eff_dict['reco'].GetNdimensions()):
            num = eff_dict['reco'].Projection(i_dim, 'E')
            den = eff_dict['gen'].Projection(i_dim, 'E')
            num.SetName(f'{name}_proj_dim{i_dim}')
            num.Divide(num, den, 1., 1., 'B')   # binomial errors
            num.Write()
            num.Delete()
            den.Delete()


def compute_track_efficiencies(merged, output):
    reco, gen = merged['RecoTracks'], merged['GenTracks']
    axes = reco['axes']
    pt, eta = get_axis_index(axes, 'Pt'), get_axis_index(axes, 'Eta')
    phi, zvtx = get_axis_index(axes, 'Phi'), get_axis_index(axes, 'ZVtx')

    for specie in SPECIES:
        reco_hist, gen_hist = reco[specie], gen[specie]
        efficiencies = {
            'vs_pt': make_efficiency(reco_hist, gen_hist, [pt], f'eff_{specie}_vs_pt'),
            'vs_eta': make_efficiency(reco_hist, gen_hist, [eta], f'eff_{specie}_vs_eta'),
            'vs_zvtx': make_efficiency(reco_hist, gen_hist, [zvtx], f'eff_{specie}_vs_zvtx'),
            'vs_pt_eta': make_efficiency(reco_hist, gen_hist, [pt, eta], f'eff_{specie}_vs_pt_eta'),
            'vs_pt_eta_phi_zvtx': make_efficiency(reco_hist, gen_hist, [pt, eta, phi, zvtx], f'eff_{specie}_vs_pt_eta_phi_zvtx')
        }

        for key, reco_gen_eff_dict in efficiencies.items():
            write_efficiency(output, specie, reco_gen_eff_dict, key)
            reco_gen_eff_dict['eff'].Delete()
            reco_gen_eff_dict['reco'].Delete()
            reco_gen_eff_dict['gen'].Delete()


# def compute_charm_efficiencies(merged, output):
#     for category in ['Prompt', 'FD']:
#         reco_info, gen_info = merged[f'RecoCharm{category}'], merged[f'GenCharm{category}']
#         reco, gen = reco_info['sparse'], gen_info['sparse']
#         axes = reco_info['axes']
#         pt, eta = get_axis_index(axes, 'Pt'), get_axis_index(axes, 'Eta')
#         directory = output.mkdir(f'Efficiencies/Charm{category}')

#         for name, selected_axes in [('vs_pt', [pt]), ('vs_pt_eta', [pt, eta])]:
#             eff = make_efficiency(reco, gen, selected_axes, f'eff_{name}')
#             write_efficiency(directory, eff, f'eff_{name}')
#             eff.Delete()

#         if category == 'Prompt':
#             score_reco = get_axis_index(axes, 'ScoreBkg')
#             n_score_bins = reco.GetAxis(score_reco).GetNbins()

#             for i_bin in range(1, n_score_bins + 1):
#                 reco_selected = reco.Clone(f'RecoPrompt_scoreBin{i_bin}')
#                 gen_selected = gen.Clone(f'GenPrompt_scoreBin{i_bin}')
#                 if not isinstance(reco_selected, THnSparse):
#                     reco_selected.SetDirectory(0)
#                 if not isinstance(gen_selected, THnSparse):
#                     gen_selected.SetDirectory(0)
#                 reco_selected.GetAxis(score_reco).SetRange(1, i_bin)

#                 eff = make_efficiency(reco_selected, gen_selected, [pt, eta, score_reco],
#                                       f'eff_vs_pt_eta_scoreBkg_bin{i_bin}')
#                 score_dir = directory.mkdir(f'ScoreBin_{i_bin}')
#                 write_efficiency(score_dir, eff, f'eff_vs_pt_eta_scoreBkg_bin{i_bin}')
#                 eff.Delete()
#                 reco_selected.Delete()
#                 gen_selected.Delete()

def compute_efficiencies(cfg):
    sparses = get_sparses()
    merged = {key: {'axes': info['axes'], 'sparse': None} for key, info in sparses.items()}

    out_file = TFile(cfg.get('eff_file', 'map_efficiencies.root'), 'RECREATE')
    for i_file, filename in enumerate(cfg['input_files']):
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"Input file {filename} does not exist")
        print(f'Processing {filename}')

        with TFile(filename, 'READ') as input_file:
            out_file.mkdir(f'File{i_file}')

            for sparse_name, info in sparses.items():
                sparse = input_file.Get(info['name'])
                if not sparse:
                    raise ValueError(f"Histogram {info['name']} not found in {filename}")


                sparse = sparse.Clone(f'{sparse_name}_File_{i_file}')
                prefix = 'tracks' if 'Tracks' in sparse_name else 'charm'
                sparse = rebin_sparse(sparse, cfg, prefix)

                if 'Tracks' in sparse_name:
                    for specie in SPECIES:
                        out_file.mkdir(f'File{i_file}/{specie}')
                        out_file.cd(f'File{i_file}/{specie}')
                        proj = project_tracks(sparse, info['axes'], specie)
                        merged[sparse_name][specie] = merge_histograms(merged[sparse_name].get(specie),
                                                                       proj, f'{sparse_name}_{specie}')
                        write_projections(proj, f'{sparse_name}_{specie}')
                        proj.Delete()
                else:
                    out_file.mkdir(f'File{i_file}/{sparse_name.replace('Reco', '').replace('Gen', '')}')
                    out_file.cd(f'File{i_file}/{sparse_name.replace('Reco', '').replace('Gen', '')}')
                    merged[sparse_name]['sparse'] = merge_histograms(merged[sparse_name]['sparse'],
                                                                     sparse, sparse_name)
                    write_projections(sparse, sparse_name)

                sparse.Delete()

    print("Now moving to merged")
    for sparse_name, info in merged.items():
        if 'Tracks' in sparse_name:
            for specie in SPECIES:
                out_file.mkdir(f'Merged/{specie}')
                out_file.cd(f'Merged/{specie}')
                write_projections(info[specie], f'{sparse_name}_{specie}')
        else:
            out_file.mkdir(f'Merged/{sparse_name.replace('Reco', '').replace('Gen', '')}')
            out_file.cd(f'Merged/{sparse_name.replace('Reco', '').replace('Gen', '')}')
            write_projections(info['sparse'], sparse_name)

    print("About to compute efficiencies")
    compute_track_efficiencies(merged, out_file)
    # compute_charm_efficiencies(merged, out_file)

    out_file.Close()
    print(f"Output written to {cfg.get('eff_file', 'map_efficiencies.root')}")

def get_specie(specie_code):
    specie_map = {
        0: 'Pi',
        1: 'Ka',
        2: 'Pr',
        3: 'El',
        4: 'Mu'
    }
    return specie_map.get(specie_code, None)

def apply_efficiencies(cfg):

    eff_tables = [
        'O2hfcmcassocinfo',
        'O2hfcmctriginfo',
        'O2hfcredasstrack',
    ]

    if not os.path.isfile(cfg['eff_file']):
        raise FileNotFoundError(f"Efficiency file {cfg['eff_file']} does not exist")

    eff_file = TFile(cfg['eff_file'], 'UPDATE')

    # Retrieve TH1, TH2 and THnSparse objects from the efficiency file
    # for all track species and charm-hadron categories, and store them in
    # a dictionary for later use
    eff_dict, gen_dict, reco_dict, reco_rew_dict = {}, {}, {}, {}
    for specie in SPECIES:
        eff_dict[f"{specie}"], gen_dict[f"{specie}"], reco_dict[f"{specie}"], reco_rew_dict[f"{specie}"] = {}, {}, {}, {}
        print(f"Tracks/{specie}/vs_pt/eff_{specie}_vs_pt")
        eff_dict[f"{specie}"]["vs_pt"] = eff_file.Get(f"Efficiencies/Tracks/{specie}/vs_pt/eff_vs_pt")
        eff_dict[f"{specie}"]["vs_pt_eta"] = eff_file.Get(f"Efficiencies/Tracks/{specie}/vs_pt_eta/eff_vs_pt_eta")
        eff_dict[f"{specie}"]["vs_pt_eta_phi_zvtx"] = eff_file.Get(f"Efficiencies/Tracks/{specie}/vs_pt_eta_phi_zvtx/eff_vs_pt_eta_phi_zvtx")
        gen_dict[f"{specie}"] = eff_file.Get(f"Efficiencies/Tracks/{specie}/vs_pt_eta_phi_zvtx/gen_vs_pt_eta_phi_zvtx")
        reco_dict[f"{specie}"] = eff_file.Get(f"Efficiencies/Tracks/{specie}/vs_pt_eta_phi_zvtx/reco_vs_pt_eta_phi_zvtx")
        reco_rew_dict[f"{specie}"] = eff_file.Get(f"Efficiencies/Tracks/{specie}/vs_pt_eta_phi_zvtx/reco_vs_pt_eta_phi_zvtx")
        reco_rew_dict[f"{specie}"].Reset()  # Reset the reco_rew histogram to avoid double counting when applying weights

    # Load datasets and fill the reconstructed histograms with the corresponding weights from the efficiency maps
    axes = get_sparses()
    for i_file, input_file in enumerate(cfg['input_files']):

        ao2d_file = input_file.replace('AnalysisResults', 'AO2D')
        if not os.path.isfile(ao2d_file):
            raise FileNotFoundError(f"Input file {ao2d_file} does not exist")
        print(f'Reading tables from {ao2d_file} ... ')

        df_dict = load_tables(ao2d_file, eff_tables)
        print(f"Loaded {len(df_dict)} rows from {ao2d_file}")
        print(type(df_dict))
        print(f"df_dict['O2hfcmcassocinfo']: {df_dict['O2hfcmcassocinfo'].columns}")
        print(f"df_dict['O2hfcmctriginfo']: {df_dict['O2hfcmctriginfo'].columns}")
        print(f"df_dict['O2hfcredasstrack']: {df_dict['O2hfcredasstrack'].columns}")
        
        # Process tracks and apply efficiencies
        for i_row, row in enumerate(df_dict['O2hfcmcassocinfo'].itertuples(index=False)):

            # Discard secondaries
            if row.fAssTrkOrigin != 0:
                continue
            specie = get_specie(row.fAssTrkSpecie)
            
            # Fill the histograms with the corresponding weights from the efficiency maps
            if specie in SPECIES:
                pt, eta, phi, zvtx = row.fPtAssoc, row.fEtaAssoc, row.fPhiAssoc, row.fZVtx
                eff_n = eff_dict[specie]["vs_pt_eta_phi_zvtx"]
                features = array('d', [pt, eta, phi, zvtx])
                bins = array('i', [eff_n.GetAxis(i).FindBin(features[i]) for i in range(4)])
                weight = eff_n.GetBinContent(bins)
                # Get reco and generated entries for that bin
                reco_entries = reco_dict[specie].GetBinContent(bins)
                gen_entries = gen_dict[specie].GetBinContent(bins)
                print(f"[{i_row}/{len(df_dict['O2hfcmcassocinfo'])}] Weight for {specie} at ({pt}, {eta}, {phi}, {zvtx}), bins: {list(bins)}: {weight}, Reco entries: {reco_entries}, Gen entries: {gen_entries}")
                reco_rew_dict[specie].Fill(features, 1 / weight)

    for specie in SPECIES:
        eff_file.mkdir(f'ReweightedEffs/{specie}')
        eff_file.cd(f'ReweightedEffs/{specie}')
        write_projections(reco_rew_dict[specie], f'reco_rew_{specie}')

    eff_file.Close()


def main():
    parser = argparse.ArgumentParser(description="Compute D-meson and associated track efficiencies")
    parser.add_argument("config_file", type=str)
    parser.add_argument("--compute", action="store_true", default=False, help="Compute efficiencies")
    parser.add_argument("--apply", action="store_true", default=False, help="Apply efficiencies")
    args = parser.parse_args()

    if not args.compute and not args.apply:
        raise ValueError("At least one of --compute or --apply must be specified")

    print(f"Opening config {args.config_file}")
    with open(args.config_file) as f:
        full_config = yaml.safe_load(f)
    if not full_config:
        raise ValueError("Empty configuration")

    cfg = full_config.get('map_efficiencies', {})
    if args.compute:
        compute_efficiencies(cfg)
    if args.apply:
        apply_efficiencies(cfg)


if __name__ == '__main__':
    main()
