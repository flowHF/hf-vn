import os
import sys
import argparse
import yaml
import concurrent.futures
import time
import subprocess
# from concurrent.futures import ProcessPoolExecutor
work_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f"{work_dir}/utils")
from utils import check_dir, logger, merge_cutsets_fits, produce_pt_bins_fit_summary
from pathlib import Path

paths = {
	"Preprocess": os.path.join(work_dir, "./src/pre_process.py"),
	"WorkingPoint": os.path.join(work_dir, "./src/working_point.py"),
	"YamlCuts": os.path.join(work_dir, "./src/make_cutsets_cfgs.py"),
	"Projections": os.path.join(work_dir, "./src/proj_thn.py"),
	"Efficiencies": os.path.join(work_dir, "./src/compute_efficiencies.py"),
	"RawYields": os.path.join(work_dir, "./src/get_raw_yields.py"),
	"CutVariation": os.path.join(work_dir, "./src/cut_variation.py"),
	"DataDrivenFraction": os.path.join(work_dir, "./src/data_driven_fraction.py"),
	"Luminosity": os.path.join(work_dir, "./luminosity/compute_luminosity.py"),
}

def make_yaml(ry_config, outdir, for_cut_variation=False):
	logger("YAML file will be created", level="INFO")
	if for_cut_variation:
		check_dir(f"{outdir}/cut_variation/cutsets")

	method = "-corr_yields_cutvar" if for_cut_variation else "-corr_yields"
	cmd = (
		f'python3 {paths["YamlCuts"]} {ry_config} -o {outdir} {method}'
	)

	logger(f"{cmd}", level="COMMAND")
	os.system(cmd)


def project(ry_config, outdir, nworkers, mCutSets, forCutVariation):
	logger("Projections will be performed", level="INFO")

	# Parallelize multiple projections
	if forCutVariation:
		os.makedirs(f"{outdir}/cut_variation/projs", exist_ok=True)
		def run_projections(i):
			"""Run sparse projection for a given cutset index."""
			iCutSets = f"{i:02d}"
			logger(f"Processing cutset {iCutSets}...", level="INFO")

			config_cutset = f"{outdir}/cut_variation/cutsets/cutset_{iCutSets}.yml"
			cmd = (
				f"python3 {paths['Projections']} {ry_config} -cc {config_cutset} --corrected_yields"
			)
			logger(f"{cmd}", level="COMMAND")
			os.system(cmd)

		with concurrent.futures.ThreadPoolExecutor(max_workers=nworkers) as executor:
			results_proj = list(executor.map(run_projections, range(mCutSets)))
	
	else:
		logger(f"Processing central selection ...", level="INFO")

		config_cutset = f"{outdir}/cutset_central.yml"
		cmd = (
			f"python3 {paths['Projections']} {ry_config} -cc {config_cutset} --corrected_yields"
		)
		logger(f"{cmd}", level="COMMAND")
		os.system(cmd)


def efficiencies(ry_config, outdir, nworkers, mCutSets, forCutVariation):
	logger("Efficiencies will be computed", level="INFO")

	if forCutVariation:
		check_dir(f"{outdir}/cut_variation/effs")
		def run_efficiency(i):
			"""Run efficiency computation for a given cutset index."""
			iCutSet = f"{i:02d}"
			print(f"\033[32mProcessing cutset {iCutSet}...\033[0m")

			proj_cutset = f"{outdir}/cut_variation/projs/proj_{iCutSet}.root"
			cmd = (
				f"python3 {paths['Efficiencies']} {ry_config} {proj_cutset} -b"
			)
			logger(f"{cmd}", level="COMMAND")
			os.system(cmd)

		with concurrent.futures.ThreadPoolExecutor(max_workers=nworkers) as executor:
			results_eff = list(executor.map(run_efficiency, range(mCutSets)))
	
	else:
		logger(f"Processing central selection ...", level="INFO")

		proj_cutset = f"{outdir}/proj_central.root"
		cmd = (
			f"python3 {paths['Efficiencies']} {ry_config} {proj_cutset} -b"
		)
		logger(f"{cmd}", level="COMMAND")
		os.system(cmd)


def get_raw_yields(ry_config, outdir, nworkers, forCutVariation):
	logger("Raw yields will be extracted", level="INFO")

	if forCutVariation:
		logger(f"Extracting raw yields for cut variation ...", level="INFO")
		proj_cutset = f"{outdir}/cut_variation/projs/"
		cfg_cutset = f"{outdir}/cut_variation/cutsets/"
		options = "-cutvar"
	else:
		logger(f"Extracting raw yields for central values ...", level="INFO")
		proj_cutset = outdir
		cfg_cutset = outdir
		options = "-central"

	cmd = (
		f"python3 {paths['RawYields']} {ry_config} -w {nworkers} {options}"
	)
	logger(f"{cmd}", level="COMMAND")
	os.system(cmd)


def run_cut_variation(ry_config, operations, nworkers, outdir):

	logger("Cut variation will be performed", level="INFO")

	#___________________________________________________________________________________________________________________________
	# make yaml file
	if operations.get('make_yaml', False):
		make_yaml(ry_config, outdir, for_cut_variation=True)
	else:
		logger("Make yaml will not be performed", level="WARNING")

	mCutSets = len([f for f in os.listdir(f"{outdir}/cut_variation/cutsets") if os.path.isfile(os.path.join(f"{outdir}/cut_variation/cutsets", f))])
	logger(f"mCutSets: {mCutSets}", level="INFO")

	# Perform projections for all cutsets
	if operations.get('proj_mc', False) or operations.get('proj_data', False):
		project(ry_config, outdir, nworkers, mCutSets, forCutVariation=True)
	else:
		logger("Projections will not be performed", level="WARNING")

	#___________________________________________________________________________________________________________________________
	# Efficiencies
	if operations.get('efficiencies', False):
		efficiencies(ry_config, outdir, nworkers, mCutSets, forCutVariation=True)
	else:
		logger("Efficiencies will not be computed", level="WARNING")

	#___________________________________________________________________________________________________________________________
	# Raw yield fits
	if operations.get('get_raw_yields', False):
		get_raw_yields(ry_config, outdir, nworkers, forCutVariation=True)
	else:
		logger("Raw yields will not be extracted", level="WARNING")

	#___________________________________________________________________________________________________________________________
	# System of equations to estimate the corrected yields
	if operations.get('get_corrected_yields', False):
		logger("Chi2 minimisation for corrected yields will be performed", level="INFO")

		ry_path = f"{outdir}/cut_variation/raw_yields"
		eff_path = f"{outdir}/cut_variation/effs"

		cmd = (
			f"python3 {paths['CutVariation']} {ry_config} {ry_path} {eff_path} --corrected_yields -b"
		)
		logger(f"{cmd}", level="COMMAND")
		os.system(cmd)


def data_driven_fraction(outdir):
	logger("Data driven fraction will be computed", level="INFO")

	corr_yield_path = f"{outdir}/cut_variation/cutVar/cutVar.root"
	eff_path = f"{outdir}/"

	cmd = (
		f"python3 {paths['DataDrivenFraction']} {corr_yield_path} {eff_path} -o {outdir} --corrected_yields -b"
	)
	logger(f"{cmd}", level="COMMAND")
	os.system(cmd)


def run_corrected_yields(ry_config, operations, nworkers, outdir):

	#___________________________________________________________________________________________________________________________
	# Optimize working point
	if operations.get('do_working_point', False):
		logger("Working point optimization will be performed", level="INFO")
		cmd = (
			f"python3 {paths['WorkingPoint']} {ry_config} -w {nworkers}"
		)
		logger(f"{cmd}", level="COMMAND")
		os.system(cmd)

	mCutSets = 1 # A single central value
	logger(f"mCutSets: {mCutSets}", level="INFO")

	#___________________________________________________________________________________________________________________________
	# make yaml file
	if operations.get('make_yaml', False):
		make_yaml(ry_config, outdir)
	else:
		logger("Make yaml will not be performed", level="WARNING")

	mCutSets = 1 # A single central value
	logger(f"mCutSets: {mCutSets}", level="INFO")

	#___________________________________________________________________________________________________________________________
	# Projection for MC and apply the ptweights
	if operations.get('proj_mc', False) or operations.get('proj_data', False):
		project(ry_config, outdir, nworkers, mCutSets, forCutVariation=False)
	else:
		logger("Projections will not be performed", level="WARNING")

	#___________________________________________________________________________________________________________________________
	# Efficiencies
	if operations.get('efficiencies', False):
		efficiencies(ry_config, outdir, nworkers, mCutSets, forCutVariation=False)
	else:
		logger("Efficiencies will not be computed", level="WARNING")

	#___________________________________________________________________________________________________________________________
	# Raw yields fit
	if operations.get('get_raw_yields', False):
		get_raw_yields(ry_config, outdir, nworkers, forCutVariation=False)
	else:
		logger("Raw yields will not be extracted", level="WARNING")

	#___________________________________________________________________________________________________________________________
	 # Data driven fraction
	if operations.get('data_driven_fraction', False):
		data_driven_fraction(outdir)
	else:
		logger("Data driven fraction will not be performed", level="WARNING")

	#___________________________________________________________________________________________________________________________
	# Compute luminosity
	if operations.get('compute_luminosity', False):
		logger("Luminosity will be computed", level="INFO")
		cmd = (
			f"python3 {paths['Luminosity']} -c {ry_config}"
		)
		logger(f"{cmd}", level="COMMAND")
		os.system(cmd)
	else:
		logger("Luminosity will not be computed", level="WARNING")



if __name__ == "__main__":
	parser = argparse.ArgumentParser(description='Arguments')
	parser.add_argument('ry_config', metavar='text', default='config_ry_d0.yml', help='configuration file')
	parser.add_argument("--central", "-central", action="store_true", help="Process central values")
	parser.add_argument("--cutvar", "-cutvar", action="store_true", help="Process cut variation")
	parser.add_argument("--workers", "-w", type=int, default=1, help="number of workers")
	args = parser.parse_args()

	start_time = time.time()

	# Load and copy the configuration file
	with open(args.ry_config, 'r') as cfgRy:
		config = yaml.safe_load(cfgRy)

	operations = config['operations']
	nworkers = args.workers
	outdir = config['outdir']
 
	# For bdt bkg cut scan
	if "bkg_" not in config['outdir'] and "syst" not in config['outdir']:
		outdir = f"{config['outdir']}/yields_{config['suffix']}"
	os.system(f"mkdir -p {outdir}")

	# copy the configuration file
	nfile = 0
	os.makedirs(f'{outdir}/config_ry', exist_ok=True)
	while os.path.exists(f'{outdir}/config_ry/{os.path.splitext(os.path.basename(args.ry_config))[0]}_{config["suffix"]}_{nfile}.yml'):
		nfile = nfile + 1
	os.system(f'cp {args.ry_config} {outdir}/config_ry/{os.path.splitext(os.path.basename(args.ry_config))[0]}_{config["suffix"]}_{nfile}.yml')

	if operations.get('preprocess'):
		logger("Preprocess will be performed", level="INFO")
		os.system(f"python3 {paths['Preprocess']} {args.ry_config} --workers {nworkers}")
	else:
		logger("Preprocess will not be performed", level="WARNING")

	if args.central:
		# Central values
		run_corrected_yields(args.ry_config, operations, nworkers, outdir)
	elif args.cutvar:
		# Cut variation
		run_cut_variation(args.ry_config, operations, nworkers, outdir)
	else:
		logger("No operation specified. Please use --central or --cutvar.", level="ERROR")
		sys.exit(1)

	end_time = time.time()
	execution_time = end_time - start_time
	logger("Analysis completed, total execution time: {:.2f} seconds".format(execution_time), level="INFO")
