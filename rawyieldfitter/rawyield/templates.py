"""Loading of correlated-background templates and MC signal shapes from file."""
from dataclasses import dataclass, field
from typing import List, Optional
from ROOT import TFile  # pylint: disable=import-error,no-name-in-module
from correlated_bkgs import get_corr_bkg  # pylint: disable=import-error

from . import _env  # noqa: F401  (sets up sys.path so the helpers below can be imported)


@dataclass
class TemplateSpec:
    label: str
    template: object = None
    frac: Optional[float] = None
    anchor_mode: Optional[str] = None       # 'fix', 'init' or 'free'
    anchor: Optional[str] = None
    cocktail_pos: int = 0


@dataclass
class CorrBkgSet:
    sgn_templ_name: str
    sgn_templ_frac: float
    free_normalization: bool = False
    split_dstar: bool = False
    specs: List[TemplateSpec] = field(default_factory=list)


def find_cocktail(cfg: dict, pt_min: float, pt_max: float) -> Optional[dict]:
    """Return the correlated-background cocktail configured for this pt bin, if any."""
    for cocktail in cfg["cocktails"]:
        for pt_range in cocktail["pt_ranges"]:
            pt_center = (pt_range[0] + pt_range[1]) / 2
            if pt_min <= pt_center < pt_max:
                return cocktail
    return None


def load_corr_bkgs(cfg, corr_bkgs_dir, sel_string, pt_min, pt_max,
                   unbinned=False, verbose=True) -> Optional[CorrBkgSet]:
    """Read the templates of the cocktail associated to this pt bin.

    Returns None when no cocktail is configured for the bin.
    ``unbinned`` selects dataframe templates (flarefly KDE) instead of histograms.
    """

    def log(msg, level="INFO"):
        if verbose:
            _env.logger(msg, level)

    cocktail = find_cocktail(cfg, pt_min, pt_max)
    if cocktail is None:
        log(f"No correlated background cocktail found for pt range {pt_min} - {pt_max} GeV/c", "WARNING")
        return None

    pt_label = f"pt_{int(pt_min * 100)}_{int(pt_max * 100)}"
    output_type = "df" if unbinned else "hist"
    corr_bkg_file = TFile.Open(f"{corr_bkgs_dir}/templs_{pt_label}.root", "READ")
    try:
        log(f"Adding correlated backgrounds to the fitter for pt range {pt_min} - {pt_max} GeV/c")
        sgn_templ_name = cfg["sgn_chn"]
        _, sgn_templ_frac, _, _ = get_corr_bkg(corr_bkg_file, sgn_templ_name, sel_string, pt_label,
                                               cfg.get('templ_type', 'raw'), output_type, project=False,
                                               corr_abundances=False)
        result = CorrBkgSet(sgn_templ_name, sgn_templ_frac)

        for i_chn, chn in enumerate(cocktail["channels"]):
            log(f"Setting correlated bkg source {chn}, template type: {cfg.get('templ_type', 'raw')}")
            # Option to describe correlated sources using functions rather than by 
            # a template are removed, a potential solution could be to sample an 
            # histogram from this function and use it as a template, but this is not implemented yet.
            templ, frac, _, _ = get_corr_bkg(corr_bkg_file, chn, sel_string, pt_label, cfg.get('templ_type', 'raw'),
                                             output_type, project=False, get_smoothed=True)
            if frac < 1e-10:
                log(f"Skipping correlated bkg source {chn} with negligible fraction {frac}", "WARNING")
                continue

            spec = TemplateSpec(chn, template=templ, frac=frac, cocktail_pos=i_chn)
            if cocktail.get("fix_to"):
                spec.anchor_mode, spec.anchor = "fix", cocktail["fix_to"][i_chn]
            elif cocktail.get("init_to"):
                spec.anchor_mode, spec.anchor = "init", cocktail["init_to"][i_chn]
            else:
                log(f"Correlated bkg source {chn} without 'fix_to', 'init_to' or 'global_norm_free' key", "ERROR")
            result.specs.append(spec)

        # Flag to enable free normalization of a single and global template shape
        result.free_normalization = cocktail.get("global_norm_free")
        result.split_dstar = cocktail.get("split_dstar")
        if not result.free_normalization:
            return result

        # If spec.free_normalization=True (i.e., 'global_norm_free' was specified,
        # we ensure that all templates are fraction fixed to the same channel,
        # else the merged cocktail will have inconsistent normalization.
        if result.free_normalization:
            common_anchor_chn = None
            for spec in result.specs:
                if spec.anchor_mode != 'fix':
                    raise ValueError(f"Fit with a global template shape requires all template fractions to be fixed.")
                if common_anchor_chn is None:
                    common_anchor_chn = spec.anchor
                elif spec.anchor != common_anchor_chn:
                    raise ValueError(f"Fit with a global template shape requires all template fractions to be fixed to the same channel.")

            initialized_template, dstar_template_spec = False, None
            for i_spec, spec in enumerate(result.specs):
                log(f"Merging correlated bkg source {spec.label} into a single template shape with free normalization.", "WARNING")

                if result.split_dstar and spec.label == "DstarD0ToPiKPi":
                    log("Splitting D* template from the D0 template and adding it as a separate component with free normalization.", "WARNING")
                    dstar_template_spec = TemplateSpec("DstarD0ToPiKPi", template=spec.template, frac=0.1, cocktail_pos=0, anchor_mode="free")
                    continue  # Skip the D* template if we are splitting it from the D0 template

                if initialized_template is False:
                    # Initialize the mass histogram of the merged template with the first component
                    initialized_template = True
                    merged_template = spec.template.Clone("merged_template")
                    merged_template.SetDirectory(0)
                    merged_template.Reset("MICES")  # keep the binning and axes, but reset the content

                merged_template.Add(spec.template, spec.frac)

            # Now we proceed to instantiate a single template shape
            # with free normalization, with the single components anchored
            # to a same anchor.
            result_single_template_merged = CorrBkgSet(sgn_templ_name, sgn_templ_frac)
            spec = TemplateSpec("Correlated_Bkgs", template=merged_template, frac=0.1, cocktail_pos=0, anchor_mode="free")
            result_single_template_merged.specs.append(spec)
            if dstar_template_spec is not None:
                log("Adding D* template as a separate component with free normalization.", "WARNING")
                result_single_template_merged.specs.append(dstar_template_spec)

            return result_single_template_merged
        else:
            return result
    finally:
        corr_bkg_file.Close()


def load_mc_signal_hist(input_path, label, fit_min, fit_max, pt_min, pt_max, templ_type):
    """Reconstructed-signal MC histogram of channel ``label`` used for the MC prefit."""

    pt_label = f"pt_{int(pt_min * 100)}_{int(pt_max * 100)}"
    sel_string = f"fM >= {fit_min} && fM < {fit_max}"
    mc_file = TFile.Open(input_path, "READ")
    try:
        hist_mc, _, _, _ = get_corr_bkg(mc_file, label, sel_string, pt_label, templ_type, "hist",
                                        project=False, get_smoothed=False)
    finally:
        mc_file.Close()
    return hist_mc
