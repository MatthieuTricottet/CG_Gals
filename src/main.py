# region Imports

print("Loading libraries...")

#* --------------------------------------------------------------------------------
#* General purpose imports
#* --------------------------------------------------------------------------------
import pandas as pd
import numpy as np
from astroquery.sdss import SDSS

from scipy.stats import multivariate_normal
import scipy.interpolate as interp

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.lines as mlines  # for legend proxies
import matplotlib.ticker as ticker

import seaborn as sns

import time 
import re 
from io import StringIO
import pickle as pkl


#* --------------------------------------------------------------------------------
#* Personal librairies imports
#* --------------------------------------------------------------------------------
import sys, os
src_path = os.path.dirname(os.path.abspath(__file__))
if src_path not in sys.path:
    sys.path.insert(0, src_path)
from utils import astro_utils as au
from utils import maths_utils  as mu
from utils import stats_utils  as su
from utils import graphics_utils  as gu
from utils import labels_utils  as lu
from utils import pandas_utils  as pu

#* --------------------------------------------------------------------------------
#* Global variables
#* --------------------------------------------------------------------------------
import config as co
import generate_report as report
import domination as dom


#* --------------------------------------------------------------------------------
#* Project functions imports
#* --------------------------------------------------------------------------------
import data_loader as dl
import generate_report as report
import sSFR
import morphologies as morph
import gz1_recovery
import analysis as anl
import exploration_dom
import exploration_coulours
import exploration_morph
import exploration_ssfr
import exploration_mvt_tcross
import extended_specialness
import luminosity_function
import ssfr_robustness
import descriptive_trends
import ssfr_quality_audit



print("Done")

# endregion

def clean(sample):
    """ Removes spurious groups comming from Lim group 3688

        The exclusion is documented in the manuscript methods: one member has
        z = 0.048 while the six others lie at z = 0.032-0.034, and the
        outlier enters both the Control4B and Control4C quartets, inflating
        their velocity dispersions to ~2000 km/s (1979 and 2042 km/s).

        Parameters
        ----------
        sample : dict
            Dictionary containing the samples of galaxies and groups

        Returns
        -------
        sample : dict
            Cleaned dictionary containing the samples of galaxies and groups
    """
    for name in co.CONTROL:
        gals, groups = name + co.GASUFF, name + co.GRSUFF
        report.append_json(f'{name}_Groups_pre3688_N', int(sample[groups]['Group'].nunique()), build=True)
        report.append_json(f'{name}_Gals_pre3688_N', int(len(sample[gals])), build=True)
        sample[gals] = sample[gals][sample[gals]['Group'] != 3688]
        sample[groups] = sample[groups][sample[groups]['Group'] != 3688]
        report.append_json(f'{name}_Groups_N', int(sample[groups]['Group'].nunique()), build=True)
        report.append_json(f'{name}_Gals_N', int(len(sample[gals])), build=True)

    return sample


def load_data():
    """ Load or rebuild the data sample.

        Parameters
        ----------
        None

        Returns
        -------
        sample : dict
            Dictionary containing the samples of galaxies and groups
    """
    
    if co.VERBOSE:
        print("Loading data")

    if co.REBUILD_SAMPLE:
        report.initialise_json(build=True)
        sample = load_data_build()
        sample = clean(sample)
        sample = dl.correct_group_distance_scales(sample)
        if co.VERBOSE:
            print("Classifying morphologies")
        sample = morph.classify_all_samples(sample)

        sample = morph.add_morphology_fractions_to_groups(sample)

        if co.VERBOSE:
            print("Calculating sSFR properties")
        sample = sSFR_properties(sample)

        report.finalize_json(build=True)
        if co.VERBOSE:
            print("Saving processed samples to disk")
        with open(co.DATA_PATH + co.PROCESS_SAMPLES, "wb") as file:
            pkl.dump(sample, file)

    else:
        if co.VERBOSE:
            print("Loading processed samples from disk")
        with open(co.DATA_PATH + co.PROCESS_SAMPLES, "rb") as file:
            sample = pkl.load(file)
        sample = dl.correct_group_distance_scales(sample)
        sample = morph.classify_all_samples(sample, record_build_counts=False)
        sample = morph.add_morphology_fractions_to_groups(sample)
        if "SDSS_withAGN" in sample:
            dl.plot_bpt(sample["SDSS_withAGN"], name="BPT_diagram")

    # GZ1 votes missing from the DR16 join are recovered through the DR7
    # archive (rule frozen in results/referee_freeze_20261120). The cached
    # pickle keeps the DR16 votes, so the recovery is applied at load time.
    sample = gz1_recovery.apply_to_sample(sample)
    sample = morph.add_morphology_fractions_to_groups(sample)
    report.append_json("gz1_dr7_recovery", gz1_recovery.summary(sample))

    return sample


def load_data_build():
    """Rebuild the processed catalogue from raw CSV inputs and SDSS enrichments."""
        
    sample = dl.load_previous_samples()
    report.append_json('CG4_Gals_withsplit_N', len(sample['CG4_Gals']), build=True)
    report.append_json('CG4_Groups_withsplit_N', len(sample['CG4_Groups']), build=True)  

    if co.VERBOSE:
        print("\nRemoving split CG galaxies and groups")
    sample['CG4_Gals'],sample['CG4_Groups'] = dl.remove_split_CG(sample['CG4_Gals'],
                                                                 sample['CG4_Groups'])
    report.append_json('CG4_Gals_nonsplit_N', len(sample['CG4_Gals']), build=True)
    report.append_json('CG4_Groups_nonsplit_N', len(sample['CG4_Groups']), build=True)                                                          
    if co.VERBOSE:
        print(f"   {len(sample['CG4_Gals'])} galaxies left in CG4_Gals")
        print(f"   {len(sample['CG4_Groups'])} groups left in CG4_Groups")
        print("\n")

    for cat in [name+co.GASUFF for name in co.SAMPLE.keys()]:
        sample[cat] = dl.sanitize_ssfr(sample[cat])

    if co.VERBOSE:
        print("Loading SDSS data")
    SDSS_withAGN, SDSS  = dl.load_SDSS()
    if co.VERBOSE:
        print(f"   {len(SDSS)} galaxies loaded from the SDSS in our redshift and magnitude range")
        print("\n")
    sample['SDSS'] = SDSS
    sample['SDSS_withAGN'] = SDSS_withAGN

    if co.VERBOSE:
        print("Enriching samples with Zoo morphologies from SDSS")  
    morphologies = ['p_E', 'p_S'] 
    for cat in [name+co.GASUFF for name in co.SAMPLE.keys()]:
        sample[cat] = sample[cat].drop(columns=morphologies, 
                                       errors='ignore')
        sample[cat]['objid'] = sample[cat]['objid'].astype('int64')
        SDSS_withAGN['objid'] = SDSS_withAGN['objid'].astype('int64')
        sample[cat] = pd.merge(sample[cat], SDSS_withAGN[['objid']+morphologies], 
                               how='left', on='objid')

    sample = dom.assess_dom(sample)
    return sample

def sSFR_properties(sample): 
    """Compute the sSFR-derived quantities, figures and report entries."""

    sample, non_quenched, fit_results, f_interp = sSFR.compute_status(sample)
    report.append_json('sSFR_interp', f_interp, build=True)
    main_sequence = sample['SDSS'][sample['SDSS']['sSFR_status']=='Starforming'][['lgm','sSFR']]

    # Plot main sequence and get coefficients model
    # Save them 
    MS_coeffs = sSFR.plot_main_sequence_models(main_sequence)
    with open(co.DATA_PATH + co.PROCESS_SAMPLES, "wb") as file:
            pkl.dump(sample, file)

    for cat in [name+co.GASUFF for name in co.SAMPLE.keys()]:
        sample[cat] = sSFR.add_MS_offset(sample[cat], MS_coeffs)
    
    model = sSFR.fit_ssfr_vs_lgm_poly(main_sequence, order=2)
    sSFR.add_MS_residuals(sample, model, suffix=co.GASUFF, non_sf_value=np.nan)
    sSFR.plot_main_sequence_residuals(sample, figname='main_sequence_residuals')
    significance = sSFR.compare_main_sequence_residuals_bootstrap(sample)
    # Report main sequence residuals significance
    for name, pval in significance.items():
        # report.append_json('pval_MSresiduals_'+name, gu.numformat(pval, prec=1), build=True)
        report.append_json('pval_MSresiduals_'+name, pval, build=True)

 
    for cat in [name+co.GASUFF for name in co.SAMPLE.keys()]+['SDSS']:
        status_series = sample[cat]['sSFR_status']
        n_classified = int(status_series.isin(co.sSFR_status).sum())
        n_missing = int((status_series == co.NosSFR_LABEL).sum())
        for status in co.sSFR_status:
            n_status = int((status_series == status).sum())
            report.append_json(f'{cat}_N{status}', n_status, build=True)
            # fractions are quoted among *classified* galaxies only
            report.append_json(f'{cat}_N{status}_pc',
                               f'{100*n_status/n_classified:.1f}', build=True)
        # missing sSFR: counts only, never a class; percentage of the whole
        report.append_json(f'{cat}_N{co.NosSFR_LABEL}', n_missing, build=True)
        report.append_json(f'{cat}_N{co.NosSFR_LABEL}_pc',
                           f'{100*n_missing/len(sample[cat]):.1f}', build=True)
        report.append_json(f'{cat}_Nclassified', n_classified, build=True)
        
    for cat in [name+co.GASUFF for name in co.SAMPLE.keys()]:
        sSFR.add_excess(sample[cat], f_interp)

    if co.VERBOSE:
        print("   Plotting sSFR gaussian mixture")
    sSFR.plot_density_original_vs_GMMfit(non_quenched[['lgm', 'sSFR']].values, fit_results, name="density_original_vs_GMMfit") 

    if co.VERBOSE:
        print("   Plotting sSFR classification and decision boundary")
    sSFR.plot_classification(non_quenched, sample['SDSS'], fit_results, f_interp, name='sSFR_classification')

    if co.VERBOSE:
        print("   Plotting galaxies sSFR")
    sSFR.plot_galaxies(sample['SDSS'], sample['CG4_Gals'], name='galaxies_sfr')

    if co.VERBOSE:
        print("   Plotting residual distribution")
    sSFR.plot_residual_distribution(non_quenched,f_interp, name="residual_sSFR_histogram", )

    results = sSFR.compare(sample, Verbose=True)
    for name,pval in results.items():
        report.append_json('pval_'+name, gu.pvalue_latex(pval), build=True)

    return(sample)

def morph_properties(sample):
    """Run the morphology analyses that populate the report JSON."""

    morph.stats(sample)
    morph.morph_sSFR(sample)
    morph.BGGs_analysis(sample)


def ssfr_report_properties(sample):
    """Write per-run sSFR comparison results used directly by the paper."""

    results = sSFR.compare(sample, Verbose=True)
    for name, pval in results.items():
        report.append_json('pval_' + name, gu.pvalue_latex(pval))

    sSFR.BGGs_analysis(sample)
    sSFR.missingness_summary(sample)

def correlations_by_morph(sample):
    """Generate the morphology-split correlation products."""

    if co.VERBOSE:
        print("Analyzing correlations by morphology...")

# def dom_properties(sample):


def run_explorations(sample):
    """Execute the factorized exploration modules used by the paper pipeline."""

    if co.VERBOSE:
        print("Running exploration analyses")

    exploration_dom.run(sample)
    exploration_coulours.run(sample)
    exploration_morph.run(sample)
    exploration_ssfr.run(sample)
    exploration_mvt_tcross.run(sample)


def main():
    """Run the configured analysis pipeline and regenerate the paper outputs."""
    
    if co.RENDER_PAPER_ONLY:
        if co.VERBOSE:
            print("Rendering paper from existing JSON outputs")
        report.generate_report()
        return

    report.initialise_json()
    sample = load_data()

    try:
        lf_results = luminosity_function.run_luminosity_function_analysis(sample)
    except Exception as exc:
        lf_results = {
            "status": "failed",
            "reason": "analysis_exception",
            "error": f"{exc.__class__.__name__}: {exc}",
        }
        if co.VERBOSE:
            print(f"[luminosity function] failed: {exc}")
    report.append_json("luminosity_function", lf_results)

    ssfr_report_properties(sample)
    morph_properties(sample)

    report.append_json("descriptive_mass_trends", descriptive_trends.run(sample))
    report.append_json("ssfr_quality_audit", ssfr_quality_audit.run(sample))

    sSFR.split_by_fertility(sample)
    sSFR.split_by_BGG_fertility(sample)
    sSFR.satellites_split_by_BGG_fertility(sample)

    run_explorations(sample)
    ssfr_robustness.run(sample)
    extended_specialness.run_extended_specialness(sample)

    # gary-r2 additions: exploratory second-order battery (appendix) and the
    # sample-definition schematic (Fig. 1); both consume the group samples.
    import second_order_battery
    import schematic_figure
    report.append_json(
        "second_order_battery", second_order_battery.run_second_order_battery(sample)
    )
    report.append_json(
        "schematic_figure",
        schematic_figure.run_schematic_figure(sample, output_dir=co.FIGURES_PATH),
    )

    # CG4-in-parent-quartet overlap summary (appendix table): the Lim groups
    # whose would-be Control4C quartet contains a CG4 galaxy, by CG4 class.
    import identity
    overlap_table = identity.cg4_in_pc_quartets_table()
    class_totals = (
        pd.read_csv(co.DATA_PATH + "CG4_Groups.csv")
        .groupby("Class")["Group"]
        .nunique()
    )
    overlap = {
        "n_lim_groups": int(overlap_table["lim_group"].nunique()),
        "n_galaxies": int(len(overlap_table)),
        "by_class": {
            str(class_name): {
                "n_cg4_groups": int(part["cg4_group"].nunique()),
                "n_cg4_groups_total": int(class_totals.get(class_name, 0)),
                "n_lim_groups": int(part["lim_group"].nunique()),
                "n_galaxies": int(len(part)),
            }
            for class_name, part in overlap_table.groupby("cg4_class")
        },
    }
    _, exact_overlap = identity.cg4_projected_core_overlap()
    overlap["non_isolated_projected_core"] = exact_overlap
    report.append_json("cg4_pc_quartet_overlap", overlap)
    

    # correlations_by_morph(sample)

    # gary-r2 read-only diagnostics (D1-D7) are mirrored into results.json so
    # the block survives pipeline reruns; the canonical file lives under
    # results/diagnostics/gary_r2/ and is what the template reads as ``diag``.
    diagnostics = report._load_gary_r2_diagnostics()
    if diagnostics:
        report.append_json("diagnostics_gary_r2", diagnostics)

    report.finalize_json()

    # The manuscript now depends on the Paper II satellite analysis. Refresh
    # it after a full legacy rebuild, while keeping render-only runs cheap.
    from src.cores.run import main as generate_paper_ii
    generate_paper_ii(["--paper"])


if __name__ == "__main__":
    main()
