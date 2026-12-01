#!/usr/bin/env python3
"""Export the 23 Leaf2Loci manuscript tables from pipeline outputs.

No GWAS, PLINK, GEMMA, bootstrap, locus matching, or candidate selection is run.
Read source values for formatting and aggregation, with the statistical exceptions described below.

Usage (from repository root):
    python scripts/publication/export_manuscript_tables.py --root .
    python scripts/publication/export_manuscript_tables.py --root . --allow-partial

Outputs:
    results/publication/tables/main/Table_1.csv, Table_2.csv
    results/publication/tables/supplementary/Table_S1.csv ... Table_S21.csv
    results/publication/tables/export_audit.csv

Table S5 computes Pearson, Spearman and Kendall tau-b correlations by family
from the Figure 1 observations using SciPy. Table S13 computes two-sided
exact Clopper-Pearson confidence intervals from the Step 10 counts.

Check exported values against the manuscript tables before release.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


class ExportError(RuntimeError):
    """A source result is missing, ambiguous, or inconsistent."""


REPS = (("raw", "Untransformed"), ("boxcox", "Box-Cox"))
MODELS = (("primary_grm_cross", "GRM + cross-membership"),
          ("sensitivity_grm_only", "GRM-only"))
TRAITS = (("AI median", "AI-derived severity"), ("Visual midpoint", "Visual severity"),
          ("Visual", "Visual severity"))
F1 = "15_figures/Figure_01_phenotypic_representation/"
F5 = "15_figures/Figure_05_literature_supported_candidates/"


def required(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ExportError(f"Source missing required columns: {missing}; available={list(frame.columns)}")
    return frame


def single(frame: pd.DataFrame, **conditions) -> pd.Series:
    for key in conditions:
        required(frame, key)
    selected = frame
    for key, value in conditions.items():
        if isinstance(value, bool):
            selected = selected.loc[selected[key].map(as_bool).eq(value)]
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            vals = pd.to_numeric(selected[key], errors="coerce")
            selected = selected.loc[np.isclose(vals.to_numpy(dtype=float), float(value), rtol=0, atol=1e-8)]
        else:
            selected = selected.loc[selected[key].astype(str).str.casefold().eq(str(value).casefold())]
    if len(selected) != 1:
        raise ExportError(f"Expected exactly one row for {conditions}; found {len(selected)}")
    return selected.iloc[0]


def as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        raise ExportError("Missing Boolean flag")
    val = str(value).strip().lower()
    if val in ("true", "1", "yes", "y"):
        return True
    if val in ("false", "0", "no", "n"):
        return False
    raise ExportError(f"Invalid Boolean flag {value!r}")


def numeric(value) -> float:
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ExportError(f"Expected numeric source value; got {value!r}") from exc
    if not math.isfinite(result):
        raise ExportError(f"Non-finite source value {value!r}")
    return result


def integer(value) -> int:
    n = numeric(value)
    if not n.is_integer():
        raise ExportError(f"Expected integral value; got {value!r}")
    return int(n)


def fmt(value, decimals: int) -> str:
    """Format two-decimal table entries with exact decimal half-up rounding.

    Use standard numeric formatting for other precisions.
    """
    number = numeric(value)
    if decimals == 2:
        return format(
            Decimal(str(number)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
            ".2f",
        )
    return f"{number:.{decimals}f}"


def pct(value, decimals: int = 1) -> str:
    return fmt(100 * numeric(value), decimals)


def count_pct(count, total, decimals=1) -> str:
    a, n = integer(count), integer(total)
    if n <= 0 or a < 0 or a > n:
        raise ExportError(f"Invalid count/denominator: {a}/{n}")
    return f"{a}/{n} ({100*a/n:.{decimals}f}%)"


def n_pct(count, total, decimals=1) -> str:
    a, n = integer(count), integer(total)
    if n <= 0 or a < 0 or a > n:
        raise ExportError(f"Invalid count/denominator: {a}/{n}")
    return f"{a} ({100*a/n:.{decimals}f}%)"


def p_emp(value) -> str:
    p = numeric(value)
    if p < 0 or p > 1:
        raise ExportError(f"p-value not in [0,1]: {p}")
    return f"{p:.5f}" if p <= 0.00011 else f"{p:.4f}"


def rep_label(raw) -> str:
    val = str(raw).strip().casefold().replace("-", "").replace("_", "").replace(" ", "")
    if val in ("raw", "untransformed"):
        return "Untransformed"
    if val == "boxcox":
        return "Box-Cox"
    raise ExportError(f"Unrecognized phenotype scale: {raw!r}")


def safe_write(path: Path, frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ExportError("Refusing to export empty table")
    if frame.columns.duplicated().any():
        raise ExportError("Duplicate output column labels")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", na_rep="")


class Sources:
    def __init__(self, root: Path, results_root: Path | None = None):
        self.root = root.resolve()
        self.results_root = (results_root or self.root / "results").resolve()
        self.used: list[Path] = []

    def csv(self, relative: str) -> pd.DataFrame:
        path = self.results_root / relative
        if not path.is_file():
            raise ExportError(f"Missing pipeline output: {path}")
        self.used.append(path)
        return pd.read_csv(path, low_memory=False)

    def snapshot(self) -> dict:
        path = self.results_root / "03_genotype_qc/parameters_used.json"
        if not path.is_file():
            raise ExportError(f"Missing genotype-QC parameter snapshot: {path}")
        self.used.append(path)
        return json.loads(path.read_text(encoding="utf-8"))


def t1(s: Sources):
    df = s.csv("14_genetic_correlation/genetic_correlations_pairwise.csv")
    required(df, "transformation", "cross_covariate", "Vg_covariance", "rg_report",
             "Ve_covariance", "residual_correlation_report")
    rows = []
    for rep, label in REPS:
        for cross, model in ((True, "GRM + cross-membership"), (False, "GRM-only")):
            r = single(df, transformation=rep, cross_covariate=cross)
            rows.append({"Scale": label, "Model": model, "CovG": fmt(r.Vg_covariance, 6),
                         "rG": fmt(r.rg_report, 3), "CovE": fmt(r.Ve_covariance, 6),
                         "rE": fmt(r.residual_correlation_report, 3)})
    return pd.DataFrame(rows)


def t2(s: Sources):
    overlap = s.csv("09_overlap/pairwise_overlap_summary.csv")
    perm = s.csv("09_overlap/permutation_test/ai_visual_overlap_permutation_summary.csv")
    required(overlap, "comparison_id", "n_left_loci", "n_right_loci", "n_matched_shared_loci", "jaccard")
    required(perm, "comparison_id", "is_primary_overlap_definition", "null_shared_mean", "null_shared_q025",
             "null_shared_q975", "empirical_p_greater_overlap", "observed_shared_loci")
    rows = []
    for rep, label in REPS:
        a = single(overlap, comparison_id=f"AI_vs_VIS_{rep}")
        b = single(perm, comparison_id=f"AI_vs_VIS_{rep}", is_primary_overlap_definition=True)
        if integer(a.n_matched_shared_loci) != integer(b.observed_shared_loci):
            raise ExportError(f"Step 09/09b observed overlap mismatch for {rep}")
        rows.append({"Scale": label, "AI loci": integer(a.n_left_loci),
                     "Visual loci": integer(a.n_right_loci), "Matched pairs": integer(a.n_matched_shared_loci),
                     "Jaccard": fmt(a.jaccard, 3),
                     "Null mean and 95% interval":
                         f"{fmt(b.null_shared_mean,0)} [{round(numeric(b.null_shared_q025))}–{round(numeric(b.null_shared_q975))}]",
                     "pemp": p_emp(b.empirical_p_greater_overlap)})
    return pd.DataFrame(rows)


def s1(s: Sources):
    df = s.csv("01_phenotypes/visual_score_mapping.csv")
    required(df, "visual_score", "range_low_pct", "range_high_pct", "midpoint_pct")
    df = df.loc[df.visual_score.astype(int).between(1, 9)].sort_values("visual_score")
    if df.visual_score.astype(int).tolist() != list(range(1, 10)):
        raise ExportError("Expected visual-score rows 1 through 9 exactly")
    out = []
    for r in df.itertuples(index=False):
        low, high = numeric(r.range_low_pct), numeric(r.range_high_pct)
        interval = f"{low:g}–{high:g}" if high != low else f"{low:g}"
        out.append({"Visual score": int(r.visual_score), "Severity interval (%)": interval,
                    "Midpoint used (%)": f"{numeric(r.midpoint_pct):g}"})
    return pd.DataFrame(out)


def get_nested(o, *keys):
    for k in keys:
        if not isinstance(o, dict) or k not in o:
            raise ExportError(f"QC parameter snapshot missing field: {'.'.join(keys)}")
        o = o[k]
    return o


def s2(s: Sources):
    cfg = s.snapshot()
    qc = get_nested(cfg, "genotype_qc")
    # Convert fractional QC thresholds to percentages.
    criteria = [
        ("Marker missingness before sample QC", "–",
         f"> {100*numeric(get_nested(qc,'relaxed_snp_missingness')):g}% excluded before sample-missingness estimation"),
        ("Sample missingness",
         f"> {100*numeric(get_nested(qc,'sample_missingness','warning')):g}%",
         f"> {100*numeric(get_nested(qc,'sample_missingness','removal')):g}%"),
        ("Residual heterozygosity",
         f"> {100*numeric(get_nested(qc,'residual_heterozygosity','warning')):g}%",
         f"> {100*numeric(get_nested(qc,'residual_heterozygosity','removal')):g}%"),
        ("Genotype concordance", f"> {numeric(get_nested(qc,'near_duplicate','warning_concordance')):g}",
         f"> {numeric(get_nested(qc,'near_duplicate','automatic_removal_concordance')):g} for near-duplicate removal"),
        ("Final marker missingness", "–", "Any remaining missing call removed"),
        ("Invariant markers", "–", "Removed"),
        ("Genotype imputation", "–", "None"),
        ("Hardy–Weinberg filtering", "–", "Not applied"),
    ]
    # The last four entries describe QC rules implemented in Steps 03–04.
    return pd.DataFrame(criteria, columns=["QC criterion", "Warning / review", "Automatic exclusion or final rule"])


def fig1_summary(s: Sources):
    return single(s.csv(F1+"Figure_01_phenotypic_representation_correlations.csv"))


def s3(s: Sources):
    r = fig1_summary(s)
    return pd.DataFrame([
        {"Phenotype": "AI-derived severity", "n": integer(r["n"]), "Mean (%)": fmt(r["ai_mean"],2),
         "Median (%)": fmt(r["ai_median_median"],2), "SD": fmt(r["ai_sd"],2),
         "Min (%)": fmt(r["ai_min"],2), "Max (%)": fmt(r["ai_max"],2)},
        {"Phenotype": "Visual severity", "n": integer(r["n"]), "Mean (%)": fmt(r["visual_mean"],2),
         "Median (%)": fmt(r["visual_midpoint_median"],2), "SD": fmt(r["visual_sd"],2),
         "Min (%)": fmt(r["visual_min"],2), "Max (%)": fmt(r["visual_max"],2)},
    ])


def s4(s: Sources):
    r = fig1_summary(s)
    return pd.DataFrame([
        {"Statistic":"Pearson r", "Estimate":fmt(r.pearson_r,4), "p-value":fmt(r.pearson_p,4)},
        {"Statistic":"Spearman ρ", "Estimate":fmt(r.spearman_rho,4), "p-value":fmt(r.spearman_p,5)},
        {"Statistic":"Kendall τb", "Estimate":fmt(r.kendall_tau_b,4), "p-value":fmt(r.kendall_p,5)},
    ])


def s5(s: Sources):
    df = s.csv(F1+"Figure_01_phenotypic_representation_plot_data.csv")
    required(df, "family", "ai_derived_severity", "visual_severity", "sample_id")
    families = ("Focus × IPZ-24727", "Sunshine × IPZ-24727")
    if set(df.family.astype(str)) != set(families):
        raise ExportError(f"Unexpected family labels in Figure 01 observations: {df.family.unique().tolist()}")
    rows=[]
    for family in families:
        sub = df.loc[df.family.astype(str).eq(family)]
        x = pd.to_numeric(sub.ai_derived_severity, errors="raise").to_numpy(float)
        y = pd.to_numeric(sub.visual_severity, errors="raise").to_numpy(float)
        if len(sub) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ExportError(f"Invalid family observations: {family}")
        pear = stats.pearsonr(x,y)
        spear = stats.spearmanr(x,y)
        kend = stats.kendalltau(x,y,variant="b")
        rows.append({"Family": family, "n": len(sub), "Pearson r": fmt(pear.statistic,3),
                     "Pearson p": fmt(pear.pvalue,3), "Spearman ρ": fmt(spear.statistic,3),
                     "Spearman p": fmt(spear.pvalue,3) if spear.pvalue >= 0.01 else fmt(spear.pvalue,6),
                     "Kendall τb": fmt(kend.statistic,3),
                     "Kendall p": fmt(kend.pvalue,3) if kend.pvalue >= 0.01 else fmt(kend.pvalue,6)})
    if sum(row["n"] for row in rows) != len(df):
        raise ExportError("Family split does not partition Figure 01 observations")
    return pd.DataFrame(rows)


def s6(s: Sources):
    a = s.csv("10b_genomewide_concordance/genomewide_concordance_summary.csv")
    b = s.csv("10b_genomewide_concordance/rank_enrichment_curve.csv")
    required(a, "representation", "n_pairwise_valid_signed_z", "pearson_signed_z", "spearman_signed_z",
             "pearson_null_mean", "pearson_null_q025", "pearson_null_q975", "pearson_signed_z_empirical_p_upper",
             "spearman_neglog10p", "spearman_neglog10p_empirical_p_upper")
    required(b, "representation", "top_percent", "top_k", "observed_overlap", "expected_overlap_independence",
             "fold_enrichment_observed", "marker_shift_empirical_p_upper")
    rows=[]
    for rep,label in REPS:
        r = single(a, representation=rep)
        rows.append({"Section":"A. Genome-wide profile correlation", "Scale":label,
                     "Valid signed-z SNPs":integer(r.n_pairwise_valid_signed_z),
                     "Pearson r":fmt(r.pearson_signed_z,3), "Spearman ρ":fmt(r.spearman_signed_z,3),
                     "Marker-shift null mean":fmt(r.pearson_null_mean,3),
                     "Null 95% interval":f"[{fmt(r.pearson_null_q025,3)}, {fmt(r.pearson_null_q975,3)}]",
                     "pemp":p_emp(r.pearson_signed_z_empirical_p_upper)})
        rows.append({"Section":"A. Association-strength rank correlation (P values)", "Scale":label,
                     "Spearman association-strength ρ":fmt(r.spearman_neglog10p,3),
                     "pemp":p_emp(r.spearman_neglog10p_empirical_p_upper)})
    for percent in (1,2,5,10,20):
        for rep,label in REPS:
            r = single(b, representation=rep, top_percent=float(percent))
            rows.append({"Section":"B. Overlap among top-ranked associations", "Scale":label,
                         "Top fraction":f"{percent}%", "k":integer(r.top_k),
                         "Observed overlap":integer(r.observed_overlap),
                         "Expected overlap":fmt(r.expected_overlap_independence,3),
                         "Fold enrichment":fmt(r.fold_enrichment_observed,2),
                         "pemp":p_emp(r.marker_shift_empirical_p_upper)})
    return pd.DataFrame(rows).fillna("")


def s7(s: Sources):
    df=s.csv("07_gwas_qc/gwas_qc_summary.csv")
    required(df,"model","phenotype","lambda_gc","n_bonferroni_significant_snps")
    traits=(("ramularia_ai_median_2025","AI-derived, untransformed"),
            ("ramularia_visual_midpoint_pct_2025","Visual, untransformed"),
            ("ramularia_ai_median_boxcox_2025","AI-derived, Box-Cox"),
            ("ramularia_visual_midpoint_pct_boxcox_2025","Visual, Box-Cox"))
    rows=[]
    for trait,label in traits:
        r1=single(df, model="primary_grm_cross", phenotype=trait)
        r2=single(df, model="sensitivity_grm_only", phenotype=trait)
        rows.append({"Phenotype and scale":label, "λGC GRM + cross":fmt(r1.lambda_gc,3),
                     "λGC GRM-only":fmt(r2.lambda_gc,3),
                     "Significant SNPs GRM + cross":integer(r1.n_bonferroni_significant_snps),
                     "Significant SNPs GRM-only":integer(r2.n_bonferroni_significant_snps)})
    return pd.DataFrame(rows)


def s8(s: Sources):
    df=s.csv("13_snp_heritability/snp_heritability_summary.csv")
    required(df,"trait_key","representation","model","pve_percent","se_pve_percent",
             "logit_delta95_lower_percent","logit_delta95_upper_percent")
    rows=[]
    for model, model_label in (("grm_plus_cross","GRM + cross membership"),("grm_only","GRM-only")):
        for trait, phenotype, scale in (("ai_median_raw","AI-derived severity","Untransformed"),
                                        ("visual_raw","Visual severity","Untransformed"),
                                        ("ai_median_boxcox","AI-derived severity","Box-Cox"),
                                        ("visual_boxcox","Visual severity","Box-Cox")):
            r=single(df,trait_key=trait,model=model)
            if rep_label(r.representation)!=scale:
                raise ExportError(f"Step 13 trait representation conflict {trait}")
            rows.append({"Phenotype":phenotype,"Scale":scale,"Model":model_label,
                         "PVE (%)":fmt(r.pve_percent,2),"SE (%)":fmt(r.se_pve_percent,2),
                         "95% interval (%)":f"{fmt(r.logit_delta95_lower_percent,2)}–{fmt(r.logit_delta95_upper_percent,2)}"})
    return pd.DataFrame(rows)


def s9(s: Sources):
    boot=s.csv("14_genetic_correlation/parametric_bootstrap/bootstrap_summary.csv")
    null=s.csv("14_genetic_correlation/null_bootstrap/null_bootstrap_summary.csv")
    required(boot,"mode","full_rg","mean_bootstrap_rg","median_bootstrap_rg","sd_bootstrap_rg",
             "percentile_95ci_low","percentile_95ci_high","fraction_rg_le_0","n_bootstrap_requested")
    required(null,"mode","observed_cov_g","null_cov_g_mean","null_cov_g_median","null_cov_g_q025",
             "null_cov_g_q975","empirical_p_cov_greater","empirical_p_cov_two_sided")
    rows=[]
    for rep,scale in REPS:
        r=single(boot,mode=rep)
        rows.append({"Section":"A. Parametric bootstrap of rG","Scale":scale,
                     "Full rG":fmt(r.full_rg,4),"Mean":fmt(r.mean_bootstrap_rg,4),
                     "Median":fmt(r.median_bootstrap_rg,4),"SD":fmt(r.sd_bootstrap_rg,4),
                     "95% percentile interval":f"[{fmt(r.percentile_95ci_low,5)}, {fmt(r.percentile_95ci_high,5)}]",
                     "Pr(rG ≤ 0)":fmt(r.fraction_rg_le_0,3),"Replicates":integer(r.n_bootstrap_requested)})
    for rep,scale in REPS:
        r=single(null,mode=rep)
        rows.append({"Section":"B. Parametric null bootstrap of genetic covariance","Scale":scale,
                     "Obs. CovG":fmt(r.observed_cov_g,6),"Null mean":fmt(r.null_cov_g_mean,6),
                     "Null median":fmt(r.null_cov_g_median,7 if rep=="raw" else 6),
                     "Null 95% interval":f"[{fmt(r.null_cov_g_q025,5)}, {fmt(r.null_cov_g_q975,5)}]",
                     "1-sided p":fmt(r.empirical_p_cov_greater,5),
                     "2-sided p":fmt(r.empirical_p_cov_two_sided,5)})
    return pd.DataFrame(rows).fillna("")


def s10(s: Sources):
    df=s.csv("14_genetic_correlation/jackknife/jackknife_summary.csv")
    keys=(('Full-data rG','full_rg'),('Mean leave-one-out rG','mean_loo_rg'),
          ('Median leave-one-out rG','median_loo_rg'),('Minimum leave-one-out rG','min_loo_rg'),
          ('Maximum leave-one-out rG','max_loo_rg'),
          ('Maximum absolute shift from full estimate','max_abs_shift_from_full'))
    rows=[]
    raw,bc=single(df,mode='raw'),single(df,mode='boxcox')
    for label,col in keys:
        required(df,col)
        rows.append({'Statistic':label,'Untransformed':fmt(raw[col],4),'Box-Cox':fmt(bc[col],4)})
    return pd.DataFrame(rows)


def s11(s: Sources):
    df=s.csv('09_overlap/ai_visual_counterpart_summary.csv')
    rows=[]
    for rep,scale in REPS:
        r=single(df,representation=rep)
        for prefix, phen in [('ai','AI-derived'),('visual','Visual')]:
            names=[f'n_{prefix}_loci',f'n_{prefix}_one_to_one_matched',
                   f'n_{prefix}_additional_counterpart_supported',f'n_{prefix}_with_any_counterpart',
                   f'n_{prefix}_phenotype_specific']
            required(df,*names)
            total,one,add,any_,none=[integer(r[k]) for k in names]
            if total!=one+add+none or any_!=one+add:
                raise ExportError(f'Step 09 counterpart class partition invalid: {rep}/{phen}')
            rows.append({'Scale':scale,'Phenotype':phen,'Total loci':total,'1:1 matched':one,
                         'Additional counterpart-supported':add,'Any counterpart support (%)':n_pct(any_,total),
                         'No qualifying counterpart':none})
    return pd.DataFrame(rows)


RULES=(('same_lead_only','Identical lead SNP only'),
       ('overlap_75pct','Same lead or ≥ 75% interval overlap'),
       ('overlap_50pct','Same lead or ≥ 50% interval overlap (primary)'),
       ('overlap_25pct','Same lead or ≥ 25% interval overlap'),
       ('any_interval_overlap','Same lead or any interval overlap'))


def s12(s: Sources):
    df=s.csv('09_overlap/overlap_sensitivity_summary.csv')
    perm=s.csv('09_overlap/permutation_test/ai_visual_overlap_permutation_summary.csv')
    required(df,'comparison_id','rule_id','n_matched_shared_loci','jaccard')
    required(perm,'comparison_id','overlap_rule_id','empirical_p_greater_overlap')
    rows=[]
    for rep,scale in REPS:
        for rule,label in RULES:
            r=single(df,comparison_id=f'AI_vs_VIS_{rep}',rule_id=rule)
            p=single(perm,comparison_id=f'AI_vs_VIS_{rep}',overlap_rule_id=rule)
            rows.append({'Scale':scale,'Matching definition':label,
                         '1:1 matched pairs':integer(r.n_matched_shared_loci),
                         'Jaccard':fmt(r.jaccard,3),'pemp':p_emp(p.empirical_p_greater_overlap)})
    return pd.DataFrame(rows)


def s13(s: Sources):
    df=s.csv('10_same_snp_effects/unique_lead_effect_summary.csv')
    rows=[]
    for rep,scale in REPS:
        r=single(df,representation=rep)
        n=integer(r.n_unique_reciprocal_lead_checks)
        k=integer(r.n_direction_concordant)
        testable=integer(r.n_direction_testable)
        if n!=testable:
            raise ExportError(f'Not all distinct lead SNPs have interpretable direction: {rep}')
        # Compute two-sided exact 95% Clopper-Pearson intervals for Table S13.
        # Step 10 reports one-sided intervals.
        ci = stats.binomtest(k,n,alternative='two-sided').proportion_ci(
            confidence_level=0.95, method='exact')
        rows.append({'Scale':scale,'Distinct lead SNPs':n,'Concordant direction':count_pct(k,n,0),
                     'Exact 95% CI':f'{100*ci.low:.1f}–{100*ci.high:.1f}%',
                     'Pearson r':fmt(r.pearson_r_standardized_effects,3),
                     'Spearman ρ':fmt(r.spearman_rho_standardized_effects,3)})
    return pd.DataFrame(rows)


def s14(s: Sources):
    df=s.csv('10c_union_lead_effects/phenotype_specific_lead_summary.csv')
    rows=[]
    for rep,scale in REPS:
        for cls,label in [('AI_specific','AI no-counterpart'),('Visual_specific','Visual no-counterpart')]:
            r=single(df,representation=rep,locus_class=cls)
            n=integer(r.n_leads)
            rows.append({'Scale':scale,'No-counterpart class':label,'Loci':n,
                         'Same effect direction':n_pct(r.n_same_direction,n),
                         'Other phenotype P < 0.05':n_pct(r.n_other_p_lt_0_05,n),
                         'Other phenotype P < 0.001':n_pct(r.n_other_p_lt_0_001,n),
                         'Other phenotype Bonferroni':n_pct(r.n_other_bonferroni,n) if integer(r.n_other_bonferroni) else '0'})
    return pd.DataFrame(rows)


def s15(s: Sources):
    df=s.csv('09_overlap/pairwise_overlap_summary.csv')
    rows=[]
    for key,label in [('AI_raw_vs_boxcox','AI-derived severity'),('VIS_raw_vs_boxcox','Visual severity')]:
        r=single(df,comparison_id=key)
        total=integer(r.n_left_loci)
        matched=integer(r.n_matched_shared_loci)
        unmatched=integer(r.n_left_unmatched_one_to_one)
        if total!=matched+unmatched:
            raise ExportError(f'Invalid within-phenotype 1:1 split: {key}')
        rows.append({'Phenotype':label,'Untransformed loci':total,'1:1 matched Box-Cox':matched,
                     'Retained (%)':fmt(100*matched/total,1),'Unmatched':unmatched})
    return pd.DataFrame(rows)


def s16(s: Sources):
    df=s.csv('09_overlap/phenotype_specific_transition_summary.csv')
    rows=[]
    for key,label in [('AI','AI no-counterpart'),('Visual','Visual no-counterpart'),('All','Combined')]:
        r=single(df,phenotype_role=key)
        n=integer(r.n_raw_phenotype_specific)
        remain=integer(r.n_remained_phenotype_specific)
        gain=integer(r.n_became_counterpart_supported)
        missing=integer(r.n_no_transformed_counterpart)
        if n!=remain+gain+missing:
            raise ExportError(f'Step 09 transition counts not a partition: {key}')
        rows.append({'Untransformed locus class':label,'Total':n,
                     'Remain without counterpart':n_pct(remain,n),
                     'Gain cross-phenotype counterpart support':n_pct(gain,n),
                     'No qualifying Box-Cox counterpart':n_pct(missing,n)})
    return pd.DataFrame(rows)


PATTERNS=(
    ('AI raw + Visual raw + AI Box-Cox + Visual Box-Cox','All four analyses'),
    ('AI raw + AI Box-Cox','AI-derived severity, both transformations'),
    ('AI raw + AI Box-Cox + Visual Box-Cox','AI untransformed + AI Box-Cox + visual Box-Cox'),
    ('Visual raw + AI Box-Cox + Visual Box-Cox','Visual untransformed + AI Box-Cox + visual Box-Cox'),
    ('Visual raw + Visual Box-Cox','Visual severity, both transformations'),
)


def s17(s: Sources):
    df=s.csv('09_overlap/candidate_region_support_patterns.csv')
    required(df,'support_pattern','n_candidate_regions','fraction_candidate_regions')
    if df.support_pattern.isna().any() or not df.support_pattern.is_unique:
        raise ExportError('Missing or duplicate candidate support patterns')
    patterns=set(df.support_pattern.astype(str))
    labels=dict(PATTERNS)
    current_patterns=[(key,label) for key,label in PATTERNS if key in patterns]
    current_patterns.extend((key,key) for key in sorted(patterns-set(labels)))
    n=sum(integer(v) for v in df.n_candidate_regions)
    if n<=0:
        raise ExportError('Empty candidate region set')
    rows=[]
    for key,label in current_patterns:
        r=single(df,support_pattern=key)
        rows.append({'Support pattern':label,'Regions':integer(r.n_candidate_regions),
                     'Fraction (%)':fmt(100*numeric(r.fraction_candidate_regions),1)})
    rows.append({'Support pattern':'Total','Regions':n,'Fraction (%)':fmt(100.0,1)})
    return pd.DataFrame(rows)


def s18(s: Sources):
    sources=s.csv('10_same_snp_effects/lead_source_effect_summary.csv')
    unique=s.csv('10_same_snp_effects/unique_lead_effect_summary.csv')
    rows=[]
    for rep,scale in REPS:
        ai=single(sources,representation=rep,lead_source='AI_lead')
        vis=single(sources,representation=rep,lead_source='Visual_lead')
        uniq=single(unique,representation=rep)
        k,n=integer(uniq.n_direction_concordant),integer(uniq.n_direction_testable)
        rows.append({'Scale':scale,'AI-lead Pearson r':fmt(ai.pearson_r_standardized_effects,3),
                     'Visual-lead Pearson r':fmt(vis.pearson_r_standardized_effects,3),
                     'Concordant signs':count_pct(k,n,0),
                     'Binomial p':f"{numeric(uniq['binomial_p_concordance_gt_0.5']):.2e}"})
    return pd.DataFrame(rows)


def s19(s: Sources):
    df=s.csv('09_overlap/candidate_regions_all.csv')
    required(df,'candidate_id','any_robust_phenotype_mac_5','any_robust_phenotype_mac_10')
    if df.candidate_id.astype(str).duplicated().any():
        raise ExportError('Candidate region IDs are not unique')
    n=len(df)
    rows=[{'Marker criterion':'Primary analysis, no additional MAF filter',
           'Supported candidate regions':f'{n}/{n}','Fraction retained (%)':'100.0'}]
    for threshold in (5,10):
        k=int(df[f'any_robust_phenotype_mac_{threshold}'].map(as_bool).sum())
        rows.append({'Marker criterion':f'MAC ≥ {threshold}','Supported candidate regions':f'{k}/{n}',
                     'Fraction retained (%)':fmt(100*k/n,1)})
    return pd.DataFrame(rows)


def s20(s: Sources):
    df=s.csv('10_same_snp_effects/reciprocal_significance_summary.csv')
    rows=[]
    for rep,scale in REPS:
        r=single(df,representation=rep)
        n=integer(r.n_shared_loci)
        rows.append({'Scale':scale,'1:1 matched pairs':n,
                     'AI lead significant for visual':count_pct(r.n_ai_leads_significant_in_visual,n),
                     'Visual lead significant for AI-derived':count_pct(r.n_visual_leads_significant_in_ai,n),
                     'Both leads significant':count_pct(r.n_loci_both_reciprocal_leads_significant,n)})
    return pd.DataFrame(rows)


def s21(s: Sources):
    df=s.csv(F5+'Figure_05_literature_supported_candidate_classification.csv')
    required(df,'candidate_gene_id','raw_ai','raw_visual','boxcox_ai','boxcox_visual')
    if df.candidate_gene_id.astype(str).duplicated().any():
        raise ExportError('Figure S3 classification has duplicate gene IDs')
    rows=[]
    for rep,scale in REPS:
        ai=df[f'{rep}_ai'].map(as_bool)
        vis=df[f'{rep}_visual'].map(as_bool)
        rows.append({'Scale':scale,'AI + visual support':int((ai & vis).sum()),
                     'AI-derived only':int((ai & ~vis).sum()),'Visual only':int((~ai & vis).sum())})
    return pd.DataFrame(rows)


EXPORTERS: dict[str, Callable[[Sources],pd.DataFrame]]={
    'Table_1':t1,'Table_2':t2,
    **{f'Table_S{i}':globals()[f's{i}'] for i in range(1,22)}
}


def sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda:fp.read(1<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2],
                        help='Leaf2Loci repository root (default: inferred when installed in scripts/publication/)')
    parser.add_argument('--results-root',type=Path,default=None,help='Override source results/ directory')
    parser.add_argument('--output-root',type=Path,default=None,
                        help='Override destination (default: ROOT/results/publication/tables)')
    parser.add_argument('--allow-partial',action='store_true',help='Return exit code 0 even if some tables fail')
    parser.add_argument('--tables',nargs='+',choices=list(EXPORTERS),default=list(EXPORTERS),
                        help='Export just selected tables, e.g. --tables Table_1 Table_S8')
    args=parser.parse_args()
    root=args.root.resolve()
    output=(args.output_root or root/'results/publication/tables').resolve()
    results_root=(args.results_root or root/'results').resolve()
    failures=[]
    audit=[]
    for table in args.tables:
        sources=Sources(root,results_root)
        target=output/('main' if table in ('Table_1','Table_2') else 'supplementary')/(table+'.csv')
        try:
            frame=EXPORTERS[table](sources)
            safe_write(target,frame)
            status='ok'
            error=''
            print(f'OK    {table:<10} {len(frame):>3} rows  {target}')
        except (Exception) as exc:
            status='failed'
            error=f'{type(exc).__name__}: {exc}'
            failures.append(table)
            # Remove stale output if export fails.
            target.unlink(missing_ok=True)
            print(f'ERROR {table:<10} {error}',file=sys.stderr)
        audit.append({'table':table,'status':status,'output_file':str(target) if status=='ok' else '',
                      'source_files':'; '.join(str(f) for f in sources.used),
                      'source_sha256':'; '.join(sha256(f) for f in sources.used),
                      'rows':len(frame) if status=='ok' else '', 'error':error})
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(audit).to_csv(output/'export_audit.csv',index=False)
    print(f'\nExported {len(audit)-len(failures)}/{len(audit)} tables. Audit: {output/"export_audit.csv"}')
    if failures:
        print(f'Failed tables: {", ".join(failures)}',file=sys.stderr)
    return 0 if not failures or args.allow_partial else 1


if __name__=='__main__':
    raise SystemExit(main())
