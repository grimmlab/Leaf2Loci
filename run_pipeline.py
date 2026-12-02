#!/usr/bin/env python3
"""Reproduce the Leaf2Loci analysis from phenotypes, stitched images or patches."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))

STAGES = {
    '01': '01_prepare_phenotypes', '02': '02_prepare_genotypes',
    '03': '03_qc_genotypes', '04': '04_finalize_genotypes',
    '05': '05_prepare_analysis_inputs', '06': '06_run_gwas',
    '07': '07_gwas_qc', '08': '08_define_loci', '09': '09_compare_loci',
    '09b': '09b_test_ai_visual_overlap', '10': '10_same_snp_effects',
    '10b': '10b_genomewide_concordance', '10c': '10c_union_lead_effects',
    '11': '11_select_candidate_genes', '11b': '11b_map_candidate_gene_aliases',
    '11c': '11c_annotate_candidate_genes', '12': '12_match_direct_literature_support',
    '12b': '12b_prioritise_candidate_genes', '13': '13_snp_heritability',
    '14': '14_genetic_correlation', '14b': '14b_genetic_correlation_jackknife',
    '14c': '14c_genetic_correlation_parametric_bootstrap',
    '14d': '14d_genetic_covariance_null_bootstrap',
    '15a': '01_plot_phenotypic_representation',
    '15b': '02_plot_phenotypic_vs_genetic_concordance',
    '15c': '03_plot_region_overlap', '15d': '04_plot_representative_loci',
    '15e': '05_plot_literature_supported_candidates', '15f': '06_plot_qq_plots',
    '16a': 'export_manuscript_tables', '16b': '16_export_publication_supplementary',
}
OUTPUTS = dict(zip(STAGES, (
    '01_phenotypes', '02_genotype_preparation', '03_genotype_qc', '04_final_genotypes',
    '05_analysis_inputs', '06_gwas', '07_gwas_qc', '08_loci', '09_overlap',
    '09_overlap/permutation_test', '10_same_snp_effects', '10b_genomewide_concordance',
    '10c_union_lead_effects', '11_candidate_genes', '11_candidate_genes/aliases',
    '11_candidate_genes/functional_annotation', '12_literature_support',
    '12_literature_support/candidate_prioritisation', '13_snp_heritability',
    '14_genetic_correlation', '14_genetic_correlation/jackknife',
    '14_genetic_correlation/parametric_bootstrap', '14_genetic_correlation/null_bootstrap',
    '15_figures/Figure_01_phenotypic_representation',
    '15_figures/Figure_02_phenotypic_vs_genetic_concordance',
    '15_figures/Figure_03_region_overlap',
    '15_figures/Figure_04_representative_loci_and_stability',
    '15_figures/Figure_05_literature_supported_candidates',
    '15_figures/Figure_S01_QQ_overlay', 'publication/tables', '16_supplementary',
)))


# Published GEMMA outputs reused only in phenotype-based fast reproduction.
# Paths are relative to the repository's results/ directory.
FAST_FILES = {
    '13': ('13_snp_heritability/snp_heritability_summary.csv',
           '13_snp_heritability/gemma_inputs/barley_gemma.fam'),
    '14': ('14_genetic_correlation/genetic_correlations_pairwise.csv',),
    '14b': ('14_genetic_correlation/jackknife/jackknife_summary.csv',
            '14_genetic_correlation/jackknife/jackknife_all_results.csv'),
    '14c': ('14_genetic_correlation/parametric_bootstrap/bootstrap_summary.csv',
            '14_genetic_correlation/parametric_bootstrap/bootstrap_all_results.csv'),
    '14d': ('14_genetic_correlation/null_bootstrap/null_bootstrap_summary.csv',
            '14_genetic_correlation/null_bootstrap/null_bootstrap_all_results.csv'),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def file(path):
    path = Path(path)
    require(path.is_file(), f'Missing file: {path}')
    return path


def digest(path):
    h = hashlib.sha256()
    with file(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tree_digest(paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(rel(path).encode() + b'\0' + digest(path).encode() + b'\n')
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def validate_fast_files(stage, branch, expected_hashes):
    for relative in FAST_FILES[stage]:
        require(digest(branch / relative) == expected_hashes[relative],
                f'Precomputed result changed: {branch / relative}')


def reuse_fast_stage(stage, branch, expected_hashes, wanted):
    import pandas as pd
    # Never overwrite an existing output with different contents. Identical
    # partial copies can safely be reused when resuming an interrupted run.
    for relative in FAST_FILES[stage]:
        source = ROOT / 'results' / relative
        target = branch / relative
        require(digest(source) == expected_hashes[relative],
                f'Published result changed: {source}')
        if target.exists():
            require(digest(target) == expected_hashes[relative],
                    f'Conflicting output: {target}; inspect and move it aside')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.fast.tmp')
            shutil.copyfile(source, temporary)
            require(digest(temporary) == expected_hashes[relative],
                    f'Copy checksum mismatch: {source}')
            temporary.replace(target)
    validate_fast_files(stage, branch, expected_hashes)
    if stage == '13':
        fam = pd.read_csv(branch / FAST_FILES['13'][1], sep=r'\s+',
                          header=None, dtype=str)
        require(fam.shape[1] >= 2 and fam[1].is_unique and set(fam[1]) == wanted,
                'Published GEMMA sample IDs differ from the analysis population')


def script_for(stage):
    folder = 'figures' if stage.startswith('15') else 'publication' if stage.startswith('16') else 'analysis'
    return ROOT / 'scripts' / folder / (STAGES[stage] + '.py')


def run(cmd, log, env):
    print('\n>>>', ' '.join(map(str, cmd)), flush=True)
    with log.open('w') as handle:
        with subprocess.Popen([str(x) for x in cmd], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                handle.write(line)
                handle.flush()
            require(proc.wait() == 0, f'Command failed; see {log}')


def read_leaves(path, release):
    import pandas as pd
    import numpy as np
    frame = pd.read_csv(file(path), dtype={'leaf_id': str, 'genotype_id': str})
    columns = ['total_leaf_pixels', 'ramularia_pixels', 'rust_pixels', 'ramularia_pct_raw', 'rust_pct_raw']
    require(len(frame) == release['expected_leaves'] and frame.genotype_id.nunique() == release['expected_image_genotypes'], 'Unexpected leaf dataset dimensions')
    require(frame.leaf_id.notna().all() and frame.genotype_id.notna().all() and frame.leaf_id.is_unique, 'Invalid leaf IDs')
    require(frame.leaf_id.str.split('_').str[0].equals(frame.genotype_id), 'Leaf/genotype ID mismatch')
    values = frame[columns].apply(pd.to_numeric, errors='raise')
    require(np.isfinite(values.to_numpy()).all() and (values >= 0).all().all(), 'Invalid leaf measurements')
    require((values.total_leaf_pixels > 0).all() and (values[['ramularia_pct_raw','rust_pct_raw']] <= 100).all().all(), 'Invalid leaf area or severity')
    return frame


def validate_stage(stage, branch, release, wanted, reps):
    import pandas as pd
    import h5py
    out = branch / OUTPUTS[stage]
    require(out.is_dir(), f'Missing stage output: {out}')
    n = release['expected_mapping_samples']
    m = release['expected_final_markers']
    if stage == '04':
        prefix = out / 'barley_population_morexV3'
        fam = pd.read_csv(file(str(prefix)+'.fam'), sep=r'\s+', header=None, dtype=str)
        bim = pd.read_csv(file(str(prefix)+'.bim'), sep=r'\s+', header=None, dtype=str)
        file(str(prefix)+'.bed')
        require(len(fam)==n and fam[1].is_unique and set(fam[1])==wanted, 'Final FAM population mismatch')
        require(len(bim)==m and bim[1].is_unique, 'Final BIM marker mismatch')
        with h5py.File(file(str(prefix)+'.h5'), 'r') as h:
            decode = lambda x: [v.decode() if isinstance(v, bytes) else str(v) for v in x]
            require(h['snps'].shape == (n,m), 'H5 dimensions mismatch')
            require(decode(h['sample_ids'][:]) == fam[1].tolist(), 'H5/FAM order mismatch')
            require(decode(h['true_snp_ids'][:]) == bim[1].tolist(), 'H5/BIM order mismatch')
    if stage == '05':
        meta = pd.read_csv(file(out/'sample_metadata_2025.csv'), dtype={'sample_id':str, 'genotype_id':str})
        ph = pd.read_csv(file(out/'phenotypes_2025.csv'), dtype={'sample_id':str})
        require(len(meta)==n and meta.sample_id.is_unique and set(meta.sample_id)==wanted, 'Analysis population mismatch')
        require(len(ph)==n and ph.sample_id.is_unique and set(ph.sample_id)==wanted, 'Phenotype population mismatch')
        counts = release['expected_cross_counts']
        require(meta.cross_covariate.value_counts().to_dict()=={0:counts['Focus_x_IPZ24727'],1:counts['Sunshine_x_IPZ24727']}, 'Family counts mismatch')
    if stage == '07':
        qc = pd.read_csv(file(out/'gwas_qc_summary.csv'))
        require(len(qc)==8 and qc.model.value_counts().to_dict()=={'primary_grm_cross':4,'sensitivity_grm_only':4}, 'Expected eight GWAS QC rows')
        require(qc.n_tested_snps.eq(m).all(), 'Unexpected GWAS marker count')
    if stage == '14b':
        df = pd.read_csv(file(out/'jackknife_all_results.csv'))
        require(len(df)==2*n and not df.duplicated(['mode','replicate']).any() and df.groupby('mode').size().to_dict()=={'raw':n,'boxcox':n}, 'Incomplete jackknife')
        file(out/'jackknife_summary.csv')
    if stage in {'14c','14d'}:
        name = 'bootstrap' if stage=='14c' else 'null_bootstrap'
        df = pd.read_csv(file(out/(name+'_all_results.csv')))
        require(len(df)==2*reps and not df.duplicated(['mode','replicate']).any() and df.groupby('mode').size().to_dict()=={'raw':reps,'boxcox':reps}, 'Incomplete bootstrap')
        if stage=='14d':
            require(df.status.isin(['completed','reused']).all(), 'Failed null bootstrap fits')
        file(out/(name+'_summary.csv'))
    if stage.startswith('15'):
        require(any(out.glob('*.png')) and any(out.glob('*.pdf')), f'Missing figure exports: {out}')
    if stage=='16a':
        audit = pd.read_csv(file(out/'export_audit.csv'))
        require(len(audit)==release['expected_manuscript_tables'] and audit.status.eq('ok').all(), 'Incomplete manuscript table export')
    if stage=='16b':
        exported = json.loads(file(out/'supplementary_export_manifest.json').read_text())['exported_files']
        require(len(exported)==release['expected_supplementary_files'], 'Incomplete supplementary export')
        for item in exported.values():
            file(out/item['filename'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['phenotypes','stitched','patches'])
    parser.add_argument('--fast', action='store_true',
                        help='Reuse published GEMMA outputs (phenotypes mode only)')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--until-step', choices=['phenotyping',*STAGES], default='16b')
    args = parser.parse_args()
    if args.fast and args.mode != 'phenotypes':
        parser.error('--fast is only available with --mode phenotypes')
    import pandas as pd
    import yaml
    import pipeline_utils as u
    os.chdir(ROOT)
    conf = u.load_config(ROOT/'config.yaml')
    release = conf['release']
    require(release['alias_source'] == 'archive', 'Release runner requires the frozen alias archive')
    path = lambda key: ROOT / conf['paths'][key]
    branch = (ROOT / release['output_root'] / args.mode).resolve()
    require(branch.is_relative_to(ROOT/'results') and branch != ROOT/'results', 'Unsafe output directory')
    require(not branch.is_relative_to(ROOT/'results/tests'), 'Test directory cannot be used for release')
    reference = path('leaf_phenotypes_2025')
    ref = read_leaves(reference, release) if args.mode=='phenotypes' or reference.is_file() else None
    cols = pd.read_excel(file(path('chip_data')), nrows=0).columns[1:].astype(str).str.strip()
    parents = set(conf['population']['parent_samples'])
    wanted = set(cols)-parents
    require(len(cols)==release['expected_raw_genotype_samples'] and cols.is_unique and parents<=set(cols) and len(wanted)==release['expected_mapping_samples'], 'Unexpected restricted genotype workbook')
    leaf = reference if args.mode=='phenotypes' else branch/'phenotyping/ramularia_leaf_level_primary_data_2025.csv'
    snapshot = copy.deepcopy(conf)
    for key, value in conf['paths'].items():
        if isinstance(value,str) and Path(value).parts and Path(value).parts[0]=='results':
            snapshot['paths'][key] = rel(branch / Path(*Path(value).parts[1:]))
    for prefix,key in u._PATH_CONTRACT.items():
        if prefix=='results' or prefix.startswith('results/'):
            snapshot['paths'][key] = rel(branch / Path(*Path(prefix).parts[1:]))
    snapshot['paths']['leaf_phenotypes_2025'] = rel(leaf)
    snapshot['paths']['grm_only_candidate_gene_results'] = rel(branch/'grm_only/11_candidate_genes')
    snapshot['snp_catalogue']['results_root'] = rel(branch)
    inputs = {k:path(k) for k in ('chip_data','leaf_phenotypes_2025','visual_scores_2025','morex_v3_snp_positions','morex_v3_gff3','gene_rulebook','gene_aliases','literature_reference','permgwas_entrypoint')}
    if ref is None:
        inputs.pop('leaf_phenotypes_2025')
    inputs.update(config=ROOT/'config.yaml', runner=Path(__file__), utils=ROOT/'scripts/pipeline_utils.py')
    for lock in ('permGWAS.commit','requirements-validated.lock','requirements-analysis.txt'):
        candidate = ROOT/'docker'/lock
        if candidate.is_file():
            inputs[lock] = candidate
    scripts = {s:script_for(s) for s in STAGES}
    if args.mode != 'phenotypes':
        inputs.update(extractor=path('leaf_extractor'), geometry=path('training_padding_geometry_2025'))
    if args.mode=='patches':
        inference=path('segmentation_inference')
        model_root=inference.parent.parent
        checkpoints=list(model_root.rglob(conf['inference']['checkpoint_filename']))
        require(len(checkpoints)==1, 'Expected exactly one segmentation checkpoint')
        inputs.update(inference=inference, checkpoint=checkpoints[0])
        collection=list(path('patches_2025').rglob('*.tiff'))
        require(len(collection)==release['expected_patches'], 'Unexpected TIFF patch count')
        require(len({p.relative_to(path('patches_2025')).parts[0] for p in collection})==release['expected_image_genotypes'], 'Unexpected patch genotype count')
        image_hash=tree_digest(collection)
        model_hash=tree_digest(list(model_root.rglob('*.py')))
        stitched=branch/'phenotyping/inference/stitched_predictions'
    elif args.mode=='stitched':
        stitched=path('stitched_predictions_2025')
        collection=[]
        for sub in ('data','predictions'):
            files=[p for p in (stitched/sub).iterdir() if p.is_file() and p.suffix.lower() in ({'.png'} if sub=='predictions' else {'.png','.jpg','.jpeg','.tif','.tiff','.bmp'})]
            require(len(files)==release['expected_leaves'], f'Unexpected stitched {sub} count')
            collection.extend(files)
        image_hash=tree_digest(collection)
        model_hash=None
    else:
        image_hash=model_hash=None
    fingerprint={'mode':args.mode,'inputs':{k:digest(v) for k,v in inputs.items()},'scripts':{k:digest(v) for k,v in scripts.items()},'image_sha256':image_hash,'segmentation_code_sha256':model_hash,'sample_ids':sorted(wanted)}
    order=list(STAGES)
    selected=[] if args.until_step=='phenotyping' else order[:order.index(args.until_step)+1]
    fast_hashes = {}
    if args.fast:
        fast_hashes = {relative: digest(ROOT / 'results' / relative)
                       for paths in FAST_FILES.values() for relative in paths}
        fingerprint['fast'] = True
        fingerprint['precomputed_sha256'] = fast_hashes
        # No release-time input checksums are supplied with the archive.
        # Sample identity and file integrity checks do not prove numerical
        # equivalence to the original GEMMA inputs.
        print('FAST: use only the original publication genotype and phenotype inputs.', flush=True)
    for tool in ('plink','gemma'):
        if selected and (tool=='plink' or ('13' in selected and not args.fast)):
            require(shutil.which(conf['tools'][tool+'_executable']) is not None, f'Missing {tool}')
    print(f'Mode: {args.mode}\nOutput: {branch}\nLeaf phenotypes: {leaf}\nStages: {selected}', flush=True)
    manifest_file=branch/'manifest.json'
    config_file=branch/'config.yaml'
    if branch.exists():
        require(args.resume, 'Output directory exists; use --resume or move it aside')
        manifest=json.loads(file(manifest_file).read_text())
        require(bool(manifest['fingerprint'].get('fast', False)) == args.fast,
                'Fast/full run mismatch; move the existing output directory aside and start a fresh run')
        require(manifest['fingerprint']==fingerprint, 'Inputs or scripts changed; start a fresh run')
        require(yaml.safe_load(file(config_file).read_text())==snapshot, 'Run configuration changed')
    else:
        require(not args.resume, 'No existing run to resume')
        manifest={'fingerprint':fingerprint,'completed':[],'generated_leaf_sha256':None}
    if args.fast:
        manifest.setdefault('reused_stages', [])
    if args.dry_run:
        print('PASS: input and configuration preflight; no outputs written.')
        return
    branch.mkdir(parents=True,exist_ok=True)
    (branch/'logs').mkdir(exist_ok=True)
    if not config_file.exists():
        config_file.write_text(yaml.safe_dump(snapshot,sort_keys=False))
    write_json(manifest_file,manifest)
    env=os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'scripts'), *([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])])
    env.update(LEAF2LOCI_CONFIG=str(config_file), LEAF2LOCI_RESULTS_DIR=str(branch), LEAF2LOCI_IMAGES_DIR=str(path('images_data_dir')), MPLBACKEND='Agg')
    def complete(stage, reused=False):
        if reused:
            manifest['reused_stages'].append(stage)
        manifest['completed'].append(stage)
        write_json(manifest_file,manifest)
        print('PASS:',stage,flush=True)
    if args.mode=='patches' and 'inference' not in manifest['completed']:
        output=stitched.parent
        require(not output.exists(), f'Partial inference output exists: {output}; move aside before resuming')
        settings=conf['inference']
        require(settings['seed']==42,'Inference script uses fixed seed 42')
        run([sys.executable,'-u',inference,'--input_dir',path('patches_2025'),'--output_dir',output,'--model_path',checkpoints[0],'--encoder',settings['encoder'],'--task',settings['task'],'--batch_size',settings['batch_size'],'--num_workers',settings['num_workers'],'--expected_genotypes',release['expected_image_genotypes'],'--expected_leaves',release['expected_leaves'],'--save_stitched'],branch/'logs/inference.log',env)
        for sub in ('data','predictions'):
            require(len(list((stitched/sub).glob('*.png')))==release['expected_leaves'], f'Incomplete stitched {sub}')
        complete('inference')
    if 'phenotyping' not in manifest['completed']:
        if args.mode!='phenotypes':
            require(not leaf.exists(), f'Partial extraction output exists: {leaf}; move aside before resuming')
            run([sys.executable,'-u',path('leaf_extractor'),'--predictions-dir',stitched/'predictions','--images-dir',stitched/'data','--padding-geometry',path('training_padding_geometry_2025'),'--output',leaf],branch/'logs/phenotyping.log',env)
        generated=read_leaves(leaf,release)
        if ref is not None:
            require(set(zip(generated.genotype_id,generated.leaf_id))==set(zip(ref.genotype_id,ref.leaf_id)), 'Leaf identities differ from publication collection')
        manifest['generated_leaf_sha256']=digest(leaf)
        complete('phenotyping')
    else:
        require(digest(leaf)==manifest['generated_leaf_sha256'], 'Leaf phenotype file changed')
    execution=conf['execution']
    bootstrap=conf['genetic_correlation']['bootstrap']
    for stage in selected:
        reps=bootstrap['fitted_model_replicates'] if stage=='14c' else bootstrap['null_model_replicates']
        if stage in manifest['completed']:
            if args.fast and stage in FAST_FILES:
                require(stage in manifest['reused_stages'], f'Missing reuse provenance: {stage}')
                validate_fast_files(stage, branch, fast_hashes)
            validate_stage(stage,branch,release,wanted,reps)
            print('SKIP:',stage)
            continue
        if args.fast and stage in FAST_FILES:
            reuse_fast_stage(stage, branch, fast_hashes, wanted)
            validate_stage(stage, branch, release, wanted, reps)
            message = f'REUSED: {stage} (published GEMMA results)'
            (branch/'logs'/f'{stage}.log').write_text(message + '\n')
            print(message, flush=True)
            complete(stage, reused=True)
            continue
        out=branch/OUTPUTS[stage]
        require(not out.exists() or stage in {'14b','14c','14d'}, f'Partial output exists: {out}; inspect and move aside before resuming')
        extra=[]
        if stage in {'10b','10c'}:
            extra=['--output-dir',rel(out)]
        if stage=='11b':
            raw=pd.read_csv(inputs['gene_aliases'],dtype=str,keep_default_na=False)
            genes=pd.read_csv(file(branch/'11_candidate_genes/primary_candidate_genes_unique.csv'),dtype=str)
            ids=set(genes.gene_id.dropna().str.strip())
            missing=ids-set(raw['Query ID'].str.strip())
            require(not missing,f'Frozen alias archive lacks {len(missing)} candidate genes: {sorted(missing)[:20]}')
            subset=branch/'11_candidate_genes/archive_subset.csv'
            raw.loc[raw['Query ID'].str.strip().isin(ids)].to_csv(subset,index=False)
            extra=['--source','archive','--archive-file','results/11_candidate_genes/archive_subset.csv']
        if stage=='14':
            extra=['--threads',str(execution['gemma_threads'])]
        if stage in {'14b','14c','14d'}:
            extra=['--workers',str(execution['bootstrap_workers']),'--threads',str(execution['gemma_threads'])]
            if stage!='14b':
                extra+=['--reps',str(reps),'--seed',str(execution['bootstrap_seed'])]
        if stage=='16a':
            extra=['--root',str(ROOT),'--results-root',str(branch),'--output-root',str(out)]
        run([sys.executable,'-u',scripts[stage],*extra],branch/'logs'/f'{stage}.log',env)
        validate_stage(stage,branch,release,wanted,reps)
        complete(stage)
    print('SUCCESS:',args.mode,'through',args.until_step,flush=True)


if __name__=='__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        raise SystemExit(f'ERROR: {exc}') from exc
