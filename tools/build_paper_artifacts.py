"""Rebuild public paper figures and inserts from saved evidence, without model inference."""
from pathlib import Path
import hashlib
import json
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.utils import sha256_file, write_json
from src.intervention_study import intervention_clusters, secondary_corrections
from src.variant_statistics import cluster_summary
from src import reviewer_diagnostics
from tools.audit_mapped_variant import audit
from tools.build_x_reports import x_inserts
from tools.count_historical_correspondence import sha256_text_lf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper/figures'
TEX = ROOT / 'paper/generated'
REVISION = 'cc09923652f0b361f73a36f382c4358dcf8b8100'


ROUND3_REPORT = ROOT / 'paper/round3/report'
ROUND3_FIGURES = {'heads': 'fig_heads', 'native': 'fig_native', 'tokenizer': 'fig_tokenizer', 'auroc': 'fig_auroc'}


def _environments(source, kind):
    """Split a generated LaTeX file into its top-level float environments."""
    found = re.findall(r'\\begin\{' + kind + r'\}.*?\\end\{' + kind + r'\}', source, flags=re.DOTALL)
    if not found:
        raise ValueError('No ' + kind + ' environments found in the Round 3 report')
    return found


def round3_inserts(inputs):
    """Copy the Round 3 report macros, tables and figures into paper/ without editing a value.

    Verification of the report itself belongs to tools/build_round3.py check. Every table, figure caption and macro is a byte-for-byte piece of the files that
    tools/build_round3.py generated from the saved Round 3 outputs. Only the graphics path of
    a figure is rewritten (to the copy in paper/figures) so that the paper, the supplement and
    the venue sources resolve it identically.
    """
    for name in ('macros.tex', 'tables.tex', 'figures.tex', 'claims.json', 'lineage.json'):
        inputs.add(ROUND3_REPORT / name)
    (TEX / 'round3_macros.tex').write_text((ROUND3_REPORT / 'macros.tex').read_text(encoding='utf-8'), newline='\n')
    tables = _environments((ROUND3_REPORT / 'tables.tex').read_text(encoding='utf-8'), 'table')
    for block in tables:
        label = re.search(r'\\label\{tab:r3-([a-z-]+)\}', block)
        if label is None:
            raise ValueError('A Round 3 table has no label')
        (TEX / ('round3_table_' + label.group(1).replace('-', '_') + '.tex')).write_text(block + '\n', newline='\n')
    figures = _environments((ROUND3_REPORT / 'figures.tex').read_text(encoding='utf-8'), 'figure')
    for block in figures:
        label = re.search(r'\\label\{fig:r3-([a-z]+)\}', block)
        if label is None or label.group(1) not in ROUND3_FIGURES:
            raise ValueError('Unexpected Round 3 figure')
        key = label.group(1)
        source_pdf = ROUND3_REPORT / (ROUND3_FIGURES[key] + '.pdf')
        inputs.add(source_pdf)
        (OUT / ('round3_' + key + '.pdf')).write_bytes(source_pdf.read_bytes())
        reference = 'round3/report/' + ROUND3_FIGURES[key] + '.pdf'
        if reference not in block:
            raise ValueError('Round 3 figure path changed: ' + key)
        (TEX / ('round3_figure_' + key + '.tex')).write_text(block.replace(reference, 'figures/round3_' + key + '.pdf') + '\n', newline='\n')


PLANTED = ROOT / 'paper/planted'


def _pc_num(value, digits):
    return f'{value:.{digits}f}'


def _pc_ci(entry, digits=2):
    low, high = entry['wilson95']
    return f"{entry['successes']}/{entry['n']} = {_pc_num(entry['rate'], digits)} [{_pc_num(low, digits)}, {_pc_num(high, digits)}]"


def _pc_tex_text(text):
    """Escape the plain-text criterion descriptions of the planted-control design for LaTeX."""
    text = text.replace('%', r'\%').replace('>=', r'$\ge$').replace('<=', r'$\le$').replace('|t|', r'$|t|$').replace('|effect|', r'$|$effect$|$')
    return text.replace('_', r'\_')


def planted_macros(summary, posthoc):
    """Typed macros for the synthetic planted-mechanism control, every value read from summary.json (and the post hoc receipt)."""
    cond, cal, der = summary['conditions'], summary['calibration'], summary['derived']
    crit = summary['criteria']
    met = [c['id'] for c in crit if c['met']]
    missed = [c['id'] for c in crit if not c['met']]
    ids = ', '.join(missed[:-1]) + ' and ' + missed[-1]
    pooled_tight, pooled_loose, anchor = cal['pooled/tight'], cal['pooled/loose'], cal['anchor_gaussian']
    dist = cond['distributed']
    values = {
        'Seeds': str(cond['planted']['n_seeds']),
        'DetPlantedK': str(cond['planted']['selected_detected']['successes']),
        'DetPlantedRate': _pc_num(cond['planted']['selected_detected']['rate'], 2),
        'DetPlantedLow': _pc_num(cond['planted']['selected_detected']['wilson95'][0], 2),
        'DetPlantedHigh': _pc_num(cond['planted']['selected_detected']['wilson95'][1], 2),
        'DetRepK': str(cond['planted_rep']['selected_detected']['successes']),
        'DetRepRate': _pc_num(cond['planted_rep']['selected_detected']['rate'], 2),
        'DetRepLow': _pc_num(cond['planted_rep']['selected_detected']['wilson95'][0], 2),
        'DetRepHigh': _pc_num(cond['planted_rep']['selected_detected']['wilson95'][1], 2),
        'LearnedPlanted': posthoc['planted'],
        'LearnedRep': posthoc['planted_rep'],
        'RecoveryMedian': _pc_num(cond['planted']['selected_recovery']['median'], 3),
        'PlantedMedianEffect': _pc_num(der['planted_median_selected_effect'], 2),
        'DecoyAnyK': str(cond['null_decoy']['any_head_flagged']['successes']),
        'DecoyAnyRate': _pc_num(cond['null_decoy']['any_head_flagged']['rate'], 2),
        'NoiseAnyK': str(cond['null_noise']['any_head_flagged']['successes']),
        'NoiseAnyRate': _pc_num(cond['null_noise']['any_head_flagged']['rate'], 2),
        'DecoyMaxEffect': _pc_num(cond['null_decoy']['max_abs_effect']['mean'], 3),
        'NoiseMaxEffect': _pc_num(cond['null_noise']['max_abs_effect']['mean'], 4),
        'DecoyMaterialK': str(der['null_decoy_material_flag']['successes']),
        'NoiseMaterialK': str(der['null_noise_material_flag']['successes']),
        'DistDetK': str(dist['selected_detected']['successes']),
        'DistRankOneK': str(dist['selected_rank1']['successes']),
        'DistAnyK': str(dist['any_head_flagged']['successes']),
        'DistTopShare': _pc_num(dist['layer0_top_share']['median'], 2),
        'PlantedTopShare': _pc_num(cond['planted']['layer0_top_share']['median'], 2),
        'DistRankOneHeads': str(len(dist['layer0_rank1_head_counts'])),
        'DistRankOneMax': str(max(dist['layer0_rank1_head_counts'].values())),
        'CaseTight': _pc_num(pooled_tight['case_t_per_head']['rate'], 3),
        'ClusterTight': _pc_num(pooled_tight['cluster_t_per_head']['rate'], 4),
        'CaseLoose': _pc_num(pooled_loose['case_t_per_head']['rate'], 3),
        'ClusterLoose': _pc_num(pooled_loose['cluster_t_per_head']['rate'], 4),
        'IccTight': _pc_num(pooled_tight['mean_icc']['mean'], 2),
        'IccLoose': _pc_num(pooled_loose['mean_icc']['mean'], 2),
        'AnchorCase': _pc_num(anchor['case_t_per_head']['rate'], 4),
        'AnchorCluster': _pc_num(anchor['cluster_t_per_head']['rate'], 3),
        'FwerClusterTight': _pc_num(pooled_tight['cluster_signflip_familywise']['rate'], 3),
        'FwerClusterLoose': _pc_num(pooled_loose['cluster_signflip_familywise']['rate'], 3),
        'FwerCaseTight': _pc_num(pooled_tight['case_signflip_familywise']['rate'], 3),
        'FwerDecoyTight': _pc_num(cal['null_decoy/tight']['cluster_signflip_familywise']['rate'], 3),
        'FwerNoiseTight': _pc_num(cal['null_noise/tight']['cluster_signflip_familywise']['rate'], 4),
        'SkewDecoy': _pc_num(cal['null_decoy/tight']['mean_abs_skew']['mean'], 1),
        'CritMet': str(len(met)),
        'CritTotal': str(len(crit)),
        'CritMissed': ids,
    }
    lines = ['% Generated by tools/build_paper_artifacts.py from paper/planted/summary.json; do not edit.']
    lines += [f'\\providecommand{{\\pc{name}}}{{{value}}}' for name, value in values.items()]
    return '\n'.join(lines) + '\n'


def planted_tables(summary):
    """Compact condition table (main text), the criteria table and the case-level versus cluster-level table (supplement)."""
    cond, cal = summary['conditions'], summary['calibration']
    labels = [('planted', 'Planted, 10-mer'), ('planted_rep', 'Planted, 12-mer (replication)'),
              ('distributed', 'Side channel to all layer-0 heads'), ('null_decoy', 'Null: decoy label rule'), ('null_noise', 'Null: label noise')]
    material = summary['derived']
    rows = []
    for key, label in labels:
        c = cond[key]
        flag = {'null_decoy': material['null_decoy_material_flag'], 'null_noise': material['null_noise_material_flag']}.get(key)
        rows.append([label, _pc_ci(c['selected_detected']), _pc_ci(c['any_head_flagged']), _pc_ci(flag) if flag else 'n/a'])
    summary_tex = '\n'.join([r'\begin{tabular}{p{.27\linewidth}p{.22\linewidth}p{.22\linewidth}p{.19\linewidth}}', r'\toprule',
        r'Condition (20 seeds each) & Head $(0,0)$ detected & Any head adj.\ $p\le0.05$ & Same, with $|$effect$|\ge5\%$ of planted \\', r'\midrule',
        *[' & '.join(row) + r' \\' for row in rows], r'\bottomrule', r'\end{tabular}'])
    crit_rows = []
    for c in summary['criteria']:
        threshold = ('between ' + str(c['threshold'])) if isinstance(c['threshold'], list) else f"{c['op'].replace('>=', r'$\ge$').replace('<=', r'$\le$')} {c['threshold']}"
        crit_rows.append([c['id'], _pc_tex_text(c['description']), f"{c['value']:.4g}", threshold, 'met' if c['met'] else r'\textbf{NOT MET}'])
    criteria_tex = '\n'.join([r'\begin{longtable}{@{}l p{.49\linewidth} r l l@{}}', r'\toprule', r'ID & Criterion (fixed before the run) & Observed & Threshold & Outcome \\', r'\midrule', r'\endhead',
        *[' & '.join(row) + r' \\' for row in crit_rows], r'\bottomrule', r'\end{longtable}'])
    cal_rows = []
    for key, label in [('anchor_gaussian', 'Gaussian anchor (20 clusters of 3, $\\rho=0.7$)'), ('pooled/loose', 'Trained nulls, loose blocks'), ('pooled/tight', 'Trained nulls, tight blocks'),
                       ('null_decoy/tight', 'Decoy null, tight blocks'), ('null_noise/tight', 'Noise null, tight blocks')]:
        c = cal[key]
        cal_rows.append([label, f"{c['mean_icc']['mean']:.2f}", f"{c['design_effect']['mean']:.2f}", f"{c['case_t_per_head']['rate']:.4f}", f"{c['cluster_t_per_head']['rate']:.4f}",
                         f"{c['case_signflip_familywise']['rate']:.3f}", f"{c['cluster_signflip_familywise']['rate']:.3f}"])
    cal_tex = '\n'.join([r'\begin{tabular}{p{.34\linewidth}rrrrrr}', r'\toprule',
        r'Source & ICC & Design eff. & Case $t$ & Cluster $t$ & Case flip FWER & Cluster flip FWER \\', r'\midrule',
        *[' & '.join(row) + r' \\' for row in cal_rows], r'\bottomrule', r'\end{tabular}'])
    return {'planted_table_summary': summary_tex, 'planted_table_criteria': criteria_tex, 'planted_table_calibration': cal_tex}


def planted_inserts(inputs):
    """Write the planted-control macros and tables into paper/generated from the saved summary, without retraining."""
    summary_path = PLANTED / 'summary.json'
    receipt = PLANTED / 'receipts/posthoc_training_success.txt'
    inputs.add(summary_path)
    inputs.add(receipt)
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    posthoc = {}
    for line in receipt.read_text(encoding='utf-8').splitlines():
        found = re.match(r'(\w+): learned (\d+)/(\d+); detected among learned (\d+)/(\d+)', line)
        if found:
            posthoc[found.group(1)] = f'{found.group(4)}/{found.group(5)}'
    (TEX / 'planted_macros.tex').write_text(planted_macros(summary, posthoc), newline='\n')
    for name, body in planted_tables(summary).items():
        (TEX / (name + '.tex')).write_text(body + '\n', newline='\n')


def table(headers,rows):
    return "\n".join([r"\begin{tabular}{"+"l"+"r"*(len(headers)-1)+"}",r"\toprule",
        " & ".join(headers)+r" \\",r"\midrule",
        *[" & ".join(map(str,row))+r" \\" for row in rows],r"\bottomrule",r"\end{tabular}"])

def sensitivity_counts(native, runs):
    rows = []
    for run in runs:
        t = native[(native.fraction == run['fraction']) &
                   (native.geometry == run['geometry']) &
                   (native.metric == 'base_density') &
                   (native.resampling_unit == 'genomic_block')]
        if len(t) != 144:
            raise ValueError('Expected the complete 144-head configuration')
        rows.append(dict(fraction=run['fraction'], geometry=run['geometry'],
                         eligible=run['eligible_pairs'], evaluated=run.get('evaluated_pairs', 0),
                         within_configuration=int(((t['mean'] > 0) & (t.max_stat_p < .05)).sum()),
                         overall=int(((t['mean'] > 0) & (t.sensitivity_family_holm_p < .05)).sum())))
    return pd.DataFrame(rows)



def build():
    OUT.mkdir(parents=True, exist_ok=True)
    TEX.mkdir(parents=True, exist_ok=True)
    audit(ROOT)
    inputs = set()
    def read(name):
        path = ROOT / name
        inputs.add(path)
        return pd.read_csv(path)
    def load(name):
        path = ROOT / name
        inputs.add(path)
        return json.loads(path.read_text())
    certificate = load('results/correspondence_audit/query_certificate.json')
    for name, expected in certificate['generators'].items():
        if sha256_file(ROOT/name) != expected:
            raise ValueError('Correspondence diagnostic generator changed: '+name)
    for name, expected in certificate['inputs'].items():
        if name.startswith('results/') and sha256_file(ROOT/name) != expected:
            raise ValueError('Correspondence diagnostic input changed: '+name)
    if (certificate['cases'], certificate['clusters'], certificate['query_count']) != (61,60,438):
        raise ValueError('Saved correspondence population differs')
    studies, secondaries, memberships, diagnostics = [], [], [], []
    for folder, label in [('patching/promoter_tata', 'TATA'), ('ctcf/interventions', 'CTCF')]:
        prefix = 'results/hardened/' + folder + '/'
        old = read(prefix + 'confirmation_summary.csv')
        revised = secondary_corrections(old)
        revised.to_csv(OUT / (label.lower() + '_confirmation_summary.csv'), index=False)
        pairs_path = ROOT / (prefix + 'controlled_pairs.jsonl')
        inputs.add(pairs_path)
        pairs = [json.loads(line) for line in pairs_path.read_text().splitlines()]
        confirmation = [p for p in pairs if p['partition'] == 'confirmation']
        effects = read(prefix + 'confirmation_pair_effects.csv')
        primary = effects[(effects.scheme == 'edit') & (effects.direction == 'denoise')]
        pivot = primary.pivot(index=['sequence_id', 'candidate_index'], columns='role', values='absolute_effect')
        means = (pivot.motif - pivot.sham).groupby(level='sequence_id').mean()
        codes = intervention_clusters(means.index, confirmation)
        row = revised[revised.analysis_scope == 'primary'].iloc[0]
        if len(np.unique(codes)) != row.clusters or not np.isclose(means.mean(), row.mean_absolute_motif_minus_sham, atol=1e-12, rtol=0):
            raise ValueError('Identity clustering changes saved primary population or estimate')
        for name, mean, cluster in zip(means.index, means, codes, strict=True):
            memberships.append(dict(motif=label, sequence_id=name, contrast=mean, cluster=int(cluster)))
        studies.append([label, f'{int(row.layer)}/{int(row["head"])}', int(row.sequences), int(row.clusters),
                        f'{row.mean_absolute_motif_minus_sham:.4f}', f'[{row.block_ci_low:.4f}, {row.block_ci_high:.4f}]', f'{row.block_p:.4f}'])
        for r in revised[revised.analysis_scope != 'primary'].itertuples():
            secondaries.append([label, r.scheme.replace('_', r'\_'), r.direction,
                                f'{r.secondary_sequence_holm_p:.4f}', f'{r.secondary_block_holm_p:.4f}'])
        eligibility = load(prefix + 'eligibility.json')
        distances = [p['sham_distance_bp'] for p in confirmation]
        diagnostics.append(dict(motif=label, discovery_scanned=len(eligibility['discovery']),
            confirmation_scanned=len(eligibility['confirmation']), discovery_retained=eligibility['retained_discovery_sequences'],
            confirmation_retained=eligibility['retained_confirmation_sequences'], edits=len(confirmation),
            clusters=len(np.unique(codes)), sham_median_bp=float(np.median(distances)), sham_max_bp=max(distances)))
    pd.DataFrame(memberships).to_csv(OUT / 'intervention_sequence_clusters.csv', index=False)
    write_json(OUT / 'control_diagnostics.json', diagnostics)
    native = read('results/hardened/genomic/native_sensitivity_inference.csv')
    runs = load('results/hardened/genomic/native_sensitivity_manifest.json')['runs']
    counts = sensitivity_counts(native, runs)
    counts.to_csv(OUT / 'sensitivity_counts.csv', index=False)
    geom = [[f'{r.fraction:.2f}', r.geometry.replace('_', r'\_'), r.eligible, r.evaluated, r.within_configuration, r.overall] for r in counts.itertuples()]
    loc = read('results/hardened/ctcf/interventions/same_motif_localization.csv')
    loc = loc[loc.role == 'clean'].groupby('sequence_id')[['base_density', 'content_density', 'position_only_density']].mean().mean()
    row_means = read('results/hardened/ctcf/interventions/same_motif_localization.csv')
    row_means = row_means[row_means.role == 'clean'][['base_density', 'content_density', 'position_only_density']].mean()
    write_json(OUT / 'selected_head_localization.json', dict(sequence_weighted=loc.to_dict(), edit_row_weighted=row_means.to_dict()))
    metrics = read('results/hardened/ctcf/ctcf_accessible_peak_overlap_metrics.csv')
    comparisons = read('results/hardened/ctcf/ctcf_accessible_peak_overlap_paired_comparisons.csv')
    cmp = comparisons[(comparisons['first'] == 'baseline_plus_residual') & (comparisons.resampling_unit == 'genomic_block')].iloc[0]
    labels = {'motif_position_composition': 'Motif/position/composition', 'residual': 'Residual only', 'baseline_plus_residual': 'Baseline + residual'}
    preds = [[labels[r.method], f'{r.auroc:.4f}', f'[{r.auroc_ci_low:.4f}, {r.auroc_ci_high:.4f}]', r.test_examples] for r in metrics.itertuples() if r.method in labels]
    scores = read('results/mapped_variant/case_scores.csv')
    groups = read('results/mapped_variant/cluster_scores.csv')
    summary = load('results/mapped_variant/summary.json')
    primary = cluster_summary(scores.contrast, scores.cluster, repetitions=10000)
    if any(not np.isclose(primary[k], summary['primary'][k], atol=1e-12, rtol=0) for k in primary):
        raise ValueError('Mapped headline recomputation disagrees')
    variant, sham = float(groups.variant.mean()), float(groups.sham.mean())
    groups.to_csv(OUT / 'mapped_plot_data.csv', index=False)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(6.4, 2.8), layout='constrained')
    ax.scatter(groups.contrast, np.arange(len(groups)), s=14, color='#286e82')
    ax.axvline(0, color='black', linewidth=.8)
    ax.errorbar(primary['mean'], -6, xerr=[[primary['mean']-primary['ci_low']], [primary['ci_high']-primary['mean']]], fmt='D', color='#a34e24', capsize=4)
    ax.set(xlabel='Variant minus sham JS divergence (nats)', ylabel='Genomic proxy cluster', ylim=(-10, 62))
    ax.set_title('61 cases / 60 genomic proxy clusters', fontsize=11)
    # Presentation metadata must not make a saved-evidence rebuild time-dependent.
    fig.savefig(OUT / 'mapped_effect.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(OUT / 'mapped_effect.png', dpi=180); plt.close(fig)
    pilot = load('results/native_endpoint/summary.json')
    headline = dict(mapped=dict(cases=len(scores), variant_js=variant, sham_js=sham, **primary),
                    predictive=cmp.to_dict(), intervention=studies, pilot=pilot, localization=loc.to_dict(),
                    leave_cluster_out_range=[min(x['mean'] for x in summary['leave_cluster_out']), max(x['mean'] for x in summary['leave_cluster_out'])])
    write_json(OUT / 'headline_numbers.json', headline)
    numbers = f'''% Generated by tools/build_paper_artifacts.py from saved evidence.
\\newcommand{{\\MappedVariantJS}}{{{variant:.6f}}}
\\newcommand{{\\MappedShamJS}}{{{sham:.6f}}}
\\newcommand{{\\MappedMean}}{{{primary['mean']:.6f}}}
\\newcommand{{\\MappedLow}}{{{primary['ci_low']:.6f}}}
\\newcommand{{\\MappedHigh}}{{{primary['ci_high']:.6f}}}
\\newcommand{{\\IncrementalMean}}{{{cmp.difference:.4f}}}
\\newcommand{{\\IncrementalLow}}{{{cmp.ci_low:.4f}}}
\\newcommand{{\\IncrementalHigh}}{{{cmp.ci_high:.4f}}}
\\newcommand{{\\SelectedBase}}{{{loc.base_density:.4f}}}
\\newcommand{{\\SelectedContent}}{{{loc.content_density:.4f}}}
\\newcommand{{\\SelectedPosition}}{{{loc.position_only_density:.4f}}}
'''
    (TEX / 'numbers.tex').write_text(numbers, newline='\n')
    (TEX / 'interventions.tex').write_text(table(['Motif', 'Head', '$n$', 'Clusters', 'Effect', '95\\% block interval', '$p$'], studies), newline='\n')
    (TEX / 'prediction.tex').write_text(table(['Predictor', 'AUROC', '95\\% sequence interval', '$n$'], preds), newline='\n')
    (TEX / 'geometry.tex').write_text(table(['Fraction', 'Geometry', 'Eligible', 'Scored', 'Within', 'Overall'], geom), newline='\n')
    # Long secondary table is a separate supplement insert, using block Holm in its labeled column.
    (TEX / 'secondary.tex').write_text(table(['Motif', 'Scheme', 'Direction', 'Sequence Holm', 'Block Holm'], secondaries), newline='\n')
    # Preserve all diagnostic material from the original manuscript as supplemental context.
    body = (ROOT / 'paper/diagnostic_scope.tex').read_text()
    inputs.add(ROOT / 'paper/diagnostic_scope.tex')
    for name in ('results', 'hardened_results', 'cohort_balance', 'native_endpoint', 'native_followup', 'mapped_variant'):
        source_path = ROOT / f'paper/{name}.tex'
        inputs.add(source_path)
        source = source_path.read_text()
        source = source.replace(r'\footnotesize', r'\normalsize').replace(r'\small', r'\normalsize')
        if name == 'native_followup':
            # The archived source is hash-bound into frozen receipts, so the corrected wording is applied to this supplement copy only.
            wrong = r'Removing one entire genomic cluster moves the original mean contrast from $-0.0922$ to $0.0163$ nats, including a sign change.'
            right = (r'Omitting one entire genomic cluster at a time, the leave-one-cluster-out means range from $-0.0922$ to $+0.0163$ nats around '
                     r'the pilot mean of $-0.0568$ nats, so the sign changes under some omissions.')
            if wrong not in source:
                raise ValueError('Expected archived leave-one-cluster-out sentence is missing')
            source = source.replace(wrong, right)
        if name == 'hardened_results':
            source = source.replace('Secondary tests receive Holm correction.', 'The original secondary column used sequence Holm. Reporting revision v1 below supplies both dependence units; block Holm governs block-based interpretation.')
            source = source.replace('this trained output does not imply residual information beyond the direct motif baseline', 'this fitted concatenation underperforms the fitted direct baseline, without establishing absence of extra representational information')
            a = source.index(r'\begin{table}[t]\centering\normalsize\caption{Recomputed geometry sensitivity.}')
            b = source.index(r'\end{table}', a) + len(r'\end{table}')
            source = source[:a] + r'\begin{table}[t]\centering\caption{Sensitivity counts under both saved families. Within uses 144-head maximum-statistic tests; overall Holm includes all metrics, thresholds, geometries, heads and both resampling summaries.}\label{tab:geometry}\input{generated/geometry}\end{table}' + source[b:]
            source = source.replace('Controlled assays and independent confirmation', 'Engineered calibration and held-out trained-readout assays')
            source = source.replace('Independent synthetic confirmation seeds.', 'Oracle fixture calibration on separate fixture seeds; per-observation head selection does not calibrate natural-data selection.')
            source = source.replace('Fixed-head edit-only denoising confirmation.', 'Fixed-head trained-readout intervention on held-out chromosomes.')
        (TEX / f'supp_{name}.tex').write_text(source, newline='\n')
        body = body.replace(r'\input{' + name + '}', r'\input{generated/supp_' + name + '}')
    body = body.replace(r'\footnotesize', r'\normalsize').replace(r'\small', r'\normalsize')
    (TEX / 'supp_diagnostics.tex').write_text(body, newline='\n')
    # Post hoc diagnostics requested by the red-team review: saved evidence only, no model, tokenizer or genome.
    historical_path = OUT / 'historical_correspondence.json'
    historical = json.loads(historical_path.read_text())
    inputs.add(historical_path)
    for name, digest in historical['inputs'].items():
        if sha256_text_lf(ROOT / name) != digest:
            raise ValueError('Historical correspondence counts were computed from different pair files: ' + name)
    for name in reviewer_diagnostics.INPUTS:
        if name != 'paper/figures/intervention_sequence_clusters.csv':
            inputs.add(ROOT / name)
    diagnostics_report = reviewer_diagnostics.compute(ROOT, memberships=pd.DataFrame(memberships))
    write_json(OUT / 'reviewer_diagnostics.json', diagnostics_report)
    (TEX / 'supp_reviewer.tex').write_text(reviewer_diagnostics.render_supplement(diagnostics_report, historical), newline='\n')
    round3_inserts(inputs)
    planted_inserts(inputs)
    x_inserts(inputs)
    outputs = [p for p in OUT.iterdir() if p.is_file() and p.name not in ('lineage.json', 'historical_correspondence.json')] + list(TEX.glob('*.tex'))
    write_json(OUT / 'lineage.json', dict(revision='public-paper-reporting-v2-journal-route', scientific_revision=REVISION,
        scope='Saved-evidence reporting revision; no model inference, membership, protocols or gates changed',
        inputs={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in sorted(inputs)},
        generators={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in [Path(__file__), ROOT/'src/intervention_study.py', ROOT/'tools/audit_mapped_variant.py', ROOT/'src/inference.py', ROOT/'src/assay_stats.py', ROOT/'src/variant_statistics.py', ROOT/'src/reviewer_diagnostics.py', ROOT/'tools/build_x_reports.py']},
        outputs={p.relative_to(ROOT).as_posix(): sha256_file(p) for p in outputs}))
    print('Public paper artifacts rebuilt; mapped headlines recomputed; original execution receipts retained.')
    return OUT


if __name__ == '__main__':
    build()
