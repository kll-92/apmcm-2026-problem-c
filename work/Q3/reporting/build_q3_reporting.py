#!/usr/bin/env python3
"""Publish support-aware Q3 tables from frozen CSVs; no model fits."""
from collections import defaultdict
import csv
from decimal import Decimal
from pathlib import Path

REPORT = Path(__file__).resolve().parent
FROZEN = REPORT.parent / 'tables'
PREDICTIONS = 'conditional_outcome_predictions.csv'
ESTIMATES = ('conditional_mean', 'group_low', 'group_high', 'family_low', 'family_high')
NUMERIC_OUTPUT = (*ESTIMATES, 'exceeds_60s')
DISTANCES = (50, 100, 150)
BEHAVIORS = ('HeadsUp', 'Vocal', 'Approach')
CALLS = ('flat', 'mod', 'tv')
CONTEXTS = ('after', 'commuting', 'searching')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    return fields, rows


def write(path, fields, rows):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def support_status(row):
    n = int(row['positive_support_n'])
    if n == 0:
        return 'no_observed_response'
    if n < 3:
        return 'sparse_reference'
    return 'supported' if row['positive_in_support'] == 'True' else 'outside_positive_support'


def corrected_predictions():
    fields, source = read(FROZEN / PREDICTIONS)
    labels = {
        'no_observed_response': 'No observed response in this call-type-by-context cell.',
        'sparse_reference': 'Very few positive observations; reference only.',
        'outside_positive_support': 'Outside the observed positive distance or group-size range; reference only.',
        'supported': '',
    }
    for row in source:
        status = support_status(row)
        row['support_status'] = status
        row['support_note'] = labels[status]
        if status == 'no_observed_response':
            row.update(dict.fromkeys(NUMERIC_OUTPUT, ''))
    write(REPORT / PREDICTIONS, fields + ['support_status', 'support_note'], source)
    return source


def representative_rows(predictions):
    _, grid = read(FROZEN / 'prediction_grid.csv')
    by_id = {r['grid_id']: (line, r) for line, r in enumerate(grid, 2)}
    for source_line, row in enumerate(predictions, 2):
        if not row['response'].endswith('_latency'):
            continue
        grid_line, scenario = by_id[row['grid_id']]
        if int(scenario['Distance']) not in DISTANCES:
            continue
        yield {
            'behavior': row['response'].removesuffix('_latency'),
            **{key: scenario[key] for key in ('CallType', 'Context', 'Distance', 'Npenguins', 'in_support')},
            **{key: row[key] for key in ('grid_id', 'positive_support_n', 'positive_in_support',
                                        'support_status', 'conditional_mean')},
            'response_display': row['conditional_mean'] or 'no response',
            'prediction_csv_line': source_line,
            'grid_csv_line': grid_line,
        }


def aggregate(rows):
    by_scene = defaultdict(list)
    for row in rows:
        if row['CallType'] in CALLS:
            by_scene[row['behavior'], row['CallType'], int(row['Distance'])].append(row)
    for (behavior, call, distance), group in by_scene.items():
        assert tuple(r['Context'] for r in group) == CONTEXTS
        positive = [r for r in group if r['conditional_mean']]
        means = [Decimal(r['conditional_mean']) for r in positive]
        sparse = sum(r['support_status'] == 'sparse_reference' for r in positive)
        outside = sum(r['positive_in_support'] != 'True' for r in positive)
        base = {'behavior': behavior, 'CallType': call, 'Distance': distance,
                'Npenguins': group[0]['Npenguins'], 'contexts_used': len(positive),
                'contexts_sparse': sparse, 'contexts_outside_positive_support': outside,
                'contexts_no_response': len(group) - len(positive),
                'prediction_csv_lines': '|'.join(str(r['prediction_csv_line']) for r in group)}
        if not means:
            yield {**base, 'mean_s': '', 'context_min_s': '', 'context_max_s': '', 'display': 'no response'}
            continue
        mean, lo, hi = sum(means) / len(means), min(means), max(means)
        flags = ('†' if sparse else '') + ('‡' if outside else '')
        yield {**base, 'mean_s': str(mean), 'context_min_s': str(lo), 'context_max_s': str(hi),
               'display': f'{mean:.2f} [{lo:.2f}–{hi:.2f}]{flags}'}


def render(rows, language):
    english = language == 'en'
    title = '# Conditional response latency at representative distances' if english else '# 代表距离下的正值条件潜伏期'
    heading = '| Behavior | Call type | 50 m | 100 m | 150 m |' if english else '| 行为 | 叫声 | 50 m | 100 m | 150 m |'
    actions = dict(zip(BEHAVIORS, ('Head-up', 'Vocalization', 'Approach') if english else ('抬头', '鸣叫', '靠近')))
    calls = dict(zip(CALLS, ('Flat', 'Modulated', 'Two-voice') if english else ('平直型', '调制型', '双声型')))
    by_key = {(r['behavior'], r['CallType'], r['Distance']): r for r in rows}
    size = Decimal(rows[0]['Npenguins']).normalize()
    lines = [title, '', heading, '|---|---|---:|---:|---:|']
    for behavior in BEHAVIORS:
        for call in CALLS:
            cells = [by_key[behavior, call, distance]['display'] for distance in DISTANCES]
            lines.append('| ' + ' | '.join([actions[behavior], calls[call], *cells]) + ' |')
    if english:
        note = (f'Median group size = {size:g}. Entries give the equal-context mean in seconds and the minimum–maximum over '
                'after feeding, commuting and searching. These are model-reference ranges rather than confidence intervals. '
                '† Includes a context with fewer than three positive observations. ‡ Includes a context outside the positive-support range. '
                'Marked predictions are for reference only. “No response” marks zero positive observations and carries no latency.')
    else:
        note = (f'固定群体规模中位数 {size:g}。单位为秒，表格给摄食后、通行、搜寻的等权均值及最小–最大。'
                '该范围表示情境差异。† 含正值样本少于三条的情境。‡ 含超出正值支持域的情境。标记数值仅作参考。'
                '零支持写“no response”。三类自然声均有正值样本，控制组靠近的无响应见明细。')
    lines.extend(['', note, '', '[Source cells](latency_representative_contexts.csv) · [Numeric table](latency_representative_summary.csv)' if english
                  else '[源格明细](latency_representative_contexts.csv) · [数值表](latency_representative_summary.csv)', ''])
    return '\n'.join(lines)


def main():
    outcomes = corrected_predictions()
    scenes = list(representative_rows(outcomes))
    summary = list(aggregate(scenes))
    assert len(scenes) == len(BEHAVIORS) * (len(CALLS) + 1) * len(CONTEXTS) * len(DISTANCES)
    assert len(summary) == len(BEHAVIORS) * len(CALLS) * len(DISTANCES)
    write(REPORT / 'latency_representative_contexts.csv', list(scenes[0]), scenes)
    write(REPORT / 'latency_representative_summary.csv', list(summary[0]), summary)
    for filename, language in (('Q3_代表距离潜伏期_正文.md', 'zh'), ('Q3_Representative_Latency_EN.md', 'en')):
        (REPORT / filename).write_text(render(summary, language), encoding='utf-8')


if __name__ == '__main__':
    main()
