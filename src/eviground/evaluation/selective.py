"""Paired terminal proposals and descriptive coverage; never choose a threshold by answers."""

from collections import Counter
from itertools import groupby
import csv
import json

from eviground.evaluation.run_storage import write_json


def answered(row, fallback=False):
    error = row.get('error')
    strict = not error and row.get('predicted_id') is not None
    accepted_fallback = (not error or (row.get('fallback') or {}).get('policy') == 'terminal-scene-pool-v3')
    return strict or (fallback and accepted_fallback and row.get('fallback_id') is not None)


def correct(row, fallback=False):
    if not answered(row, fallback):
        return False
    # An existing strict answer always wins, including an incorrect one.
    return row.get('correct') is True if row.get('predicted_id') is not None else row.get('fallback_correct') is True


def selective_summary(rows, total):
    result = {}
    for name, use_fallback in (('strict', False), ('with_fallback', True)):
        count = sum(answered(r, use_fallback) for r in rows)
        hits = sum(correct(r, use_fallback) for r in rows)
        result[name] = dict(answered=count, correct=hits,
            coverage=count / total if total else None,
            accuracy=hits / total if total and rows else None,
            answered_accuracy=hits / count if count else None,
            answered_risk=(count - hits) / count if count else None)
        for threshold, field in ((.25, 'acc25'), (.5, 'acc50')):
            matches = sum(answered(r, use_fallback) and (
                r.get('iou_3d', 0) if r.get('predicted_id') is not None else
                (r.get('fallback_iou_3d') or 0)) >= threshold for r in rows)
            result[name][field] = matches / total if total and rows else None
    used = [r for r in rows if answered(r, True) and not answered(r)]
    hits = sum(correct(r, True) for r in used)
    result['fallback'] = dict(used=len(used), hits=hits,
        use_rate=len(used) / len(rows) if rows else None,
        hit_rate=hits / len(used) if used else None,
        full_denominator_accuracy_increment=hits / total if total and rows else None)
    reasons = Counter(r.get('abstention_reason') or ('technical_failure' if r.get('error') else 'unclassified')
                      for r in rows if not answered(r))
    result['refusal_causes'] = {key: dict(count=count, processed_rate=count / len(rows))
                                for key, count in sorted(reasons.items())}
    observed = [r for r in rows if isinstance(r.get('fallback'), dict)]
    attempted = [r for r in observed if r['fallback'].get('recovery_attempted')]
    restored = [r for r in attempted if r['fallback'].get('recovery_succeeded')]
    result['recovery'] = dict(observed_samples=len(observed), missing_samples=len(rows) - len(observed),
        attempted=len(attempted), attempt_rate=len(attempted) / len(observed) if observed else None,
        restored=len(restored), candidate_recovery_rate=len(restored) / len(attempted) if attempted else None,
        closed_after_recovery=sum(r.get('autonomous_closed_loop') is True for r in restored),
        closure_rate_after_recovery=(sum(r.get('autonomous_closed_loop') is True for r in restored)
                                     / len(restored) if restored else None),
        strict_accuracy_after_recovery=sum(correct(r) for r in restored) / len(restored) if restored else None,
        fallback_accuracy_after_recovery=sum(correct(r, True) for r in restored) / len(restored) if restored else None)
    revised = [r for r in rows if (r.get('cost') or {}).get('revision_triggered') is True]
    evaluated = [r for r in revised if type(r.get('correct')) is bool or r.get('error')]
    result['revision_with_fallback'] = dict(triggered_samples=len(revised),
        evaluated_triggered_samples=len(evaluated), unknown_outcome_samples=len(revised) - len(evaluated),
        correct_after_trigger=sum(correct(r, True) for r in evaluated),
        correction_success_rate_with_fallback=(sum(correct(r, True) for r in evaluated)
                                               / len(evaluated) if evaluated else None))
    return result


def coverage_curve(rows, total, *, fallback=False):
    eligible = [r for r in rows if answered(r, fallback) and r.get('evidence_sufficiency') is not None]
    eligible.sort(key=lambda r: tuple(r['evidence_sufficiency']), reverse=True)
    points, count, hits = [], 0, 0
    # Include every tied score together; ID or correctness must not order tied predictions.
    for score, group in groupby(eligible, key=lambda r: tuple(r['evidence_sufficiency'])):
        group = list(group)
        count += len(group)
        hits += sum(correct(r, fallback) for r in group)
        points.append(dict(evidence_sufficiency=list(score), answered=count, correct=hits,
            coverage=count / total, answered_accuracy=hits / count, risk=(count - hits) / count,
            full_denominator_accuracy=hits / total))
    return dict(policy='frozen evidence_sufficiency, descending lexicographic, ties grouped',
        interpretation='descriptive only; no threshold selection; no full-coverage AURC',
        selected_total=total, processed=len(rows),
        missing_score_samples=sum(answered(r, fallback) and r.get('evidence_sufficiency') is None for r in rows),
        max_coverage=count / total if total else None, points=points)


def export_selective(output, rows, total):
    summary = selective_summary(rows, total)
    curves = {name: coverage_curve(rows, total, fallback=use)
              for name, use in (('strict', False), ('with_fallback', True))}
    write_json(output / 'selective_summary.json', dict(summary=summary, curves=curves))
    fields = ('csv_row', 'scene', 'dataset', 'predicted_id', 'final_predicted_id', 'correct', 'fallback_id',
              'iou_3d', 'fallback_iou_3d', 'fallback_correct', 'correct_with_fallback', 'abstention_reason',
              'autonomous_closed_loop', 'evidence_sufficiency', 'fallback', 'error')
    write_json(output / 'selective_samples.json', dict(rows=[{k: r.get(k) for k in fields} for r in rows]))
    with (output / 'selective_samples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k), (dict, list))
                             else row.get(k) for k in fields})
    with (output / 'coverage_curves.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['variant', 'evidence_sufficiency', 'answered',
            'correct', 'coverage', 'answered_accuracy', 'risk', 'full_denominator_accuracy'])
        writer.writeheader()
        for variant, curve in curves.items():
            for point in curve['points']:
                writer.writerow(dict(variant=variant, **point))
    lines = ['# Paired strict / terminal fallback', '',
        f'Processed {len(rows)}/{total}; unprocessed queries and technical failures stay in the selected denominator.', '',
        '| Variant | Correct / selected | Answered | Coverage | Answered accuracy | Risk |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for variant in ('strict', 'with_fallback'):
        v = summary[variant]
        lines.append(f"| {variant} | {v['correct']}/{total} | {v['answered']} | {v['coverage']} "
                     f"| {v['answered_accuracy']} | {v['answered_risk']} |")
    lines += ['', 'Terminal proposals are unverified, do not complete the Monitor, and only fill strict nulls.',
        'Coverage curves use a frozen evidence-sufficiency ordering with tied scores grouped. '
        'They are descriptive; no test-answer threshold selection or full-coverage AURC.', '',
        '## Refusal / recovery / revision with fallback', '', '```json',
        json.dumps({k: v for k, v in summary.items() if k not in ('strict', 'with_fallback')},
                   indent=2, ensure_ascii=False), '```']
    (output / 'selective_summary.md').write_text('\n'.join(lines) + '\n')
    return summary
