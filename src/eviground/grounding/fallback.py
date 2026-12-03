"""Terminal-only legal-pool proposals; never update the Monitor or acquire evidence."""

import math

from eviground.categories.retrieval import distance_pair_metrics, retrieval_category
from eviground.grounding.bindings import matching_hypotheses
from eviground.query.validation import size_conditions
from eviground.rendering.renderer import load_objects

POLICY = 'terminal-legal-pool-v2'
FORCED_POLICY = 'terminal-scene-pool-v3'


def scene_inventory(scene_dir):
    # Only the predicted-instance inventory supplies IDs and geometry.
    try:
        objects = load_objects(scene_dir / 'scene_instances.json')
    except (OSError, ValueError, TypeError, KeyError):
        return []
    return [{**item, 'target': 'object'} for item in objects]


def geometry_prior(parsed, pool, objects):
    """Rank a simple quoted relation or size comparison within the legal pool."""
    targets = parsed.get('Target', [])
    relations = parsed.get('Relations', [])
    if len(targets) != 1 or parsed.get('Unhandled') or parsed.get('Viewpoint'):
        return None, {}
    if len(relations) == 1 and not parsed.get('Attributes'):
        relation = relations[0]
        kind = relation['relation']
        if (kind not in ('near', 'nearest', 'farthest', 'above', 'below')
                or retrieval_category(relation.get('target_category', '')) != retrieval_category(targets[0])
                or not relation.get('anchor_category')):
            return None, {}
        anchors = []
        for obj in objects:
            found = matching_hypotheses([relation['anchor_category']], obj)
            if found:
                anchors.append((found[0]['rank'], -found[0].get('score', 0), obj['bbox_id'], obj))
        primary = [item for item in anchors if item[0] == 1]
        anchors = [item[-1] for item in (primary or sorted(anchors)[:2])]
        scores = {}
        for oid, target in pool.items():
            values = []
            for anchor in anchors:
                if oid == anchor['bbox_id']:
                    continue
                metrics = distance_pair_metrics(target, anchor)
                if kind in ('above', 'below'):
                    t, a = target['bbox_3d'], anchor['bbox_3d']
                    z = (t[2] - a[2]) * (1 if kind == 'above' else -1)
                    if z > 0:
                        values.append(2 * metrics['horizontal_gap'] + abs(z - (t[5] + a[5]) / 2)
                                      + 0.35 * metrics['horizontal_center'])
                else:
                    distance = metrics['aabb_gap'] + 0.30 * metrics['center']
                    values.append(-distance if kind == 'farthest' else distance)
            if values:
                scores[oid] = min(values)
        return (kind, scores) if scores else (None, {})

    if not relations and len(parsed.get('Attributes', [])) == 1:
        conditions = size_conditions(parsed, targets[0])
        if len(conditions) == 1 and conditions[0]['scope_kind'] == 'full_category':
            condition = conditions[0]
            word = condition['word']
            direction = 1 if condition['direction'] == 'min' else -1
            if word in ('tallest', 'taller', 'shortest', 'shorter'):
                return word, {oid: direction * obj['bbox_3d'][5] for oid, obj in pool.items()}
            if word in ('highest', 'lowest'):
                return word, {oid: direction * obj['bbox_3d'][2] for oid, obj in pool.items()}
            if word in ('largest', 'larger', 'biggest', 'bigger', 'smallest', 'smaller'):
                return word, {oid: direction * math.prod(obj['bbox_3d'][3:]) for oid, obj in pool.items()}
    return None, {}


def monitor_recovery(trace):
    events = [e for e in trace.get('dag_monitor_history', [])
              if e.get('reactivated_target_ids') or e.get('discarded_exclusions')]
    requests = [i + 1 for i, a in enumerate(trace.get('react_actions', []))
                if isinstance(a.get('monitor'), dict) and a['monitor'].get('reopen_node_ids')]
    return dict(recovery_scope='existing Monitor rollback/exclusion correction only; no category widening',
        recovery_attempted=bool(events or requests),
        recovery_succeeded=any(e.get('reactivated_target_ids') for e in events),
        reopen_request_steps=requests, recovery_events=events)


def terminal_outcome(prediction, objects, candidates, parsed, *, force=False, failure=None):
    trace = prediction.get('active_trace', {})
    history = trace.get('dag_monitor_history', [])
    plan = trace.get('dag_monitor_final_plan') or (history[-1].get('plan', {}) if history else {})
    nodes = plan.get('nodes', [])
    excluded = {i for n in nodes if n['status'] == 'completed' for i in n['excluded_target_ids']}
    pool = {o['bbox_id']: o for o in candidates if o['bbox_id'] not in excluded}
    pending = [n['id'] for n in nodes if n['status'] != 'completed']
    unresolved = list(dict.fromkeys([
        *trace.get('react_final_decision', {}).get('unresolved', []),
        *trace.get('final_evidence_state', {}).get('missing', []), *pending]))
    strict = prediction.get('predicted_id')
    source = 'legal_category_pool'
    if force and strict is None and not pool:
        pool = {o['bbox_id']: o for o in candidates or objects}
        source = 'pre_exclusion_pool' if candidates else 'scene_pool' if pool else 'no_scene_objects'
    proposals = [a['predicted_id'] for a in trace.get('react_actions', [])
        if a.get('action') == 'finish' and type(a.get('predicted_id')) is int
        and a['predicted_id'] in pool]
    proposal = proposals[-1] if proposals else None
    if failure:
        reason = failure
    elif strict is not None:
        reason = None
    elif not objects:
        reason = 'frontend_empty'
    elif not candidates:
        reason = 'category_filter_empty'
    elif source == 'pre_exclusion_pool' or not pool:
        reason = 'all_candidates_excluded'
    elif trace.get('terminal_response_failure'):
        reason = 'invalid_model_response'
    elif trace.get('termination_cause') == 'repair_exhausted' or (proposal is not None and pending):
        reason = 'protocol_incomplete'
    else:
        reason = 'insufficient_evidence'
    observations = [o for o in trace.get('react_observations', [])
        if o.get('evidence_id') and o.get('tool') in ('render', 'measure')
        and not o.get('error') and not o.get('no_evidence_acquired')]
    scopes = {o['evidence_id']: set(o.get('focus_ids', [])) |
              {r['id'] for r in o.get('objects', [])} for o in observations}
    known_evidence = {'initial', *scopes}
    geometry_rule, geometry_scores = None, {}
    if strict is None and len(pool) > 1 and trace.get('react_evidence_policy', {}).get('measure', True):
        geometry_rule, geometry_scores = geometry_prior(parsed, pool, objects)
    ranking = []
    for oid, obj in pool.items():
        registered = {c for n in nodes if n['status'] == 'completed'
            and oid in n['bound_object_ids'] and n.get('conclusion', '').strip()
            and set(n['evidence_ids']) <= known_evidence for c in n['condition_ids']}
        evidence = sorted(e for e, ids in scopes.items() if oid in ids)
        matched = matching_hypotheses(parsed.get('Target', []), obj)
        ranking.append(dict(id=oid, latest_model_proposal=oid == proposal,
            registered_condition_ids=sorted(registered), evidence_ids=evidence,
            geometry_score=geometry_scores.get(oid),
            category_score=max((h['score'] for h in matched if 'score' in h), default=None),
            best_category_rank=min((h['rank'] for h in matched), default=6)))
    # Registered claims and observation scope are auditable proxies, not truth or probabilities.
    ranking.sort(key=lambda r: (-r['latest_model_proposal'], -len(r['registered_condition_ids']),
        -len(r['evidence_ids']), r['geometry_score'] if r['geometry_score'] is not None else math.inf,
        -r['category_score'] if r['category_score'] is not None else math.inf,
        r['best_category_rank'], r['id']))
    best = ranking[0] if ranking and strict is None else None
    selected = best or next((r for r in ranking if r['id'] == strict), None)
    closed = bool(strict is not None and nodes and not pending
        and trace.get('dag_monitor_active_target_ids') == [strict] and not unresolved)
    return dict(abstention_reason=reason,
        final_predicted_id=best['id'] if best else strict,
        final_bbox_3d=pool[best['id']]['bbox_3d'] if best else prediction.get('bbox_3d'),
        autonomous_closed_loop=closed,
        evidence_sufficiency=[int(closed), len(selected['registered_condition_ids']) if selected else 0,
            -len(unresolved), len(selected['evidence_ids']) if selected else 0],
        fallback_id=best['id'] if best else None,
        fallback_bbox_3d=pool[best['id']]['bbox_3d'] if best else None,
        fallback=dict(policy=FORCED_POLICY if force else POLICY, reason=reason, source=source,
            monitor_verified=False, unverified_proposal_id=proposal,
            geometry_rule=geometry_rule,
            evidence_ids=best['evidence_ids'] if best else [],
            unresolved=unresolved, prior_only=bool(best and proposal is None
                and not best['registered_condition_ids'] and not best['evidence_ids']),
            candidate_ids=sorted(pool), excluded_target_ids=sorted(excluded), ranking=ranking,
            category_mapping_checked=True, category_filter_relaxed=source == 'scene_pool',
            **monitor_recovery(trace)))


def failure_outcome(stage, trace=None, *, force=False, objects=(), candidates=(), parsed=None):
    reason = ('service_failure' if stage in ('parse_query', 'react_grounding', 'react_decision')
              else 'input_failure')
    if not force:
        return dict(abstention_reason=reason, autonomous_closed_loop=False, final_predicted_id=None,
                    final_bbox_3d=None, fallback_id=None, fallback_bbox_3d=None,
                    fallback=dict(policy=POLICY, monitor_verified=False, **monitor_recovery(trace or {})))
    return terminal_outcome({'active_trace': trace or {}}, objects, candidates, parsed or {},
                            force=True, failure=reason)
