"""Fixed-candidate cosine reranking and evidence guards; no training or splits."""
import numpy as np


def unit_vectors(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim not in (1, 2) or not values.size or not np.isfinite(values).all():
        raise ValueError('Descriptors must be finite, nonempty vectors.')
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError('Zero or nonfinite descriptors cannot be cosine-ranked.')
    return values / norms


def candidate_ids(values, reference_count):
    ids = list(values)
    if not ids or any(isinstance(i, bool) or int(i) != i or i < 0 or i >= reference_count for i in ids):
        raise ValueError('Candidates must be valid reference indices.')
    ids = [int(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise ValueError('Candidate identities must be unique.')
    return ids


def rank_candidates(candidate_ids_, query, reference_features):
    references = np.asarray(reference_features)
    if references.ndim != 2:
        raise ValueError('Reference descriptors must be a matrix.')
    ids = candidate_ids(candidate_ids_, len(references))
    query = unit_vectors(query)
    if query.ndim != 1 or query.shape != references.shape[1:]:
        raise ValueError('Query and reference descriptor dimensions differ.')
    vectors = unit_vectors(references[ids])
    scores = np.array([float(np.clip(np.dot(query, ref), -1., 1.)) for ref in vectors])
    order = np.argsort(-scores, kind='stable')
    ranked = [ids[int(i)] for i in order]
    return {'ranked_reference_indices': ranked, 'predicted_reference_index': ranked[0],
            'ranking_score': float(scores[order[0]]),
            'candidate_cosine_scores': scores.tolist()}


def audit_saved_row(row, query_unit, reference_unit, mapping, positives):
    nref = sum(len(group) for group in mapping)
    ids = candidate_ids(row['candidate_reference_indices'], nref)
    selected = row['selected_clusters']
    if not selected or len(set(selected)) != len(selected) or any(c < 0 or c >= len(mapping) for c in selected):
        raise ValueError('Saved cluster selection is invalid.')
    reachable = {int(r) for c in selected for r in mapping[c]}
    if not set(ids) <= reachable:
        raise ValueError('Saved expert candidates are outside the selected region.')
    query_unit = np.asarray(query_unit, dtype=np.float64).reshape(-1)
    if not np.isfinite(query_unit).all() or not np.isclose(np.linalg.norm(query_unit), 1., atol=1e-10):
        raise ValueError('Image-vector verification requires normalized query vectors.')
    scores = []
    for i in ids:
        ref = np.asarray(reference_unit(i), dtype=np.float64).reshape(-1)
        if ref.shape != query_unit.shape or not np.isfinite(ref).all():
            raise ValueError('Invalid reference image vector.')
        if not np.isclose(np.linalg.norm(ref), 1., atol=1e-10):
            raise ValueError('Reference image vector is not normalized.')
        scores.append(float(np.clip(np.dot(query_unit, ref), -1., 1.)))
    order = np.argsort(-np.asarray(scores), kind='stable')
    ranked = [ids[int(i)] for i in order]
    if ranked != row['ranked_reference_indices'] or ranked[0] != row['predicted_reference_index']:
        raise ValueError(f"Saved image-vector ranking does not reproduce: query {row.get('query_id')}.")
    if not np.isclose(scores[int(order[0])], row['cosine_similarity'], rtol=1e-9, atol=1e-10):
        raise ValueError('Saved winning image cosine does not reproduce.')
    flags = {'correct': int(ranked[0] in positives),
             'correct_at_3': int(bool(set(ranked[:3]) & positives)),
             'reachable_positive': int(bool(reachable & positives)),
             'candidate_positive': int(bool(set(ids) & positives))}
    if any(flags[key] != row[key] for key in flags):
        raise ValueError('Saved correctness or coverage flags disagree with ground truth.')
    return {'reachable_count': len(reachable), 'candidate_count': len(ids), **flags}


def descriptor_row(old, query_features, reference_features, positives, reference_ids, audit):
    new = {key: old[key] for key in ['selected_clusters', 'candidate_reference_indices',
                                   'query_index', 'query_id', 'configuration']}
    new.update(rank_candidates(old['candidate_reference_indices'], query_features, reference_features))
    new.update(audit)
    new['reference_id'] = str(reference_ids[new['predicted_reference_index']])
    new['correct'] = int(new['predicted_reference_index'] in positives)
    new['correct_at_3'] = int(bool(set(new['ranked_reference_indices'][:3]) & positives))
    new['ranking_representation'] = 'L2-normalized 512-D router pooled descriptor'
    # An old winner's expert confidence does not belong to a new winner.
    # No correctness-score PR area is inferred for the replacement ranking.
    return new


def compare_rows(old_rows, new_rows):
    if not old_rows or len(old_rows) != len(new_rows):
        raise ValueError('Paired comparisons require the same nonempty query set.')
    if [r['query_id'] for r in old_rows] != [r['query_id'] for r in new_rows]:
        raise ValueError('Paired query order changed.')
    output = {}
    for label, field in [('top1', 'correct'), ('top3', 'correct_at_3')]:
        old = np.array([r[field] for r in old_rows], dtype=int)
        new = np.array([r[field] for r in new_rows], dtype=int)
        if not np.isin(old, [0, 1]).all() or not np.isin(new, [0, 1]).all():
            raise ValueError('Correctness labels must be binary.')
        gained = np.flatnonzero((old == 0) & (new == 1))
        lost = np.flatnonzero((old == 1) & (new == 0))
        output[label] = {'old_correct': int(old.sum()), 'new_correct': int(new.sum()),
                         'old_percent': float(100 * old.mean()), 'new_percent': float(100 * new.mean()),
                         'net_change_pp': float(100 * (new.sum() - old.sum()) / len(old)),
                         'gained_queries': len(gained), 'lost_queries': len(lost),
                         'gained_query_ids': [old_rows[i]['query_id'] for i in gained],
                         'lost_query_ids': [old_rows[i]['query_id'] for i in lost]}
    return output


def summarize_rows(rows, reference_count):
    n = len(rows)
    if not n:
        raise ValueError('Incomplete evaluation: no queries.')
    count = {name: sum(int(r[name]) for r in rows) for name in
             ['correct', 'correct_at_3', 'reachable_positive', 'candidate_positive']}
    if not 0 <= count['correct'] <= count['correct_at_3'] <= count['candidate_positive'] <= count['reachable_positive'] <= n:
        raise ValueError('Recall/candidate/routing coverage ordering is violated.')
    return {'query_count': n, 'correct_at_1': count['correct'], 'correct_at_3': count['correct_at_3'],
            'recall_at_1': count['correct'] / n, 'recall_at_3': count['correct_at_3'] / n,
            'routing_coverage': count['reachable_positive'] / n,
            'candidate_coverage': count['candidate_positive'] / n,
            'reachable_references_mean': float(np.mean([r['reachable_count'] for r in rows])),
            'reachable_fraction_mean': float(np.mean([r['reachable_count'] / reference_count for r in rows])),
            'candidate_count_mean': float(np.mean([r['candidate_count'] for r in rows])),
            'top1_misses': {'routing': n - count['reachable_positive'],
                           'candidate_selection': count['reachable_positive'] - count['candidate_positive'],
                           'ranking': count['candidate_positive'] - count['correct']},
            'top3_misses': {'routing': n - count['reachable_positive'],
                           'candidate_selection': count['reachable_positive'] - count['candidate_positive'],
                           'ranking': count['candidate_positive'] - count['correct_at_3']}}


def validate_resume(saved, expected):
    if saved != expected:
        keys = sorted(k for k in set(saved) | set(expected) if saved.get(k) != expected.get(k))
        raise ValueError('Saved output belongs to different evidence or settings: ' + ', '.join(keys))


def evaluate_chunk(old_by_k, query_features, reference_features, query_unit, reference_unit,
                   mapping, positives, query_ids, reference_ids):
    if not old_by_k or len(reference_features) != len(reference_ids) or len(query_features) != len(query_ids):
        raise ValueError('Descriptors and dataset identities do not align.')
    keys = sorted(old_by_k, key=int)
    first = old_by_k[keys[0]]
    indices = [r['query_index'] for r in first]
    if not first or len(set(indices)) != len(indices):
        raise ValueError('Saved query indices must be nonempty and unique.')
    raw, learned = {str(k): [] for k in keys}, {str(k): [] for k in keys}
    for key in keys:
        rows = old_by_k[key]
        if [r['query_index'] for r in rows] != indices:
            raise ValueError('Routing configurations do not use the same queries.')
        for old in rows:
            i = old['query_index']
            if i < 0 or i >= len(query_ids) or str(query_ids[i]) != old['query_id']:
                raise ValueError('Saved query identities or order changed.')
            if len(old['selected_clusters']) != int(key):
                raise ValueError('Saved routing breadth does not match cluster selection.')
            if str(reference_ids[old['predicted_reference_index']]) != old['reference_id']:
                raise ValueError('Saved reference identities or ordering changed.')
            audit = audit_saved_row(old, query_unit(i), reference_unit, mapping, positives[i])
            raw[str(key)].append({**old, **audit})
            new = descriptor_row(old, query_features[i], reference_features, positives[i], reference_ids, audit)
            for name in ['selected_clusters', 'candidate_reference_indices', 'reachable_positive', 'candidate_positive']:
                if new[name] != old[name]:
                    raise ValueError('A fixed-candidate invariant changed: ' + name)
            learned[str(key)].append(new)
    return {'raw_rows': raw, 'descriptor_rows': learned,
            'validation': {'saved_image_rankings_reproduced': True,
                           'selected_clusters_unchanged': True, 'candidate_sets_and_order_unchanged': True,
                           'routing_and_candidate_coverage_unchanged': True,
                           'scored_query_indices': indices}}
