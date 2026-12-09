"""Source-relative annotation matching, including neutral regions and coverage.

Group boxes are scored as one native envelope; this is not source AP.
"""
from __future__ import annotations

from collections import Counter
import math
from collections.abc import Mapping

from .matching import bbox_iou, match_annotations as _match, meets_iou_threshold, quality, semantic_key

ROLES = frozenset({'instance', 'group_region', 'crowd_region', 'ignore_region'})


class SourcePolicyUndefined(ValueError):
    """The native record requires a source policy the benchmark does not define."""


class InvalidVerifiedCoverage(ValueError):
    """Native verified labels imply contradictory Open Images coverage."""
SOURCES = frozenset({'coco', 'kitti', 'open_images', 'visdrone', 'taco', 'rdd', 'dfg', 'gwhd', 'deepfruits', 'wgisd', 'fruits', 'pet', 'flickr'})


def _ioa(box, region):
    # Validate both boxes using the shared geometry contract.
    bbox_iou(box, region)
    x = max(0., min(box[0] + box[2], region[0] + region[2]) - max(box[0], region[0]))
    y = max(0., min(box[1] + box[3], region[1] + region[3]) - max(box[1], region[1]))
    return x * y / (box[2] * box[3])


def _visdrone_ignored(box, regions):
    # dropObjectsInIgr.m builds the union mask with inclusive integer bounds,
    # then queries its integral image; MATLAB round is half away from zero.
    rnd = lambda value: max(1, math.floor(value + .5))
    x, y, w, h = map(rnd, box)
    rects = []
    for region in regions:
        rx, ry, rw, rh = (max(1, v) for v in region)
        if any(not float(v).is_integer() for v in (rx, ry, rw, rh)):
            raise ValueError('VisDrone ignored-region coordinates must be integers')
        rx, ry, rw, rh = map(int, (rx, ry, rw, rh))
        left, right = max(x + 1, rx), min(x + w, rx + rw)
        top, bottom = max(y + 1, ry), min(y + h, ry + rh)
        if left <= right and top <= bottom:
            rects.append((left, right + 1, top, bottom + 1))
    xs = sorted({v for r in rects for v in r[:2]})
    area = 0
    for a, b in zip(xs, xs[1:]):
        spans = sorted((r[2], r[3]) for r in rects if r[0] < b and r[1] > a)
        end = 0
        for lo, hi in spans:
            area += (b - a) * max(0, hi - max(lo, end))
            end = max(end, hi)
    return area / (w * h) >= .5


def match_annotations(predictions, references, threshold=0.75, source_semantics=None):
    """Match in one-to-one maximum-cardinality order, then neutralize residuals.

    ``roles`` binds reference runtime IDs to roles; these IDs identify metadata
    only and never influence matching. Each scored reference must have a role.
    """
    if source_semantics is None:
        result = _match(predictions, references, threshold)
        result['neutral_predictions'] = []
        result['role_counts'] = {'instance': {'tp': result['tp'], 'fn': result['fn']}, 'group_region': {'tp': 0, 'fn': 0}}
        return result
    if not isinstance(source_semantics, Mapping):
        raise ValueError('source_semantics must be an object')
    source = source_semantics.get('source_key')
    if source not in SOURCES or source_semantics.get('profile_version') != '1':
        raise ValueError(f'unsupported source semantics profile: {source!r}, {source_semantics.get("profile_version")!r}')
    roles = source_semantics.get('roles')
    if not isinstance(roles, Mapping):
        raise ValueError('source_semantics.roles must map reference IDs to roles')
    ids = [r.get('id') for r in references]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids) or set(ids) != set(roles):
        raise ValueError('source_semantics.roles must exactly cover unique reference runtime IDs')
    if any(role not in ROLES for role in roles.values()):
        raise ValueError('unsupported source reference role')
    if any(role == 'crowd_region' for role in roles.values()) and source != 'coco':
        raise ValueError(f'crowd semantics unsupported for source {source!r}')
    if any(role == 'ignore_region' for role in roles.values()) and source not in {'kitti', 'visdrone'}:
        raise SourcePolicyUndefined(f'ignore semantics unsupported for source {source!r}')
    coverage = source_semantics.get('coverage')
    verified = set()
    if source == 'open_images':
        if not isinstance(coverage, Mapping) or coverage.get('policy_revision') != 'open-images-v7-human-verified-boxable-v1':
            raise ValueError('open_images coverage and open-images-v7-human-verified-boxable-v1 policy_revision are required')
        positive, negative, hierarchy = (coverage.get(k) for k in ('positive_labels', 'negative_labels', 'hierarchy'))
        if not isinstance(positive, list) or not isinstance(negative, list) or not isinstance(hierarchy, Mapping) or not all(isinstance(v, str) and v for v in positive + negative):
            raise ValueError('open_images requires positive_labels, negative_labels and hierarchy')
        if any(not isinstance(k, str) or not isinstance(v, list) or not all(isinstance(x, str) and x for x in v) for k, v in hierarchy.items()):
            raise ValueError('open_images hierarchy must map labels to parent label lists')
        positive_set = set(positive) | {r['label'] for r in references if roles[r['id']] in {'instance', 'group_region'}}
        negative_set = set(negative)
        # Image-level positives imply ancestors; negatives imply descendants.
        # This affects coverage only, never native target labels.
        changed = True
        while changed:
            before = len(positive_set), len(negative_set)
            for child, parents in hierarchy.items():
                if child in positive_set:
                    positive_set.update(parents)
                if any(parent in negative_set for parent in parents):
                    negative_set.add(child)
            changed = before != (len(positive_set), len(negative_set))
        if positive_set & negative_set:
            raise InvalidVerifiedCoverage('open_images hierarchy produces conflicting verified labels')
        verified = positive_set | negative_set
    regions = source_semantics.get('ignore_regions', [])
    if not isinstance(regions, list):
        raise ValueError('ignore_regions must be a list')
    neutral_regions = []
    for r in references:
        role = roles[r['id']]
        if role in {'crowd_region', 'ignore_region'}:
            neutral_regions.append((r['label'], r['bbox'], role))
    for r in regions:
        if not isinstance(r, Mapping) or 'bbox' not in r or 'label' not in r or r['label'] is not None and not isinstance(r['label'], str):
            raise ValueError('ignore region requires label and bbox')
        neutral_regions.append((r['label'], r['bbox'], 'ignore_region'))
    for _, box, _ in neutral_regions:
        bbox_iou(box, box)
    if neutral_regions and source not in {'coco', 'kitti', 'visdrone'}:
        raise SourcePolicyUndefined(f'ignore semantics unsupported for source {source!r}')
    # Role is part of the canonical tie order, independent of IDs and input order.
    vis_regions = [box for _, box, _ in neutral_regions] if source == 'visdrone' else []
    indices = sorted((i for i, r in enumerate(references) if roles[r['id']] in {'instance', 'group_region'} and not (vis_regions and _visdrone_ignored(r['bbox'], vis_regions))),
                     key=lambda i: (semantic_key(references[i]), roles[references[i]['id']]))
    scored = [references[i] for i in indices]
    pred_indices = [i for i, p in enumerate(predictions) if not (vis_regions and _visdrone_ignored(p['bbox'], vis_regions))]
    vis_neutral = [i for i in range(len(predictions)) if i not in pred_indices]
    result = _match([predictions[i] for i in pred_indices], scored, threshold)
    for pair in result['matches']:
        pair['prediction_index'] = pred_indices[pair['prediction_index']]
    result['unmatched_predictions'] = [pred_indices[i] for i in result['unmatched_predictions']]
    for p in result['matches']:
        p['reference_index'] = indices[p['reference_index']]
    result['unmatched_references'] = [indices[i] for i in result['unmatched_references']]
    neutral, remaining = vis_neutral, []
    for i in result['unmatched_predictions']:
        p = predictions[i]
        ignored = False
        for label, box, role in neutral_regions:
            if source == 'coco' and (role != 'crowd_region' or label != p['label']):
                continue
            overlap = _ioa(p['bbox'], box)
            # KITTI defines DontCare thresholds only for its evaluated classes.
            # Other native classes remain scored without DontCare neutralization.
            if source == 'kitti':
                native_label = p['label'].split(':', 1)[-1].lower()
                limits = {'car': .7, 'pedestrian': .5, 'cyclist': .5}
                other_native = {'van', 'truck', 'tram', 'person_sitting', 'misc'}
                if native_label not in limits and native_label not in other_native and overlap > 0:
                    raise ValueError(f'KITTI DontCare policy undefined for label {p["label"]!r}')
                ignored = native_label in limits and overlap > limits[native_label]
            else:
                ignored = source == 'coco' and meets_iou_threshold(overlap, threshold)
            if ignored:
                ignored = True
                break
        if ignored or source == 'open_images' and p['label'] not in verified:
            neutral.append(i)
        else:
            remaining.append(i)
    result['neutral_predictions'] = neutral
    result['unmatched_predictions'] = remaining
    result['fp'] = len(remaining)
    result['q'] = quality(result['tp'], result['fp'], result['fn'])
    matched = Counter(roles[references[p['reference_index']]['id']] for p in result['matches'])
    total = Counter(roles[references[i]['id']] for i in indices)
    result['role_counts'] = {role: {'tp': matched[role], 'fn': total[role] - matched[role]} for role in ('instance', 'group_region')}
    return result
