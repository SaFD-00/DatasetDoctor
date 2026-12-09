"""Build a self-contained benchmark from a verified collection snapshot."""
from __future__ import annotations

import itertools
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from .agents import Norm1000Codec, ReplyError
from .common import digest, file_sha256, load_json, write_json
from .data import EDIT_ATTEMPTS, OP_EXPECTED, RecordRejected, _publish, _try_edit, default_benchmark
from .environment import apply_operations
from .matching import bbox_iou, meets_iou_threshold
from .path_contract import safe_path
from .schemas import validate_annotations, validate_input
from .source_semantics import match_annotations

RECIPE = 'single-repair-source-aware-v1'
ERROR_WEIGHTS = {'duplicate': 25, 'spurious': 25, 'class': 25, 'localization': 15, 'missing': 10}
ERROR_IOU = {'duplicate': (1., 1.), 'localization': (.55, .70)}
COMPACT_LOCALIZATION_IOU = (.60, .73)
DENSE_AT = 16
SMALL_EDGE = 32
WIDE_CATALOG = 80


class BuildConflict(ValueError):
    """A requested image cannot satisfy the benchmark constraints."""

    def __init__(self, code: str, detail: dict, message: str):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail['episode_id']}: {message}")


def _source_tree_identity(package_root: Path) -> dict:
    """Fingerprint installed source files without relying on a Git checkout."""
    package_root = Path(package_root)
    files = {}
    for path in sorted(package_root.rglob('*.py')):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Source tree contains a non-regular Python file: {path}")
        files[path.relative_to(package_root).as_posix()] = file_sha256(path)
    if 'source_semantics.py' not in files:
        raise ValueError(f"Source tree lacks source_semantics.py: {package_root}")
    return {'files': files, 'tree_sha256': digest(files),
            'source_semantics_sha256': files['source_semantics.py'], 'source_profile_revision': '1'}


def _repair_box(box: list, width: int, height: int) -> list | None:
    codec = Norm1000Codec(width, height)
    encoded = codec.encode(box)
    # Search nearby grid edges: rounding each edge is not always the best IoU.
    choices = [range(max(0, x - 2), min(1000, x + 2) + 1) for x in encoded]
    for coordinates in itertools.product(*choices):
        try:
            decoded = codec.decode(list(coordinates))
        except ReplyError:
            continue
        if meets_iou_threshold(bbox_iou(decoded, box), .75):
            return decoded
    return None


def _identity(record: dict, seed: int, snapshot: Path) -> str:
    return digest({'seed': seed, 'source_dataset': record['source_dataset'],
                   'source_version': record['source_version'], 'source_split': record['source_split'],
                   'source_subset': record.get('source_subset'), 'native_image_id': record['native_image_id'],
                   'asset_sha256': record['image_sha256'], 'annotations': record['annotations'],
                   'profile': record['source_profile'], 'coverage': record['coverage'],
                   'catalog_sha256': file_sha256(safe_path(snapshot, record['catalog_path'])),
                   'recipe': RECIPE, 'error_weights': ERROR_WEIGHTS, 'error_iou': ERROR_IOU})


def _ordered(records: list[dict], seed: int, snapshot: Path) -> list[dict]:
    groups = defaultdict(list)
    seen = set()
    for record in records:
        identity = _identity(record, seed, snapshot)
        if identity in seen:
            raise ValueError(f"Duplicate source image identity: {record['image_id']}")
        seen.add(identity)
        groups[record['source_dataset']].append((identity, record))
    for group in groups.values():
        group.sort(key=lambda item: item[0])
    result = []
    for index in range(max((len(group) for group in groups.values()), default=0)):
        for source in sorted(groups):
            if index < len(groups[source]):
                result.append(groups[source][index][1])
    return result


def _policy(record: dict) -> str:
    scope = record['source_profile'].get('annotation_scope', 'source_defined_objects')
    descriptions = {
        'source_defined_objects': 'Annotate objects in the listed source categories.',
        'animal_head_with_original_image_breed_label': 'Draw boxes around animal heads and use the listed original breed labels.',
        'grape_clusters': 'Draw boxes around grape clusters using the listed categories.',
        'source_annotated_apples_carrots_oranges': 'Draw boxes for apples, carrots and oranges in the listed categories.',
        'road_damage': 'Draw boxes around road damage using the listed damage categories.',
    }
    if scope not in descriptions:
        raise ValueError(f"Unsupported source annotation scope: {scope!r}")
    return (descriptions[scope] + ' Where the source defines a group as one annotation, preserve its outer group box as one unit. '
            'Source ignore and crowd regions follow the source annotation policy. '
            'Boxes use full-image integer normalized xyxy coordinates from 0 to 1000; the harness converts to pixel xywh.')


def _error_weights(category_count: int, compact_geometry: bool, can_edit_geometry: bool, *,
                   small_geometry: bool) -> dict[str, int]:
    weights = ERROR_WEIGHTS.copy()
    if category_count == 1:
        del weights['class']
        weights['spurious'] += 15
        weights['localization'] += 10
    elif category_count >= WIDE_CATALOG:
        weights['class'] -= 10
        weights['spurious'] += 10
    if compact_geometry:
        weights['localization'] -= 5
        weights['missing'] -= 5
        weights['spurious'] += 10
    if small_geometry:
        weights['duplicate'] -= 15
        weights['spurious'] += 15
    if not can_edit_geometry:
        weights['spurious'] += weights.pop('localization') + weights.pop('missing')
    return weights


def _corrupt_one(scored, repair_boxes, categories, width, height, rng, semantic_qa):
    state = [{'label': a['label'], 'bbox': list(a['bbox']), 'tag': f'g{i}'} for i, a in enumerate(scored)]
    indices = list(range(len(scored)))
    rng.shuffle(indices)
    short_edges = [min(a['bbox'][2:]) * 1024 / max(width, height) for a in scored]
    small_geometry = median(short_edges) < SMALL_EDGE
    compact_geometry = len(scored) >= DENSE_AT or small_geometry
    spatially_eligible = [i for i in indices if repair_boxes[i] is not None and short_edges[i] >= SMALL_EDGE]
    weights = _error_weights(len(categories), compact_geometry, bool(spatially_eligible),
                             small_geometry=small_geometry)
    iou_ranges = {**ERROR_IOU, 'localization': (
        COMPACT_LOCALIZATION_IOU if compact_geometry else ERROR_IOU['localization'])}
    order = sorted(weights, key=lambda op: rng.expovariate(weights[op]))
    rejected = []
    for op in order:
        if op == 'spurious':
            eligible = [None]
        elif op in {'localization', 'missing'}:
            eligible = spatially_eligible
        else:
            eligible = indices
        for index in eligible:
            candidate, edit = _try_edit(op, index, 'e1', state, scored, categories, None,
                                        width, height, rng, semantic_qa, *OP_EXPECTED[op],
                                        iou_range=iou_ranges.get(op))
            if candidate is not None:
                return candidate, edit, rejected
            rejected.append({'op': op, 'reference_index': index, 'attempts': EDIT_ATTEMPTS, 'reason': edit})
    raise RecordRejected(f'No valid single repair among {len(rejected)} attempted corruptions: {rejected[-1]}')


def _build_episode(record: dict, snapshot: Path, root: Path, seed: int) -> dict:
    identity = _identity(record, seed, snapshot)
    eid, image_id = f"ep_{identity[:24]}", f"im_{identity[:24]}"
    width, height = record['width'], record['height']
    catalog = load_json(safe_path(snapshot, record['catalog_path']))
    categories = catalog['target_agent_labels']
    if not categories or len(categories) != len(set(categories)):
        raise ValueError(f"Invalid source category catalog for {eid}")
    refs, native, roles, ignore_regions = [], {}, {}, []
    role_names = {'instance': 'instance', 'group': 'group_region', 'crowd': 'crowd_region', 'ignore': 'ignore_region'}
    for i, annotation in enumerate(record['annotations']):
        rid = f"g_{i + 1:04d}"
        role = role_names[annotation['role']]
        native[rid] = dict(annotation)
        if role == 'ignore_region':
            ignore_regions.append({'label': None, 'bbox': list(annotation['bbox'])})
            continue
        if role in {'instance', 'group_region'} and annotation['label'] not in categories:
            raise ValueError(f"Unknown source category {annotation['label']!r} in {eid}")
        refs.append({'id': rid, 'label': annotation['label'], 'bbox': list(annotation['bbox'])})
        roles[rid] = role
    semantics = {'source_key': record['source_dataset'], 'profile_version': '1', 'roles': roles,
                 'ignore_regions': ignore_regions, 'coverage': record['coverage']}
    scored_indices = match_annotations([], refs, .75, source_semantics=semantics)['unmatched_references']
    scored = [refs[i] for i in scored_indices]
    g = len(scored)
    detail = {'episode_id': eid, 'source_dataset': record['source_dataset'], 'source_split': record['source_split'],
              'scored_units': g, 'neutral_units': len(refs) + len(ignore_regions) - g}
    if not g:
        raise BuildConflict('no_scored_units', detail, 'No source-scored annotation units')
    max_calls = default_benchmark(1)['budget']['max_tool_calls']
    repair_boxes = [_repair_box(ann['bbox'], width, height) for ann in scored]
    rng = random.Random(identity)

    def semantic_qa(candidate, target, expected_fp, expected_fn):
        outcome = match_annotations(candidate, refs, .75, source_semantics=semantics)
        if (outcome['fp'], outcome['fn']) != (expected_fp, expected_fn):
            return (f"semantic FP/FN {outcome['fp']}/{outcome['fn']} differ from "
                    f"expected {expected_fp}/{expected_fn}")
        if any(not meets_iou_threshold(pair['iou'], 1.0) for pair in outcome['matches']):
            return 'an initial true positive is not an exact reference box'
        return None

    try:
        state, edit, rejected = _corrupt_one(scored, repair_boxes, categories, width, height, rng, semantic_qa)
    except RecordRejected as exc:
        raise BuildConflict('constraint_conflict', detail, str(exc)) from exc
    edits = [edit]
    published, ids = _publish(state, rng)
    for edit in edits:
        edit['annotation_id'] = ids.get(edit.pop('tag'))
        if edit.get('reference_id'):
            index = int(edit['reference_id'].split('_')[-1]) - 1
            edit['reference_id'] = scored[index]['id']
    counts = match_annotations(published, refs, .75, source_semantics=semantics)
    if len(edits) + 1 > max_calls:
        raise BuildConflict('constraint_conflict', detail, f'verified plan {len(edits)} plus finish exceeds budget')
    source = safe_path(snapshot, record['image_path'])
    suffix = source.suffix.lower()
    if suffix not in {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}:
        raise ValueError(f"Unsupported source image suffix {suffix!r} for {eid}")
    asset = f"assets/{image_id}{suffix}"
    destination = safe_path(root / 'input', asset)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if file_sha256(destination) != record['image_sha256']:
        raise ValueError(f"Copied image hash mismatch for {eid}")
    public = {'episode_id': eid, 'task': 'Audit, repair and recheck annotations for this single image without damaging valid content.',
              'image': {'id': image_id, 'file': asset, 'width': width, 'height': height, 'metadata': {'document_ids': ['policy_1']}},
              'categories': categories, 'documents': {'policy_1': {'kind': 'annotation_policy', 'text': _policy(record)}},
              'state': {'annotations': published}}
    validate_input(public)
    # Replay a concrete inverse plan through the environment's operation primitive.
    # Each non-label-only box is a valid decoded model-grid box.
    restored = published
    repair_plan = []
    scored_by_id = {ann['id']: (ann, repair_boxes[i]) for i, ann in enumerate(scored)}
    for number, edit in enumerate(reversed(edits), 1):
        kind = edit['op']
        if kind in {'duplicate', 'spurious'}:
            operation = {'op': 'delete_annotation', 'annotation_id': edit['annotation_id']}
        elif kind == 'missing':
            target, box = scored_by_id[edit['reference_id']]
            operation = {'op': 'add_annotation', 'label': target['label'], 'bbox': box}
        else:
            target, box = scored_by_id[edit['reference_id']]
            changes = {}
            if kind in {'class', 'joint'}:
                changes['label'] = target['label']
            if kind in {'localization', 'joint'}:
                changes['bbox'] = box
            operation = {'op': 'update_annotation', 'annotation_id': edit['annotation_id'], 'set': changes}
        restored, _ = apply_operations(restored, [operation], [f'repair_{number:04d}'] if kind == 'missing' else [])
        validate_annotations(restored, public)
        repair_plan.append(operation)
    final = match_annotations(restored, refs, .75, source_semantics=semantics)
    if final['tp'] != g or final['fp'] or final['fn']:
        raise BuildConflict('constraint_conflict', detail, f"inverse plan did not restore source score: TP/FP/FN={final['tp']}/{final['fp']}/{final['fn']}")
    input_path = f"input/episodes/{eid}/input.json"
    reference_path = f"ground_truth/episodes/{eid}/reference.json"
    sizes = {'small' if ann['bbox'][2] * ann['bbox'][3] < 32 ** 2 else
             'medium' if ann['bbox'][2] * ann['bbox'][3] < 96 ** 2 else 'large' for ann in scored}
    reference = {'episode_id': eid, 'image_id': image_id, 'input_ref': input_path,
                 'evaluation_basis': 'source_annotation_reconstruction', 'automated_validation': 'passed',
                 'annotation_coverage': 'source_declared',
                 'state': {'annotations': refs}, 'source_semantics': semantics,
                 'scope': {'complete': False, 'ignore_policy': 'source_profile', 'review_status': 'not_reviewed', 'categories': categories},
                 'metadata': {'source_dataset': record['source_dataset'], 'source_version': record['source_version'],
                              'source_split': record['source_split'], 'source_subset': record.get('source_subset'),
                              'density_bin': '1-4' if g <= 4 else '5-15' if g <= 15 else '16+',
                              'size_bin': next(iter(sizes)) if len(sizes) == 1 else 'mixed',
                              'native_image_id': record['native_image_id'], 'native_annotations': native, 'split': 'test',
                              'domain': record['source_dataset'], 'original_group': record['image_id']}}
    write_json(safe_path(root, input_path), public)
    write_json(safe_path(root, reference_path), reference)
    detail.update(initial_tp=counts['tp'], initial_fp=counts['fp'], initial_fn=counts['fn'],
                  tp_over_gt=counts['tp'] / g, repair_calls_lower_bound=len(edits),
                  verified_repair_plan_calls=len(edits), status='passed')
    write_json(root / 'build_metadata' / 'generation_logs' / f'{eid}.json',
               {'episode_id': eid, 'seed_identity': identity, 'edits': edits, 'repair_plan': repair_plan,
                'rejected_edit_candidates': rejected, 'qa': detail})
    return {'public': {'episode_id': eid, 'input': input_path, 'split': 'test'},
            'reference': {'episode_id': eid, 'reference': reference_path, 'source_dataset': record['source_dataset'],
                          'source_split': record['source_split'], 'split': 'test'}, 'qa': detail,
            'provenance': {'episode_id': eid, 'collection_image_id': record['image_id'], 'image_sha256': record['image_sha256'],
                           'source_dataset': record['source_dataset'], 'source_version': record['source_version'],
                           'source_split': record['source_split'], 'source_subset': record.get('source_subset'),
                           'native_image_id': record['native_image_id']}}


def build(snapshot: str | Path, output: str | Path, episodes: str | int = 'all', seed: int = 20261031,
          *, _selected_ids: list[str] | None = None, _baseline_selection: dict | None = None) -> dict:
    from .collection import load_collection

    snapshot, root = Path(snapshot), Path(output)
    if type(seed) is not int:
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if root.exists():
        raise FileExistsError(f"Dataset output must be a new directory: {root}")
    if root.resolve().is_relative_to(snapshot.resolve()):
        raise ValueError("Dataset output must be outside the collection snapshot")
    manifest = load_collection(snapshot)
    records = [r for r in manifest['records'] if r['build_eligible']]
    if _selected_ids is not None:
        selected = set(_selected_ids)
        records = [r for r in records if r['image_id'] in selected]
        if len(selected) != len(_selected_ids) or len(records) != len(selected):
            raise ValueError('Benchmark selection contains duplicate, missing, or ineligible image IDs')
    records = _ordered(records, seed, snapshot)
    if episodes != 'all':
        try:
            count = int(episodes)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"episodes must be 'all' or a positive integer: {episodes!r}") from exc
        if isinstance(episodes, bool) or str(count) != str(episodes) or count < 1 or count > len(records):
            raise ValueError(f"episodes must be in [1, {len(records)}], got {episodes!r}")
        records = records[:count]
    if not records:
        raise ValueError('No build-eligible collection images')
    root.mkdir(parents=True)
    result = []
    report = {'requested': episodes, 'selected': len(records), 'attempted': 0, 'built': 0, 'status': 'building', 'episodes': []}
    try:
        for record in records:
            report['attempted'] += 1
            item = _build_episode(record, snapshot, root, seed)
            result.append(item)
            report['built'] += 1
            report['episodes'].append(item['qa'])
    except (ValueError, OSError, KeyError) as exc:
        report.update(status=exc.code if isinstance(exc, BuildConflict) else 'error', error=str(exc))
        if isinstance(exc, BuildConflict):
            report['episodes'].append({**exc.detail, 'status': exc.code, 'error': str(exc)})
        write_json(root / 'build_metadata' / 'build_report.json', report)
        raise
    report.update(status='passed', sources=dict(Counter(r['source_dataset'] for r in records)))
    code_identity = _source_tree_identity(Path(__file__).parent)
    config = {'seed': seed, 'episodes': episodes, 'split': 'test', 'error_weights': ERROR_WEIGHTS,
              'error_iou': ERROR_IOU, 'compact_localization_iou': COMPACT_LOCALIZATION_IOU,
              'dense_scored_units_min': DENSE_AT, 'small_short_edge_at_1024': SMALL_EDGE,
              'wide_catalog_min': WIDE_CATALOG, **default_benchmark(len(result))['budget'], 'recipe': RECIPE,
              'source_tree_sha256': code_identity['tree_sha256'],
              'source_semantics_sha256': code_identity['source_semantics_sha256'],
              'source_profile_revision': code_identity['source_profile_revision']}
    policy = digest({'source_tree_sha256': code_identity['tree_sha256'],
                     'source_semantics_sha256': code_identity['source_semantics_sha256'],
                     'source_profile_revision': code_identity['source_profile_revision'],
                     'sources': [{'source_dataset': r['source_dataset'], 'source_profile': r['source_profile'],
                                  'catalog_sha256': file_sha256(safe_path(snapshot, r['catalog_path']))} for r in records]})
    write_json(root / 'benchmark.json', default_benchmark(len(result), 'collected'))
    write_json(root / 'input' / 'episodes.json', {'episodes': [x['public'] for x in result]})
    write_json(root / 'ground_truth' / 'episodes.json', {'episodes': [x['reference'] for x in result]})
    write_json(root / 'build_metadata' / 'build_config.json', config)
    write_json(root / 'build_metadata' / 'build_report.json', report)
    write_json(root / 'build_metadata' / 'provenance.json', {'collection_fingerprint': manifest['content_fingerprint'],
                 'collection_manifest_sha256': file_sha256(snapshot / 'collection_manifest.json'),
                 'source_tree': code_identity,
                 'images': [x['provenance'] for x in result]})
    if _baseline_selection is not None:
        write_json(root / 'build_metadata' / 'baseline_selection.json', _baseline_selection)
    files = {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(root.rglob('*')) if p.is_file()}
    dataset_manifest = {'format': 'annotrepair-collected-dataset-manifest-v1', 'files': files,
                        'tree_sha256': digest(files), 'source_policy_fingerprint': policy,
                        'collection_fingerprint': manifest['content_fingerprint'],
                        'collection_manifest_sha256': file_sha256(snapshot / 'collection_manifest.json')}
    write_json(root / 'dataset_manifest.json', dataset_manifest)
    return {'dataset_manifest': dataset_manifest, 'report': report, 'episodes': [x['public'] for x in result]}
