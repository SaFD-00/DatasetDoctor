"""Extract a stratified baseline from an existing verified benchmark."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .collected_data import build
from .common import file_sha256, load_json
from .dataset_verification import MANIFEST_NAME, verify_dataset
from .path_contract import safe_path
from .schemas import DEFAULT_BENCHMARK_EPISODES
from .source_semantics import match_annotations

EPISODES_PER_SOURCE = 5
BASELINE_SOURCE_COUNT = DEFAULT_BENCHMARK_EPISODES // EPISODES_PER_SOURCE
BASELINE_MODEL = 'Qwen/Qwen3.5-4B'
BASELINE_SUCCESS_RATE_TARGET = (0.15, 0.30)


def _population(dataset: Path) -> dict[str, list[dict]]:
    expected = load_json(dataset / 'benchmark.json')['scale']['num_episodes']
    entries = load_json(dataset / 'input/episodes.json')['episodes']
    inputs = {entry['episode_id']: entry['input'] for entry in entries if entry['split'] == 'test'}
    provenance = load_json(dataset / 'build_metadata/provenance.json')['images']
    if (len(entries) != expected or len(inputs) != expected or len(provenance) != expected
            or {row['episode_id'] for row in provenance} != inputs.keys()):
        raise ValueError('Baseline population must have matching test episode and provenance lists')

    groups = defaultdict(list)
    for record in provenance:
        episode_id = record['episode_id']
        public_path = inputs[episode_id]
        public = load_json(safe_path(dataset, public_path))
        reference_path = f'ground_truth/episodes/{episode_id}/reference.json'
        reference = load_json(safe_path(dataset, reference_path))
        annotations = reference['state']['annotations']
        indices = match_annotations([], annotations, .75, reference['source_semantics'])['unmatched_references']
        generation = load_json(safe_path(dataset, f'build_metadata/generation_logs/{episode_id}.json'))
        if not indices or len(generation['edits']) != 1:
            raise ValueError(f'Baseline population requires scored objects and one injected error: {episode_id}')
        image = public['image']
        image_path = f"input/{image['file']}"
        edge = median(min(annotations[i]['bbox'][2:]) * 1024 / max(image['width'], image['height']) for i in indices)
        groups[record['source_dataset']].append({
            'episode_id': episode_id, 'collection_image_id': record['collection_image_id'],
            'error': generation['edits'][0]['op'], 'scored_units': len(indices),
            'short_edge_at_1024': round(edge, 2), 'files': [public_path, reference_path, image_path],
        })
    return groups


def _select_source(rows: list[dict]) -> list[dict]:
    size = len(rows)
    if size < EPISODES_PER_SOURCE:
        raise ValueError(f'Each baseline source must supply at least {EPISODES_PER_SOURCE} episodes, got {size}')
    ordered = sorted(rows, key=lambda row: (row['scored_units'], row['short_edge_at_1024'], row['episode_id']))
    mix = Counter(row['error'] for row in rows)
    candidates = []
    for i in range(EPISODES_PER_SOURCE):
        group = ordered[i * size // EPISODES_PER_SOURCE:(i + 1) * size // EPISODES_PER_SOURCE]
        center = median(row['short_edge_at_1024'] for row in group)
        nearest = {}
        for row in sorted(group, key=lambda r: (abs(r['short_edge_at_1024'] - center), r['episode_id'])):
            nearest.setdefault(row['error'], (row, abs(row['short_edge_at_1024'] - center)))
        candidates.append(nearest.values())

    def rank(combination):
        counts = Counter(row['error'] for row, _ in combination)
        error_distance = sum(abs(counts[op] * size - count * EPISODES_PER_SOURCE) for op, count in mix.items())
        return error_distance, sum(delta for _, delta in combination), tuple(row['episode_id'] for row, _ in combination)

    return [row for row, _ in min(product(*candidates), key=rank)]


def extract_baseline(dataset: str | Path, snapshot: str | Path, output: str | Path) -> dict:
    """Build and atomically publish the 12-source, 60-episode baseline."""
    dataset, snapshot, output = Path(dataset).resolve(), Path(snapshot).resolve(), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Baseline output must be a new directory: {output}')
    output = output.resolve()
    if output.is_relative_to(dataset) or output.is_relative_to(snapshot):
        raise ValueError(f'Baseline output must be outside both input trees: {output}')
    verified = verify_dataset(dataset)
    if verified['mode'] != 'collected_benchmark':
        raise ValueError(f'Baseline extraction requires a verified collected benchmark: {dataset}')
    original = load_json(dataset / MANIFEST_NAME)
    if original['collection_manifest_sha256'] != file_sha256(snapshot / 'collection_manifest.json'):
        raise ValueError(f'Raw snapshot does not match the baseline population: {snapshot}')
    groups = _population(dataset)
    if len(groups) != BASELINE_SOURCE_COUNT:
        raise ValueError(f'Expected {BASELINE_SOURCE_COUNT} baseline sources, got {len(groups)}')
    selection = {key: _select_source(rows) for key, rows in sorted(groups.items())}
    selected = [row for rows in selection.values() for row in rows]
    ids = [row['collection_image_id'] for row in selected]
    metadata = {'source_dataset_manifest_sha256': verified['binding']['manifest_sha256'],
                'episodes_per_source': EPISODES_PER_SOURCE,
                'target': {'model_id': BASELINE_MODEL, 'metric': 'episode_success_rate',
                           'range': list(BASELINE_SUCCESS_RATE_TARGET)},
                'sources': selection}
    paths = {path for row in selected for path in row['files']}
    seed = load_json(dataset / 'build_metadata/build_config.json')['seed']

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='annotrepair-baseline-', dir=output.parent) as scratch:
        staged = Path(scratch) / 'benchmark'
        result = build(snapshot, staged, episodes=DEFAULT_BENCHMARK_EPISODES, seed=seed,
                       _selected_ids=ids, _baseline_selection=metadata)
        files = result['dataset_manifest']['files']
        for path in sorted(paths):
            if files.get(path) != original['files'][path]:
                raise ValueError(f'Baseline extraction changed a source episode file: {path}')
        staged.rename(output)
    return {'output': str(output), 'episodes': len(result['episodes']), 'sources': result['report']['sources'],
            'dataset_fingerprint': file_sha256(output / MANIFEST_NAME), 'target': metadata['target']}
