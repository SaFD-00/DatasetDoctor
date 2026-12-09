"""Collect a source-bound cohort and build an exact number of valid episodes."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .collection.collect import CollectionError, collect
from .collected_data import BuildConflict, _build_episode, build
from .schemas import DEFAULT_BENCHMARK_EPISODES
from .source_semantics import InvalidVerifiedCoverage, SourcePolicyUndefined


def prepare_benchmark(config, snapshot, output, *, episodes=DEFAULT_BENCHMARK_EPISODES, seed=20261031, offline=False):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError(f"episodes must be a positive integer, got {episodes!r}")
    if type(seed) is not int:
        raise ValueError(f"seed must be an integer, got {seed!r}")
    snapshot, output = Path(snapshot), Path(output)
    if output.exists():
        raise FileExistsError(f"Dataset output must be a new directory: {output}")
    if output.resolve().is_relative_to(snapshot.resolve()) or snapshot.resolve().is_relative_to(output.resolve()):
        raise ValueError("Collection snapshot and dataset output must be separate directories")

    def check(record, root):
        if not record['build_eligible']:
            return {'code': record.get('build_exclusion', {}).get('code', 'raw_only'),
                    'annotation_availability': record['annotation_availability']}
        try:
            with TemporaryDirectory(prefix='annotrepair-cohort-') as temporary:
                _build_episode(record, root, Path(temporary), seed)
        except BuildConflict as exc:
            return {'code': exc.code, 'detail': exc.detail, 'error': str(exc)}
        except SourcePolicyUndefined as exc:
            return {'code': 'source_policy_undefined', 'error': str(exc)}
        except InvalidVerifiedCoverage as exc:
            return {'code': 'invalid_verified_coverage', 'error': str(exc)}
        return None

    manifest = collect(config, snapshot, total=episodes, offline=offline, _cohort_check=check)
    selection = manifest['benchmark_selection']
    selected = set(selection['image_ids'])
    counts = Counter(record['source_dataset'] for record in manifest['records'] if record['image_id'] in selected)
    if len(selected) != episodes or any(counts[source] != count for source, count in selection['requested_counts'].items()):
        raise CollectionError(f"Benchmark selection count mismatch: requested={selection['requested_counts']}, actual={dict(counts)}")
    return build(snapshot, output, episodes=episodes, seed=seed, _selected_ids=selection['image_ids'])
