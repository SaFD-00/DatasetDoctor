import json
from collections import Counter

from PIL import Image
import pytest
import yaml

from annotrepair.collection import CollectionError, load_collection
from annotrepair.collection.adapters.common import Candidate, Object
from annotrepair.collected_data import BuildConflict
from annotrepair.prepare_benchmark import prepare_benchmark
from annotrepair.source_semantics import InvalidVerifiedCoverage, SourcePolicyUndefined, match_annotations


@pytest.fixture
def sources(tmp_path, monkeypatch):
    import annotrepair.collection.adapters as adapters

    images = {}
    for index in range(8):
        path = tmp_path / f'{index}.png'
        Image.new('RGB', (64, 64), (index * 20, 50, 70)).save(path)
        images[index] = path

    class Adapter:
        def __init__(self, ctx):
            self.ctx = ctx

        def load(self):
            raw = self.ctx.options['raw_only']
            return [Candidate(str(i), f'{i}.png', [] if raw else [Object('thing', 1, [5, 6, 20, 22],
                    'xywh_pixels', {'id': i}, i, 'annotation', {})], {'id': i}, (64, 64),
                    native_image_id=i, annotation_availability='not_public' if raw else 'public',
                    build_eligible=not raw) for i in range(8)]

        def catalog(self):
            return [{'native_category_id': 1, 'name': 'thing', 'category_definition': {'id': 1}}]

        def prefetch(self, candidates):
            pass

        def prepare_candidate(self, candidate):
            pass

        def image(self, candidate):
            return images[candidate.native_image_id]

        def provenance(self):
            return {'fixture': True}

        def image_provenance(self, candidate, path):
            return {'fixture': True}

    monkeypatch.setattr(adapters, 'create', lambda name, ctx: Adapter(ctx))
    monkeypatch.setattr(adapters, 'expand_splits', lambda name, opts, ctx: [
        {**opts, 'split': split, 'raw_only': raw,
         'annotation_availability': 'not_public' if raw else 'public'}
        for split, raw in [('train', False), ('validation', False), ('test', True)]])
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'total_images': 9, 'settings': {'cache_dir': str(tmp_path / 'cache'),
        'max_candidate_attempts': 8}, 'datasets': {'coco': {'version': 'fixture', 'splits': 'all'},
                                                   'wgisd': {'version': 'fixture', 'splits': 'all'}}}, sort_keys=False))
    return config


def test_exact_cohort_preserves_rejections_and_native_partitions(sources, tmp_path, monkeypatch):
    import annotrepair.prepare_benchmark as prepare
    original = prepare._build_episode
    failed = set()

    def check(record, snapshot, output, seed):
        if record['source_dataset'] not in failed:
            failed.add(record['source_dataset'])
            raise BuildConflict('constraint_conflict', {'episode_id': record['image_id']}, 'fixture rejection')
        return original(record, snapshot, output, seed)

    monkeypatch.setattr(prepare, '_build_episode', check)
    result = prepare_benchmark(sources, tmp_path / 'raw', tmp_path / 'benchmark', episodes=6, offline=True)
    manifest = load_collection(tmp_path / 'raw')
    selection = manifest['benchmark_selection']
    assert result['report']['built'] == 6
    assert result['report']['sources'] == {'coco': 3, 'wgisd': 3}
    assert len(selection['image_ids']) == len(set(selection['image_ids'])) == 6
    assert len(manifest['records']) == 10
    assert Counter(r['benchmark_status'] for r in manifest['selection_receipts']) == {
        'selected': 6, 'constraint_conflict': 2, 'raw_only': 2}
    assert all(p['collected'] >= 1 for p in manifest['partitions'])
    assert all(r['annotations'] for r in manifest['records'] if r['annotation_availability'] == 'public')
    benchmark = json.loads((tmp_path / 'benchmark' / 'benchmark.json').read_text())
    assert benchmark['budget'] == {'max_tool_calls': 30, 'max_wall_time_s': 500}


@pytest.mark.parametrize('error', [SourcePolicyUndefined('unsupported'), InvalidVerifiedCoverage('conflict')])
def test_only_typed_policy_rejections_are_skipped(sources, tmp_path, monkeypatch, error):
    import annotrepair.prepare_benchmark as prepare
    original = prepare._build_episode
    failures = []

    def check(*args):
        if not failures:
            failures.append(True)
            raise error
        return original(*args)

    monkeypatch.setattr(prepare, '_build_episode', check)
    prepare_benchmark(sources, tmp_path / 'raw', tmp_path / 'benchmark', episodes=4, offline=True)
    receipts = load_collection(tmp_path / 'raw')['selection_receipts']
    assert any(row['benchmark_status'] in {'source_policy_undefined', 'invalid_verified_coverage'} for row in receipts)


def test_unexpected_error_and_exhaustion_fail_closed(sources, tmp_path, monkeypatch):
    import annotrepair.prepare_benchmark as prepare
    def fail(*args):
        raise RuntimeError('unexpected failure')
    monkeypatch.setattr(prepare, '_build_episode', fail)
    with pytest.raises(CollectionError, match='unexpected failure'):
        prepare_benchmark(sources, tmp_path / 'raw', tmp_path / 'benchmark', episodes=4, offline=True)
    assert not (tmp_path / 'raw' / 'collection_manifest.json').exists()
    assert not (tmp_path / 'benchmark').exists()


def test_candidate_exhaustion_is_reported_and_never_publishes(sources, tmp_path, monkeypatch):
    import annotrepair.prepare_benchmark as prepare
    def reject(record, *args):
        raise BuildConflict('constraint_conflict', {'episode_id': record['image_id']}, 'not repairable')
    monkeypatch.setattr(prepare, '_build_episode', reject)
    with pytest.raises(CollectionError, match='candidate exhaustion'):
        prepare_benchmark(sources, tmp_path / 'raw', tmp_path / 'benchmark', episodes=4, offline=True)
    report = json.loads((tmp_path / 'raw' / 'collection_validation_report.json').read_text())
    assert any('max_candidate_attempts=8' in row['error'] for row in report['errors'])
    assert not (tmp_path / 'raw' / 'collection_manifest.json').exists()
    assert not (tmp_path / 'benchmark').exists()


def test_repeated_selection_is_deterministic(sources, tmp_path):
    prepare_benchmark(sources, tmp_path / 'raw1', tmp_path / 'benchmark1', episodes=6, offline=True)
    prepare_benchmark(sources, tmp_path / 'raw2', tmp_path / 'benchmark2', episodes=6, offline=True)
    first, second = [load_collection(tmp_path / name) for name in ('raw1', 'raw2')]
    assert first['benchmark_selection'] == second['benchmark_selection']
    assert first['selection_receipts'] == second['selection_receipts']


def test_pet_candidate_level_hidden_boxes_do_not_take_public_quota(sources, tmp_path, monkeypatch):
    import annotrepair.collection.adapters as adapters
    config = yaml.safe_load(sources.read_text())
    config['datasets']['pet'] = config['datasets'].pop('coco')
    sources.write_text(yaml.safe_dump(config, sort_keys=False))
    expand = adapters.expand_splits
    create = adapters.create

    def expand_pet(name, options, ctx):
        parts = expand(name, options, ctx)
        if name == 'pet':
            for part in parts:
                part['raw_only'] = False
                part['annotation_availability'] = 'public'
        return parts

    def create_pet(name, ctx):
        adapter = create(name, ctx)
        if name == 'pet' and ctx.options['split'] == 'test':
            original = adapter.load
            def load():
                candidates = original()
                for candidate in candidates:
                    candidate.objects = []
                    candidate.annotation_availability = 'not_public'
                    candidate.build_eligible = False
                return candidates
            adapter.load = load
        return adapter

    monkeypatch.setattr(adapters, 'expand_splits', expand_pet)
    monkeypatch.setattr(adapters, 'create', create_pet)
    result = prepare_benchmark(sources, tmp_path / 'raw', tmp_path / 'benchmark', episodes=8, offline=True)
    manifest = load_collection(tmp_path / 'raw')
    assert result['report']['sources']['pet'] == 4
    assert [(p['source_split'], p['benchmark_selected']) for p in manifest['partitions']
            if p['source_dataset'] == 'pet'] == [('train', 2), ('validation', 2), ('test', 0)]


def test_native_policy_rejections_have_specific_types():
    with pytest.raises(SourcePolicyUndefined, match='ignore semantics unsupported'):
        match_annotations([], [], .75, source_semantics={'source_key': 'dfg', 'profile_version': '1',
            'roles': {}, 'ignore_regions': [{'label': None, 'bbox': [1, 1, 5, 5]}], 'coverage': {}})
    with pytest.raises(InvalidVerifiedCoverage, match='conflicting verified labels'):
        match_annotations([], [], .75, source_semantics={'source_key': 'open_images', 'profile_version': '1',
            'roles': {}, 'ignore_regions': [], 'coverage': {'positive_labels': ['cat'], 'negative_labels': ['cat'],
                'hierarchy': {}, 'policy_revision': 'open-images-v7-human-verified-boxable-v1'}})
