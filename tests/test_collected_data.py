import sys
import types
from collections import Counter
from copy import deepcopy

import pytest
from PIL import Image

from annotrepair import cli
from annotrepair.baseline import _select_source, extract_baseline
from annotrepair.collected_data import _error_weights, _source_tree_identity, build
from annotrepair.common import file_sha256, load_json, write_json
from annotrepair.dataset_verification import DatasetVerificationError, verify_dataset
from annotrepair.evaluation import reference_preflight
from annotrepair.path_contract import safe_path
from annotrepair.source_semantics import SOURCES


def snapshot_fixture(tmp_path, *, count=4, objects=4, classes=2, group=False, size=256):
    snapshot = tmp_path / 'raw'
    snapshot.mkdir()
    records = []
    for i in range(count):
        source = 'coco' if i % 2 == 0 else 'kitti'
        directory = snapshot / source
        directory.mkdir(exist_ok=True)
        image = directory / f'{i}.png'
        Image.new('RGB', (size, size), (i, 30, 40)).save(image)
        catalog = directory / 'class_catalog.json'
        categories = [f'{source}:class{x}' for x in range(classes)]
        write_json(catalog, {'source_dataset': source, 'source_version': '1', 'target_agent_labels': categories, 'classes': [
            {'native_category_id': x, 'name': f'class{x}', 'label': label, 'is_control': False} for x, label in enumerate(categories)]})
        annotations = [{'id': f'n{j}', 'native_annotation_id': j, 'native_category_id': 0,
                        'label': categories[0], 'bbox': [float((j % 6) * 35), float((j // 6) * 35), 20., 20.],
                        'role': 'group' if group and j == 0 else 'instance',
                        'flags': {'native_flag': True}, 'original': {'id': j},
                        'source_bbox': {'format': 'xywh', 'values': [j, 0, 20, 20]}} for j in range(objects)]
        records.append({'image_id': f'image{i}', 'source_dataset': source, 'source_version': '1',
                        'source_split': 'train' if i % 2 == 0 else 'test', 'source_subset': None,
                        'native_image_id': i, 'image_path': image.relative_to(snapshot).as_posix(),
                        'image_sha256': file_sha256(image), 'width': size, 'height': size,
                        'catalog_path': catalog.relative_to(snapshot).as_posix(), 'build_eligible': True,
                        'annotation_availability': 'public', 'source_profile': {'version': '1'},
                        'coverage': {}, 'annotations': annotations})
    write_json(snapshot / 'collection_manifest.json', {'validation_status': 'passed'})
    return snapshot, {'records': records, 'content_fingerprint': 'a' * 64}


def mock_collection(monkeypatch, manifest):
    monkeypatch.setitem(sys.modules, 'annotrepair.collection', types.SimpleNamespace(load_collection=lambda _: deepcopy(manifest)))


def test_baseline_selection_spans_all_density_strata_and_preserves_error_mix():
    errors = ['duplicate', 'spurious', 'duplicate', 'spurious', 'duplicate',
              'spurious', 'duplicate', 'missing', 'spurious', 'missing']
    rows = [{'episode_id': str(i), 'scored_units': i, 'short_edge_at_1024': 10 * i, 'error': error}
            for i, error in enumerate(errors)]
    selected = _select_source(rows)
    assert [row['scored_units'] // 2 for row in selected] == list(range(5))
    assert Counter(row['error'] for row in selected) == {'duplicate': 2, 'spurious': 2, 'missing': 1}
    assert _select_source(list(reversed(rows))) == selected


def test_extract_baseline_cli_seals_sixty_episodes_and_private_target(tmp_path, monkeypatch):
    sources = sorted(SOURCES - {'flickr'})
    snapshot, manifest = snapshot_fixture(tmp_path, count=len(sources) * 6, objects=6)
    for index, record in enumerate(manifest['records']):
        source = sources[index // 6]
        catalog = f'catalogs/{source}.json'
        labels = [f'{source}:class0', f'{source}:class1']
        write_json(snapshot / catalog, {'target_agent_labels': labels})
        record.update(source_dataset=source, catalog_path=catalog)
        record['annotations'] = record['annotations'][:index % 6 + 1]
        for annotation in record['annotations']:
            annotation['label'] = labels[0]
        if source == 'open_images':
            record['coverage'] = {'policy_revision': 'open-images-v7-human-verified-boxable-v1',
                                  'positive_labels': labels[:1], 'negative_labels': labels[1:], 'hierarchy': {}}
    mock_collection(monkeypatch, manifest)
    population, output, public = tmp_path / 'population', tmp_path / 'baseline', tmp_path / 'public'
    build(snapshot, population)
    assert cli.main(['extract-baseline', '--from-dataset', str(population), '--snapshot', str(snapshot),
                     '--output', str(output)]) == 0
    report = verify_dataset(output)
    metadata = load_json(output / 'build_metadata/baseline_selection.json')
    assert set(metadata['sources']) == set(sources)
    assert {len(rows) for rows in metadata['sources'].values()} == {5}
    assert metadata['source_dataset_manifest_sha256'] == file_sha256(population / 'dataset_manifest.json')
    assert metadata['target'] == {'model_id': 'Qwen/Qwen3.5-4B', 'metric': 'episode_success_rate', 'range': [.15, .30]}
    assert load_json(output / 'benchmark.json')['scale']['num_episodes'] == 60
    assert load_json(output / 'build_metadata/build_report.json')['sources'] == dict.fromkeys(sources, 5)
    assert report['verified_files'] == 247
    assert cli.export_public(output, public)['files'] == 122
    assert not (public / 'build_metadata').exists()


def test_extract_baseline_rejects_wrong_source_count_without_output(tmp_path, monkeypatch):
    snapshot, manifest = snapshot_fixture(tmp_path, count=12)
    mock_collection(monkeypatch, manifest)
    source, output = tmp_path / 'population', tmp_path / 'baseline'
    build(snapshot, source)
    with pytest.raises(ValueError, match='Expected 12 baseline sources, got 2'):
        extract_baseline(source, snapshot, output)
    assert not output.exists()


def test_prefix_standalone_reference_and_tree_hash(tmp_path, monkeypatch):
    snapshot, manifest = snapshot_fixture(tmp_path)
    mock_collection(monkeypatch, manifest)
    short, long = tmp_path / 'short', tmp_path / 'long'
    first = build(snapshot, short, episodes=2)
    second = build(snapshot, long, episodes='all')
    assert first['episodes'] == second['episodes'][:2]
    config = load_json(short / 'build_metadata/build_config.json')
    code = load_json(short / 'build_metadata/provenance.json')['source_tree']
    assert config['max_tool_calls'] == 30 and config['max_wall_time_s'] == 500
    assert load_json(short / 'benchmark.json')['budget'] == {'max_tool_calls': 30, 'max_wall_time_s': 500}
    assert config['source_tree_sha256'] == code['tree_sha256']
    assert config['source_semantics_sha256'] == code['files']['source_semantics.py']
    for episode in first['episodes']:
        assert episode['split'] == 'test'
        for relative in [episode['input'], episode['input'].replace('input/episodes/', 'ground_truth/episodes/').replace('input.json', 'reference.json')]:
            assert (short / relative).read_bytes() == (long / relative).read_bytes()
        public = load_json(short / episode['input'])
        reference = load_json(short / episode['input'].replace('input/episodes/', 'ground_truth/episodes/').replace('input.json', 'reference.json'))
        assert reference['metadata']['native_annotations']['g_0001']['native_annotation_id'] == 0
        assert reference['metadata']['native_annotations']['g_0001']['flags'] == {'native_flag': True}
        assert reference['metadata']['density_bin'] == '1-4'
        assert reference['metadata']['size_bin'] == 'small'
        assert (short / 'input' / public['image']['file']).is_file()
        reference_preflight(load_json(short / 'benchmark.json'), public, reference, allow_unreviewed=False)
    assert verify_dataset(short)['status'] == 'passed'
    import shutil
    shutil.rmtree(snapshot)
    assert verify_dataset(short)['status'] == 'passed'
    asset = next((short / 'input' / 'assets').iterdir())
    asset.write_bytes(asset.read_bytes() + b'changed')
    with pytest.raises(DatasetVerificationError, match='tree verification failed'):
        verify_dataset(short)


def test_no_scored_units_has_no_ready_manifest(tmp_path, monkeypatch):
    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=0)
    mock_collection(monkeypatch, manifest)
    root = tmp_path / 'benchmark'
    with pytest.raises(ValueError, match='no_scored_units'):
        build(snapshot, root)
    report = load_json(root / 'build_metadata/build_report.json')
    assert report['status'] == 'no_scored_units'
    assert report['attempted'] == 1 and report['built'] == 0
    assert not (root / 'dataset_manifest.json').exists()


@pytest.mark.parametrize('objects', [30, 32, 33])
def test_dense_image_fits_thirty_calls_including_finish(tmp_path, monkeypatch, objects):
    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=objects)
    mock_collection(monkeypatch, manifest)
    root = tmp_path / 'benchmark'
    result = build(snapshot, root)
    qa = result['report']['episodes'][0]
    assert qa['scored_units'] == objects
    assert qa['initial_tp'] == objects - qa['initial_fn']
    assert qa['initial_fp'] + qa['initial_fn'] in {1, 2}
    assert qa['repair_calls_lower_bound'] == qa['verified_repair_plan_calls'] == 1
    assert verify_dataset(root)['status'] == 'passed'


def test_single_class_and_group_scoring(tmp_path, monkeypatch):
    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=10, classes=1, group=True)
    mock_collection(monkeypatch, manifest)
    root = tmp_path / 'benchmark'
    result = build(snapshot, root)
    qa = result['report']['episodes'][0]
    assert qa['scored_units'] == 10 and qa['initial_tp'] == 10 - qa['initial_fn']
    assert qa['verified_repair_plan_calls'] == 1
    entry = result['episodes'][0]
    reference = load_json(root / entry['input'].replace('input/episodes/', 'ground_truth/episodes/').replace('input.json', 'reference.json'))
    assert reference['source_semantics']['roles']['g_0001'] == 'group_region'
    assert len(load_json(root / entry['input'])['categories']) == 1


def test_safe_path_rejects_symlinks_and_traversal(tmp_path):
    (tmp_path / 'link').symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink'):
        safe_path(tmp_path, 'link/file')
    with pytest.raises(ValueError, match='inside'):
        safe_path(tmp_path, '../file')


def test_real_collection_validation_and_raw_tamper(tmp_path):
    from annotrepair.common import digest
    from annotrepair.collection.collect import _inspect

    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=3)
    for record in manifest['records']:
        image = snapshot / record['image_path']
        _, _, orientation, pixels, _ = _inspect(image)
        record.update(exif_orientation=orientation, decoded_rgb_sha256=pixels,
                      metadata_path=f"coco/source_metadata/{record['image_id']}.json")
        record['source_profile'].update(source_key=record['source_dataset'], revision='1.0')
        for ann in record['annotations']:
            ann['native_class_name'] = 'class0'
            ann['source_bbox']['values'] = ann['bbox'][:]
            ann['source_bbox']['format'] = 'xywh_pixels'
        write_json(snapshot / record['metadata_path'], record)
    files = {p.relative_to(snapshot).as_posix(): file_sha256(p) for p in sorted(snapshot.rglob('*'))
             if p.is_file() and p.name != 'collection_manifest.json'}
    manifest.update(schema_version='1.0', validation_status='passed', files=files,
                    content_fingerprint=digest(files), partitions=[], requested_total=1)
    write_json(snapshot / 'collection_manifest.json', manifest)
    assert build(snapshot, tmp_path / 'benchmark')['report']['status'] == 'passed'
    image.write_bytes(image.read_bytes() + b'tampered')
    with pytest.raises(ValueError, match='Invalid collection snapshot'):
        build(snapshot, tmp_path / 'rejected')


def test_codec_unrepresentable_box_retains_geometry(tmp_path, monkeypatch):
    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=1, classes=1, size=4096)
    manifest['records'][0]['annotations'][0]['bbox'] = [0., 0., 1., 1.]
    mock_collection(monkeypatch, manifest)
    first = build(snapshot, tmp_path / 'duplicate_repair')['episodes'][0]
    generation = load_json(tmp_path / 'duplicate_repair/build_metadata/generation_logs' / f"{first['episode_id']}.json")
    assert [edit['op'] for edit in generation['edits']] == ['duplicate']
    assert [op['op'] for op in generation['repair_plan']] == ['delete_annotation']
    initial = load_json(tmp_path / 'duplicate_repair' / first['input'])['state']['annotations']
    assert len(initial) == 2 and all(a['bbox'] == [0., 0., 1., 1.] for a in initial)
    catalog = snapshot / manifest['records'][0]['catalog_path']
    content = load_json(catalog)
    content['classes'].append({'native_category_id': 1, 'name': 'class1', 'label': 'coco:class1'})
    content['target_agent_labels'].append('coco:class1')
    write_json(catalog, content)
    monkeypatch.setattr('annotrepair.collected_data._error_weights', lambda *_, **__: {'class': 1, 'duplicate': 1e-80})
    result = build(snapshot, tmp_path / 'class_repair')
    entry = result['episodes'][0]
    public = load_json(tmp_path / 'class_repair' / entry['input'])
    assert public['state']['annotations'][0]['label'] == 'coco:class1'
    assert public['state']['annotations'][0]['bbox'] == [0., 0., 1., 1.]


def test_open_images_unverified_class_edit_is_not_scored_error(tmp_path, monkeypatch):
    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=1, classes=2, size=4096)
    record = manifest['records'][0]
    record['source_dataset'] = 'open_images'
    record['coverage'] = {'positive_labels': ['open_images:class0'], 'negative_labels': [], 'hierarchy': {},
                          'policy_revision': 'open-images-v7-human-verified-boxable-v1'}
    record['annotations'][0].update(label='open_images:class0', bbox=[0., 0., 1., 1.])
    catalog_path = snapshot / record['catalog_path']
    catalog = load_json(catalog_path)
    catalog['source_dataset'] = 'open_images'
    for item in catalog['classes']:
        item['label'] = item['label'].replace('coco:', 'open_images:')
    catalog['target_agent_labels'] = [item['label'] for item in catalog['classes']]
    write_json(catalog_path, catalog)
    mock_collection(monkeypatch, manifest)
    monkeypatch.setattr('annotrepair.collected_data._error_weights', lambda *_, **__: {'class': 1, 'duplicate': 1e-80})
    root = tmp_path / 'benchmark'
    entry = build(snapshot, root)['episodes'][0]
    generation = load_json(root / 'build_metadata/generation_logs' / f"{entry['episode_id']}.json")
    assert [edit['op'] for edit in generation['edits']] == ['duplicate']
    assert generation['rejected_edit_candidates'][0]['op'] == 'class'
    assert 'semantic FP/FN' in generation['rejected_edit_candidates'][0]['reason']


def test_corruption_weights_account_for_catalog_and_geometry():
    assert _error_weights(3, False, True, small_geometry=False) == {
        'duplicate': 25, 'spurious': 25, 'class': 25, 'localization': 15, 'missing': 10}
    assert _error_weights(1, True, True, small_geometry=False) == {
        'duplicate': 25, 'spurious': 50, 'localization': 20, 'missing': 5}
    assert _error_weights(80, False, True, small_geometry=False) == {
        'duplicate': 25, 'spurious': 35, 'class': 15, 'localization': 15, 'missing': 10}
    assert _error_weights(10, True, False, small_geometry=True) == {'duplicate': 10, 'spurious': 65, 'class': 25}


@pytest.mark.parametrize('op', ['missing', 'localization'])
def test_spatial_errors_use_visible_box_in_mixed_size_scene(tmp_path, monkeypatch, op):
    from annotrepair.matching import bbox_iou

    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=2)
    annotations = manifest['records'][0]['annotations']
    annotations[0]['bbox'] = [5., 5., 5., 5.]
    annotations[1]['bbox'] = [55., 55., 35., 35.]
    mock_collection(monkeypatch, manifest)
    monkeypatch.setattr('annotrepair.collected_data._error_weights', lambda *_, **__: {op: 1, 'duplicate': 1e-80})
    root = tmp_path / 'benchmark'
    entry = build(snapshot, root)['episodes'][0]
    edit, = load_json(root / 'build_metadata/generation_logs' / f"{entry['episode_id']}.json")['edits']
    assert (edit['op'], edit['reference_id']) == (op, 'g_0002')
    if op == 'localization':
        assert .55 <= bbox_iou(edit['before']['bbox'], edit['after']['bbox']) < .70


def test_dense_coordinate_error_uses_closer_iou(tmp_path, monkeypatch):
    from annotrepair.matching import bbox_iou

    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=16)
    mock_collection(monkeypatch, manifest)
    monkeypatch.setattr('annotrepair.collected_data._error_weights', lambda *_, **__: {'localization': 1, 'duplicate': 1e-80})
    root = tmp_path / 'benchmark'
    entry = build(snapshot, root)['episodes'][0]
    edit, = load_json(root / 'build_metadata/generation_logs' / f"{entry['episode_id']}.json")['edits']
    assert edit['op'] == 'localization'
    assert .60 <= bbox_iou(edit['before']['bbox'], edit['after']['bbox']) < .73


def test_visdrone_ignored_scored_object_is_excluded_before_quota(tmp_path, monkeypatch):
    snapshot, manifest = snapshot_fixture(tmp_path, count=1, objects=10)
    record = manifest['records'][0]
    record['source_dataset'] = 'visdrone'
    for ann in record['annotations']:
        ann['label'] = 'visdrone:class0'
    record['annotations'].append({**deepcopy(record['annotations'][0]), 'id': 'ignore',
                                  'native_annotation_id': 'ignore', 'role': 'ignore', 'label': 'visdrone:ignore'})
    catalog_path = snapshot / record['catalog_path']
    catalog = load_json(catalog_path)
    catalog['source_dataset'] = 'visdrone'
    for item in catalog['classes']:
        item['label'] = item['label'].replace('coco:', 'visdrone:')
    catalog['classes'].append({'native_category_id': 0, 'name': 'ignored regions', 'label': 'visdrone:ignore', 'is_control': True})
    catalog['target_agent_labels'] = [item['label'] for item in catalog['classes'] if not item['is_control']]
    write_json(catalog_path, catalog)
    mock_collection(monkeypatch, manifest)
    result = build(snapshot, tmp_path / 'benchmark')
    qa = result['report']['episodes'][0]
    assert qa['scored_units'] == 9
    assert qa['neutral_units'] == 2
    assert qa['initial_tp'] == 9 - qa['initial_fn']
    public = load_json(tmp_path / 'benchmark' / result['episodes'][0]['input'])
    assert 'visdrone:ignore' not in public['categories']
    reference = load_json(tmp_path / 'benchmark' / result['episodes'][0]['input'].replace('input/episodes/', 'ground_truth/episodes/').replace('input.json', 'reference.json'))
    assert len(reference['metadata']['native_annotations']) == 11
    assert len(reference['source_semantics']['ignore_regions']) == 1
    assert all(ann['label'] != 'visdrone:ignore' for ann in reference['state']['annotations'])


def test_exported_source_tree_identity_includes_nested_adapter(tmp_path):
    package = tmp_path / 'src' / 'annotrepair'
    adapter = package / 'collection' / 'adapters' / 'sample.py'
    adapter.parent.mkdir(parents=True)
    (package / 'source_semantics.py').write_text('PROFILE = 1\n')
    adapter.write_text('VALUE = 1\n')
    before = _source_tree_identity(package)
    assert 'collection/adapters/sample.py' in before['files']
    adapter.write_text('VALUE = 2\n')
    after = _source_tree_identity(package)
    assert before['tree_sha256'] != after['tree_sha256']
    assert before['source_semantics_sha256'] == after['source_semantics_sha256']
    (package / 'source_semantics.py').write_text('PROFILE = 2\n')
    assert _source_tree_identity(package)['source_semantics_sha256'] != after['source_semantics_sha256']
