from copy import deepcopy
import pytest

from annotrepair.source_semantics import match_annotations
from annotrepair.metrics import evaluate_outcome, _error_profile
from annotrepair.evaluation import review_gate


def a(id, box, label='car'):
    return {'id': id, 'label': label, 'bbox': box}


def policy(source, roles, **kw):
    return {'source_key': source, 'profile_version': '1', 'roles': roles, 'ignore_regions': [], **kw}


def test_group_envelope_is_one_unit_and_not_internal_coverage():
    refs = [a('g', [0, 0, 100, 100])]
    sem = policy('open_images', {'g':'group_region'}, coverage={'positive_labels':['car'], 'negative_labels':[], 'hierarchy':{}, 'policy_revision':'open-images-v7-human-verified-boxable-v1'})
    small = match_annotations([a('p',[10,10,10,10])], refs, .75, sem)
    assert (small['tp'], small['fp'], small['fn']) == (0, 1, 1)
    double = match_annotations([a('p',[0,0,100,100]), a('q',[0,0,100,100])], refs, .75, sem)
    assert (double['tp'], double['fp'], double['fn']) == (1, 1, 0)
    assert double['role_counts']['group_region'] == {'tp':1,'fn':0}


def test_role_ties_and_native_ids_do_not_affect_scores():
    refs = [a('x',[0,0,20,20]), a('y',[0,0,20,20])]
    sem = policy('coco', {'x':'group_region','y':'instance'})
    original = match_annotations([a('p',[0,0,20,20])], refs, .75, sem)
    swapped = [a('new-y',[0,0,20,20]),a('new-x',[0,0,20,20])]
    other = match_annotations([a('other',[0,0,20,20])], swapped, .75, policy('coco', {'new-x':'group_region','new-y':'instance'}))
    assert original['role_counts'] == other['role_counts']
    assert (original['tp'],original['fp'],original['fn']) == (1,0,1)


def test_coco_crowd_prioritizes_instance_then_same_class_prediction_overlap():
    refs = [a('i',[0,0,10,10]), a('c',[0,0,100,100])]
    preds = [a('p',[0,0,10,10]),a('p2',[20,20,10,10]),a('p3',[20,20,10,10],'dog')]
    m = match_annotations(preds, refs, .75, policy('coco', {'i':'instance','c':'crowd_region'}))
    assert (m['tp'],m['fp'],m['fn'],len(m['neutral_predictions'])) == (1,1,0,1)


def test_kitti_dontcare_boundary_is_strict_and_class_agnostic():
    sem = policy('kitti', {'d':'ignore_region'})
    refs = [a('d',[0,0,7,10], 'DontCare')]
    m = match_annotations([a('exact',[0,0,10,10]),a('more',[0,0,9,10])], refs, .75, sem)
    assert (m['fp'],len(m['neutral_predictions'])) == (1,1)


@pytest.mark.parametrize('label,limit', [('Car', 7), ('Pedestrian', 5), ('Cyclist', 5)])
def test_kitti_official_dontcare_thresholds_are_strict(label, limit):
    refs = [a('d', [0, 0, limit, 10], 'kitti:DontCare')]
    preds = [a('exact', [0, 0, 10, 10], 'kitti:' + label),
             a('more', [0, 0, limit + 1, 10], 'kitti:' + label)]
    result = match_annotations(preds, refs, .75, policy('kitti', {'d': 'ignore_region'}))
    assert result['unmatched_predictions'] == [0]
    assert result['neutral_predictions'] == [1]


@pytest.mark.parametrize('label', ['Van', 'Truck', 'Tram', 'Person_sitting', 'Misc'])
def test_kitti_other_native_classes_are_scored_inside_dontcare(label):
    refs = [a('d', [0, 0, 10, 10], 'kitti:DontCare'),
            a('g', [0, 0, 10, 10], 'kitti:' + label)]
    preds = [a('match', [0, 0, 10, 10], 'kitti:' + label),
             a('extra', [0, 0, 10, 10], 'kitti:' + label)]
    result = match_annotations(preds, refs, .75, policy('kitti', {'d': 'ignore_region', 'g': 'instance'}))
    assert (result['tp'], result['fp'], result['fn']) == (1, 1, 0)
    assert result['neutral_predictions'] == []
    outside = match_annotations([a('outside', [20, 20, 10, 10], 'kitti:' + label)], refs, .75,
                                policy('kitti', {'d': 'ignore_region', 'g': 'instance'}))
    assert (outside['tp'], outside['fp'], outside['fn']) == (0, 1, 1)


def test_kitti_unknown_label_overlapping_dontcare_still_fails():
    refs = [a('d', [0, 0, 10, 10], 'kitti:DontCare')]
    with pytest.raises(ValueError, match='KITTI DontCare policy undefined'):
        match_annotations([a('p', [0, 0, 10, 10], 'kitti:unknown')], refs, .75,
                          policy('kitti', {'d': 'ignore_region'}))


def test_visdrone_union_map_precedes_matching_and_includes_half():
    refs = [a('r1',[0,0,3,10],'ignored'),a('r2',[3,0,3,10],'ignored'),a('g',[1,1,10,10])]
    sem = policy('visdrone', {'r1':'ignore_region','r2':'ignore_region','g':'instance'})
    m = match_annotations([a('p',[1,1,10,10])], refs, .75, sem)
    assert m['tp'] == 0 and m['fn'] == 0 and m['fp'] == 0 and m['neutral_predictions'] == [0]
    assert match_annotations([], refs, .75, sem)['unmatched_references'] == []


def test_open_images_missing_coverage_and_hierarchy_propagation():
    with pytest.raises(ValueError, match='coverage'):
        match_annotations([], [], .75, policy('open_images', {}))
    sem = policy('open_images', {}, coverage={'positive_labels':['child'], 'negative_labels':['negative_parent'], 'hierarchy':{'child':['parent'], 'negative_child':['negative_parent']}, 'policy_revision':'open-images-v7-human-verified-boxable-v1'})
    m = match_annotations([a('a',[0,0,1,1],'parent'), a('b',[0,0,1,1],'negative_child'), a('c',[0,0,1,1],'other')], [], .75, sem)
    assert m['fp'] == 2 and len(m['neutral_predictions']) == 1
    with pytest.raises(ValueError, match='conflicting'):
        bad = deepcopy(sem)
        bad['coverage']['negative_labels'] = ['parent']
        match_annotations([], [], .75, bad)


def test_source_relative_review_is_normal_and_metadata_is_not_mutated():
    r = {'scope':{'complete':False,'review_status':'not_reviewed','ignore_policy':'source_profile'}, 'source_semantics':policy('coco', {}), 'evaluation_basis':'source_annotation_reconstruction','automated_validation':'passed','annotation_coverage':'source_declared'}
    effective, pending, status = review_gate(r, False)
    assert not pending and status == 'not_reviewed' and effective == r and not effective['scope']['complete']
    with pytest.raises(ValueError, match='coverage'):
        review_gate({**r, 'automated_validation':'unknown'}, False)


def test_outcome_and_operation_profiles_use_identical_neutral_rules():
    sem = policy('kitti', {'g':'instance','d':'ignore_region'})
    refs = [a('g',[30,30,10,10]),a('d',[0,0,10,10],'DontCare')]
    inp = {'episode_id':'e','image':{'id':'im','width':100,'height':100},'categories':['car'], 'state':{'annotations':[a('p',[0,0,10,10])]}}
    ref = {'episode_id':'e','image_id':'im','scope':{'complete':False,'ignore_policy':'source_profile'},'metadata':{'source_dataset':'kitti','domain':'street','original_group':'im'},'state':{'annotations':refs},'source_semantics':sem}
    pred = {'episode_id':'e','image_id':'im','state':{'annotations':[a('new',[30,30,10,10])]}}
    result = evaluate_outcome({},inp,ref,pred)['outcome']
    assert result['initial']['fp'] == 0 and result['initial']['fn'] == 1
    assert result['final']['tp'] == 1 and result['initial_neutral_predictions'] == 1
    assert _error_profile(inp['state']['annotations'],refs,.75,sem)[0] == 1
    assert _error_profile(pred['state']['annotations'],refs,.75,sem)[0] == 0


def test_generation_metadata_is_forbidden_even_nested():
    inp = {'episode_id':'e','image':{'id':'im','width':10,'height':10},'categories':['car'], 'state':{'annotations':[]}}
    ref = {'episode_id':'e','image_id':'im','scope':{'complete':True}, 'state':{'annotations':[a('g',[0,0,1,1])]},'metadata':{'source_dataset':'coco','domain':'street','original_group':'im','nested':{'generation_history':[]}}}
    pred = {'episode_id':'e','image_id':'im','state':{'annotations':[]}}
    with pytest.raises(ValueError, match='forbidden generation metadata'):
        evaluate_outcome({},inp,ref,pred)


def test_unreviewed_source_cannot_bypass_missing_semantics():
    with pytest.raises(ValueError, match='source-relative reference'):
        review_gate({'scope': {'review_status':'not_reviewed'}}, True)


def test_group_aggregate_and_source_split_keep_failed_episode_denominators():
    from annotrepair.metrics import aggregate_results
    from annotrepair.evaluation import reference_preflight
    from annotrepair.cli import _failure

    def make_episode(eid, with_groups):
        gt = ([a('g1',[0,0,10,10]), a('g2',[20,0,10,10]), a('i',[40,0,10,10])] if with_groups else [a('i',[40,0,10,10])])
        roles = {x['id']: 'group_region' if x['id'].startswith('g') else 'instance' for x in gt}
        initial = [a('p',[0,0,10,10])] if with_groups else []
        public = {'episode_id':eid,'image':{'id':'im'+eid,'width':100,'height':100},'categories':['car'],'state':{'annotations':initial}}
        ref = {'episode_id':eid,'image_id':'im'+eid, 'scope':{'complete':False,'review_status':'not_reviewed','ignore_policy':'source_profile'},
               'evaluation_basis':'source_annotation_reconstruction','automated_validation':'passed','annotation_coverage':'source_declared',
               'source_semantics':policy('coco', roles), 'state':{'annotations':gt},
               'metadata':{'source_dataset':'coco','source_split':'train2017','density_bin':'1-4','size_bin':'small','domain':'street','original_group':eid}}
        pred = {'episode_id':eid,'image_id':'im'+eid,'state':{'annotations':[dict(v,id='p'+v['id']) for v in gt]}}
        config = {'scale':{'id':'test'}}
        return config, public, ref, pred

    config, public, ref, pred = make_episode('good', True)
    result = evaluate_outcome(config,public,ref,pred)
    result.update(process={'valid_trajectory':True,'finished':True,'within_budget':True},resources={},episode_success=True,ranking_eligible=True)
    cfg0, pub0, ref0, pred0 = make_episode('zero', False)
    zero = evaluate_outcome(cfg0,pub0,ref0,pred0)
    zero.update(process={'valid_trajectory':True,'finished':True,'within_budget':True},resources={},episode_success=True,ranking_eligible=True)
    cfgf, pubf, reff, _ = make_episode('failed', True)
    info = reference_preflight(cfgf,pubf,reff,allow_unreviewed=False)
    failed = _failure(cfgf, {'episode_id':'failed','image_id':'imfailed','input_fingerprint':'hash'}, 'DatasetDoctor', ValueError('failed'), info=info)
    assert failed['source_split'] == 'train2017' and failed['initial_group']['initial_group_fn'] == 1
    summary = aggregate_results([result,zero,failed])
    group = summary['group']
    assert (group['group_reference_units'],group['initial_group_tp'],group['initial_group_fn']) == (4,2,2)
    assert (group['final_group_tp'],group['final_group_fn'],group['final_scored_episodes']) == (2,0,2)
    assert group['group_recovery']['numerator'] == 1 and group['group_recovery']['denominator'] == 1
    assert group['group_preservation']['rate'] == 1
    assert group['group_recovery']['eligible_episodes'] == 1
    train = summary['strata']['by_source_split']['coco']['train2017']
    assert (train['attempted_episodes'],train['scored_episodes'],train['failed_or_untrusted_episodes']) == (3,2,1)
    assert train['group']['group_reference_units'] == 4
    assert summary['strata']['by_density_bin']['1-4']['attempted_episodes'] == 3
    other_source = {**failed, 'episode_id':'other', 'source_dataset':'another'}
    split_groups = aggregate_results([failed, other_source])['strata']['by_source_split']
    assert split_groups['coco']['train2017']['attempted_episodes'] == 1
    assert split_groups['another']['train2017']['attempted_episodes'] == 1
    zero_group = aggregate_results([zero])['group']
    assert zero_group['group_recovery']['rate'] is None and zero_group['group_preservation']['rate'] is None


def test_group_aggregation_accepts_legacy_failure_without_group_metadata():
    from annotrepair.metrics import aggregate_results
    failure = {'episode_id':'old','source_dataset':'coco','domain':'street','original_group':'old',
               'initial':{'tp':0,'fp':0,'fn':1,'q':0.0},'process':{'valid_trajectory':False},'resources':{}}
    summary = aggregate_results([failure])
    assert summary['group']['missing_initial_metadata_episodes'] == 1
    assert summary['group']['group_recovery']['rate'] is None
    assert summary['strata']['by_source_split'] == {}
