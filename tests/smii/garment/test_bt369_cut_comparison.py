import numpy as np
import pytest
from smii.garment.bt369_cut_comparison import merge_bt369_candidates
from smii.garment.history_physics import carrier_digest


def test_original_generator_same_physical_objective(tmp_path):
    from test_public_native_acceptance import build_case
    from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
    c=build_case(tmp_path); c.pop('scope')
    v,f=c['cloth_vertices'],c['cloth_faces']
    # Explicit artificial serializer-failure field exercises the real BT369
    # producer. It is not an Afflec measurement or material strain field.
    bt=dict(failure_field={'face_distortions':[0.,2.,0.], 'high_distortion_faces':[1]},
            source_carrier_sha256=carrier_digest(v,f),distortion_threshold=.1,
            provenance='synthetic serializer failure control')
    cuts,metadata=merge_bt369_candidates(v,f,[()],[],**bt)
    assert len(cuts)>1 and metadata['policy_count']==18
    assert sum(len(labels) for _,labels in metadata['candidate_origins'])+len(metadata['topology_refusals'])==19
    with pytest.raises(ValueError,match='same measured carrier'):
        merge_bt369_candidates(v,f,[()],[],**{**bt,'source_carrier_sha256':'wrong'})
    _,refused=merge_bt369_candidates(v,f,[()],[(1,3)],**bt)
    assert all(r['reason']=='prohibited_footprint' for r in refused['topology_refusals'])
    assert len(refused['topology_refusals'])==18
    c['cuts']=None
    c['cut_generation']=dict(risk_field='cap',risk_scale=0.,length_scale=1.,max_candidates=1,bt369=bt)
    pattern,report=FullSuitPartitioner().partition_from_native_history(**c)
    assert pattern is not None
    m=report['cut_backend_comparison']
    stats=m['same_objective_comparison']
    print(m,report['joint_comparisons'])
    assert stats['dual_forest']['evaluated']==2 and stats['bt369']['evaluated']>0
    assert stats['dual_forest']['best'][0]==report['evaluation']['score_j']
    assert all('objective_floor' not in status for _,rows in report['joint_comparisons'] for _,_,status in rows)
    assert report['selected_cut']==()
    paths=export_selected_pattern(pattern,report,tmp_path/'compare')
    assert paths['assembly'].is_file()
    import json
    manifest=json.loads(paths['manifest'].read_text())
    assert manifest['cut_backend_comparison']['same_objective_comparison']['bt369']['best'][0]==stats['bt369']['best'][0]
