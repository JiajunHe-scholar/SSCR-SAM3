"""Fixed E16 protocol and strict E14/E15 cache validation. CPU-only imports."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from e14_io import rgb, binary, canonical_sha, input_identity
from roadwater_runtime import sha256_file

BUNDLE = Path(__file__).resolve().parents[1]
DEEP = 'hydroshare_deepflood_2024'
WEB = 'hydroshare_webcoos_2024'
PROMPTS = [
    ('water', 'water', 1), ('flood_water', 'flood water', 2),
    ('puddle', 'puddle', 2), ('standing_water', 'standing water', 2),
    ('road_puddle', 'road puddle', 2), ('roadside_puddle', 'roadside puddle', 2),
    ('indoor_flood_water', 'indoor flood water', 2), ('water_surface', 'water surface', 2),
    ('turbid_flood_water', 'turbid flood water', 3), ('muddy_water', 'muddy water', 3),
    ('clear_water', 'clear water', 3), ('shallow_water', 'shallow water', 3),
    ('reflective_puddle', 'reflective puddle', 3), ('shallow_puddle', 'shallow puddle', 3),
    ('water_filled_pothole', 'water-filled pothole', 3),
    ('water_filled_depression', 'water-filled depression', 3),
    ('curbside_puddle', 'curbside puddle', 3), ('water_on_ground', 'water on ground', 3),
]
LOW_VARIANTS = [dict(id=p+'_c010', prompt=t, confidence_threshold=.1)
                for p,t,_ in PROMPTS[:2]]
DEV_VARIANTS = [dict(id=p+'_c030', prompt=t, confidence_threshold=.3, level=l)
                for p,t,l in PROMPTS]
E14_METHODS = ['water_T', 'flood_water_T', 'Text_OR', 'Union_OR']
E14_ALL_METHODS = {'water_T','water_B','water_U','flood_water_T','flood_water_B','flood_water_U','Text_OR','Union_OR'}
MODEL_KEYS = ['sam3_commit','checkpoint','checkpoint_bytes','checkpoint_sha256','resolution',
              'precision','seed','compile','pixel_threshold']
AUTHOR_IDS_SHA256 = '05bc790e2b7e0de5ff9659bfdaf586cff7332b9c50242be85533964ca92a863e'
SHARED_CODE = {'abcd_sam3_adapter.py':'3b6b61bfa9284c5820e5f68cb6e8b3ba8df524984e53bae804a69a759de10c94',
               'roadwater_runtime.py':'d6e5ffec49ebd5b97728bb03a28549c29f715aa3f00a5cd544cee99daf1de584'}

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def within(root, relative):
    root=Path(root).resolve();p=(root/relative).resolve()
    if not p.is_relative_to(root): raise ValueError(f'Unsafe relative path: {relative}')
    return p

def validate_config(cfg, bank):
    fixed=dict(sam3_commit='f92a5efc4001ebfe9d050d43e61f6fb10e02d73c',
        checkpoint='checkpoints/sam3/sam3.pt',checkpoint_bytes=3450062241,
        checkpoint_sha256='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',
        resolution=1008,precision='bfloat16',seed=20261112,compile=False,pixel_threshold=.5,
        experiment_id='P1_E16_FAIR_BASELINES_AND_PROMPT_SCREEN',
        phase='retrospective_development_after_E14_E15',selection_seed=20261115,
        development_count=120,author_subset_count=208,deepflood_count=1040,
        baseline_confidence_threshold=.3,view_strategy='full_image',
        evaluation_scope='all_original_pixels_original_GT',automatic_winner_selection=False,
        low_variants=LOW_VARIANTS,dev_variants=DEV_VARIANTS)
    for key,value in fixed.items():
        if cfg.get(key)!=value: raise ValueError(f'Fixed E16 configuration differs: {key}')
    entries=bank.get('prompts',[])
    if [(x['id'],x['text'],x['level']) for x in entries]!=PROMPTS:
        raise ValueError('Fixed 18-prompt bank differs')
    if any(x.get('deployment_status')!='inactive_candidate' for x in entries[2:]):
        raise ValueError('Candidate prompts must remain inactive in this experiment')
    if bank.get('automatic_scene_routing_implemented') is not False:
        raise ValueError('This package evaluates a prompt library, not an implemented scene router')
    for name,digest in SHARED_CODE.items():
        if sha256_file(BUNDLE/'scripts'/name)!=digest:
            raise ValueError(f'Inherited model adapter/runtime was modified: {name}')

def author_ids(path=None):
    path=Path(path or BUNDLE/'configs/deepflood_author_subset_ids.txt')
    if sha256_file(path)!=AUTHOR_IDS_SHA256: raise ValueError('Author 208-ID list changed')
    ids=path.read_text(encoding='utf-8').splitlines()
    if len(ids)!=208 or len(set(ids))!=208: raise ValueError('Author subset is not 208 unique IDs')
    return ids

def select_development(samples, authors, seed=20261115, n=120):
    """Only fixed dataset/sample IDs enter this ordering; no mask or GT statistic."""
    ids=[s['sample_id'] for s in samples if s['dataset_id']==DEEP]
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate sample IDs')
    if not set(authors).issubset(ids): raise ValueError('Author subset has unmapped sample IDs')
    remaining=set(ids)-set(authors)
    if len(remaining)<n: raise ValueError('Not enough development candidates')
    digest=lambda sid: hashlib.sha256((str(seed)+sid).encode('utf-8')).hexdigest()
    return sorted(remaining,key=lambda sid:(digest(sid),sid))[:n]

def expected_jobs(samples, development):
    dev=set(development);jobs=[]
    for s in samples:
        sid=s['sample_id']
        for v in LOW_VARIANTS: jobs.append(dict(sample_id=sid,variant_id=v['id'],**{k:v[k] for k in ['prompt','confidence_threshold']}))
    # Finish the full same-threshold baselines before the optional candidate screen.
    for s in samples:
        sid=s['sample_id']
        if sid in dev:
            for v in DEV_VARIANTS[2:]:
                jobs.append(dict(sample_id=sid,variant_id=v['id'],**{k:v[k] for k in ['prompt','confidence_threshold']}))
    return jobs

def _load_deep_samples(root, obj):
    entries=obj.get('samples') if isinstance(obj,dict) else obj
    if not isinstance(entries,list): raise ValueError('Invalid E14 sample list')
    if dict(Counter(s['dataset_id'] for s in entries))!={DEEP:1040,WEB:35}:
        raise ValueError('E14 must contain the completed 1040 Deepflood + 35 WebCOOS baseline')
    if len({s['sample_id'] for s in entries})!=1075: raise ValueError('Duplicate E14 sample IDs')
    result=[]
    for original in entries:
        if original['dataset_id']!=DEEP: continue
        s=dict(original);sid=s['sample_id']
        if not re.fullmatch(r'deepflood_[0-9]{4}',sid): raise ValueError(f'Unexpected Deepflood sample ID: {sid}')
        for key in ['image_path','gt_path']:
            p=Path(s[key]);p=p if p.is_absolute() else root/p;p=p.resolve()
            digest=sha256_file(p);expected=s[key.replace('_path','_sha256')]
            if digest!=expected: raise ValueError(f'E14 original input changed: {sid}/{key}')
            s[key]=str(p)
        im=rgb(s['image_path'])
        if list(im.size)!=s['original_size']: raise ValueError(f'Image dimensions changed: {sid}')
        if hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()!=s['decoded_sha256']:
            raise ValueError(f'Decoded image changed: {sid}')
        gt=binary(s['gt_path'],(im.height,im.width))
        if s.get('ignore_path') or s.get('evaluation_roi_path'): raise ValueError('E16 does not use evaluation ROI/ignore masks')
        s['gt_water_pixels']=int(gt.sum());result.append(s)
    return sorted(result,key=lambda s:s['sample_id'])

def load_baseline(root,cfg):
    root=Path(root).resolve();meta=read(root/'run_metadata.json');bc=read(root/'config_used.json')
    if (meta.get('experiment_id')!='P1_E14_FIXED_FLOOD_VALIDATION' or meta.get('run_status')!='completed'
        or meta.get('completed_images')!=1075 or meta.get('saved_mask_records')!=8600):
        raise ValueError('Completed E14 baseline with 1075 images / 8600 masks required')
    for key in MODEL_KEYS:
        if bc.get(key)!=cfg[key]: raise ValueError(f'E14 model setting differs: {key}')
    if bc.get('confidence_threshold')!=.3: raise ValueError('E14 confidence threshold differs')
    if canonical_sha(bc)!=meta['identity']['config_sha256']: raise ValueError('E14 configuration hash changed')
    for name,digest in SHARED_CODE.items():
        if meta['identity']['scripts_sha256'].get(name)!=digest: raise ValueError(f'E14 adapter/runtime identity differs: {name}')
    raw=read(root/'samples_used.json');raw_samples=raw['samples'] if isinstance(raw,dict) else raw
    source_inputs_sha=canonical_sha(input_identity(raw_samples))
    if source_inputs_sha!=meta['identity']['inputs_sha256']:raise ValueError('E14 input manifest identity changed')
    samples=_load_deep_samples(root,raw)
    rr=read(root/'records.json');index={(r['sample_id'],r['method']):r for r in rr}
    if len(index)!=8600 or len(rr)!=8600: raise ValueError('E14 records are incomplete or duplicated')
    evidence=[]
    for s in samples:
        sid=s['sample_id'];shape=tuple(reversed(s['original_size']));ck=read(root/f'checkpoints/{sid}.json')
        if ck.get('sample_id')!=sid or ck.get('complete') is not True: raise ValueError(f'Uncommitted E14 sample: {sid}')
        ci={r['method']:r for r in ck['records']}
        if set(ci)!=E14_ALL_METHODS or len(ck['records'])!=8: raise ValueError(f'Incomplete E14 methods: {sid}')
        paths={};hashes={};masks={}
        for method in E14_METHODS:
            r=index[(sid,method)]
            if r!=ci[method] or r.get('status')!='ok' or r.get('dataset_id')!=DEEP:
                raise ValueError(f'E14 checkpoint record differs: {sid}/{method}')
            rel=r['mask_path'];p=within(root,rel);digest=ck['file_sha256'].get(rel)
            if not digest or sha256_file(p)!=digest: raise ValueError(f'E14 mask hash changed: {sid}/{method}')
            a=binary(p,shape)
            if int(a.sum())!=r['predicted_pixels']: raise ValueError(f'E14 mask pixels changed: {sid}/{method}')
            paths[method]=str(p);hashes[method]=digest;masks[method]=a
        if not np.array_equal(masks['water_T']|masks['flood_water_T'],masks['Text_OR']): raise ValueError('E14 text OR is inconsistent')
        if np.any(masks['Text_OR']&~masks['Union_OR']): raise ValueError('E14 full union lost text pixels')
        if not masks['Text_OR'].any() and masks['Union_OR'].any(): raise ValueError('Unexpected E14 empty-text nonempty-union branch')
        evidence.append(dict(sample_id=sid,text_empty=not bool(masks['Text_OR'].any()),
                             paths=paths,hashes=hashes,union_pixels=int(masks['Union_OR'].sum())))
    if sum(x['text_empty'] for x in evidence)!=26: raise ValueError('Expected exactly26 originally empty Deepflood predictions')
    identity=dict(baseline_dir=str(root),config_sha256=canonical_sha(bc),
        samples_manifest_sha256=sha256_file(root/'samples_used.json'),records_sha256=sha256_file(root/'records.json'),
        inputs_sha256=canonical_sha(input_identity(samples)),source_inputs_sha256=source_inputs_sha,
        cached_masks_sha256=canonical_sha(evidence))
    return samples,evidence,identity

def load_e15_cache(root,cfg,samples,evidence,baseline_identity):
    root=Path(root).resolve();meta=read(root/'run_metadata.json');ec=read(root/'config_used.json')
    if meta.get('experiment_id')!='P1_E15_SEED_DIAGNOSTIC' or meta.get('run_status')!='completed' or meta.get('saved_prediction_masks')!=305:
        raise ValueError('Completed 305-prediction E15 run required for the 52-mask cache')
    for key in MODEL_KEYS:
        if ec.get(key)!=cfg[key]: raise ValueError(f'E15 model setting differs: {key}')
    if canonical_sha(ec)!=meta['identity']['config_sha256']: raise ValueError('E15 config hash changed')
    for name,digest in SHARED_CODE.items():
        if meta['identity']['scripts_sha256'].get(name)!=digest: raise ValueError('E15 model adapter/runtime changed')
    if meta['identity']['baseline']['config_sha256']!=baseline_identity['config_sha256']:
        raise ValueError('E15 used a different E14 configuration')
    if meta['identity']['baseline']['inputs_sha256']!=baseline_identity['source_inputs_sha256']:
        raise ValueError('E15 used a different E14 input manifest')
    existing={s['sample_id']:s for s in read(root/'samples_used.json')['samples']}
    rr=read(root/'records.json');ri={(r['sample_id'],r['variant_id']):r for r in rr}
    if len(rr)!=305 or len(ri)!=305: raise ValueError('E15 records incomplete/duplicate')
    empty={e['sample_id'] for e in evidence if e['text_empty']};cache=[]
    for s in samples:
        sid=s['sample_id']
        if sid not in empty: continue
        source=existing[sid]
        for key in ['dataset_id','image_sha256','gt_sha256','decoded_sha256','original_size']:
            if source[key]!=s[key]: raise ValueError(f'E15 input differs: {sid}/{key}')
        for v in LOW_VARIANTS:
            vid=v['id'];r=ri[(sid,vid)];ck=read(root/f'checkpoints/{vid}/{sid}.json')
            if ck.get('complete') is not True or ck.get('sample_id')!=sid or ck.get('variant_id')!=vid or ck['record']!=r:
                raise ValueError(f'Invalid E15 checkpoint: {sid}/{vid}')
            if any(r.get(k)!=value for k,value in {'dataset_id':DEEP,'prompt':v['prompt'],
                'confidence_threshold':.1,'pixel_threshold':.5,'status':'ok','output_kind':'real_text_prediction',
                'stage2_model_executed':False,'original_size':s['original_size']}.items()):
                raise ValueError(f'Incompatible E15 prediction: {sid}/{vid}')
            if r['mask_path'] not in ck['file_sha256']: raise ValueError('Unhashed E15 mask')
            for rel,digest in ck['file_sha256'].items():
                if sha256_file(within(root,rel))!=digest: raise ValueError(f'E15 cache hash changed: {rel}')
            mask=binary(within(root,r['mask_path']),tuple(reversed(s['original_size'])))
            if int(mask.sum())!=r['predicted_pixels']: raise ValueError('E15 pixel count changed')
            cache.append(dict(sample_id=sid,variant_id=vid,record=r,mask_source=str(within(root,r['mask_path'])),
                mask_sha256=ck['file_sha256'][r['mask_path']],checkpoint_sha256=sha256_file(root/f'checkpoints/{vid}/{sid}.json')))
    if len(cache)!=52: raise ValueError('Expected 26x2 validated low-threshold E15 predictions')
    identity=dict(cache_dir=str(root),config_sha256=canonical_sha(ec),selected_cache_sha256=canonical_sha(cache))
    return cache,identity
