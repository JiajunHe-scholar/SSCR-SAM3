"""CPU software fixtures only. No reported model-performance data are produced."""
from pathlib import Path
import contextlib
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts';sys.path.insert(0,str(SCRIPTS))
import run_e15_diagnostic as e

class Processor:
    seen=[];calls=0;fail_at=None
    def __init__(self,*a,**k):self.threshold=k['confidence_threshold']
    def set_image(self,image):
        state={'image':image.copy(),'fresh':True};self.seen.append(state);return state
    def set_confidence_threshold(self,value):self.threshold=value
    def set_text_prompt(self,*,prompt,state):
        assert state['fresh'] is True and 'prompt' not in state
        state['fresh']=False;state['prompt']=prompt
        Processor.calls+=1
        if Processor.fail_at==Processor.calls:raise RuntimeError('synthetic text forward interruption')
        shape=(state['image'].height,state['image'].width);mask=np.zeros(shape,bool)
        if prompt=='water' and self.threshold==.1:mask[1:5,1:5]=True
        elif prompt=='flood water':mask[2:6,2:6]=True
        elif prompt=='puddle':mask[1:4,1:4]=True
        elif prompt=='standing water':mask[3:6,3:6]=True
        else:mask[0:6,0:6]=True
        state['mask']=mask;return state


def runtime(project,cfg):
    torch=types.SimpleNamespace(manual_seed=lambda x:None,bfloat16='bf16',
        inference_mode=contextlib.nullcontext,autocast=lambda *a,**k:contextlib.nullcontext(),
        cuda=types.SimpleNamespace(synchronize=lambda:None),
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                                      cudnn=types.SimpleNamespace(allow_tf32=False,benchmark=False)))
    model=types.SimpleNamespace(eval=lambda:None)
    return torch,lambda **k:model,Processor,Path('fake_checkpoint'),{'software_fixture':True}

def snapshot(output,torch,shape):return output['mask'].copy(),{'num_instances':1,'software_fixture':True}

class E15Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.baseline=cls.root/'e14';cls.baseline.mkdir()
        cls.cfg=e.read(e.BUNDLE/'configs/experiment.json');bc=dict(cls.cfg,confidence_threshold=.3)
        samples=[];records=[]
        for ds,n,prefix in [(e.DEEP,1040,'deepflood'),(e.WEB,35,'webcoos')]:
            for k in range(1,n+1):
                sid=f'{prefix}_{k:04d}';im=np.zeros((8,8,3),np.uint8);im[:,:,0]=k%256;im[:,:,1]=k//256
                ip=cls.baseline/'inputs'/f'{sid}.png';ip.parent.mkdir(exist_ok=True);Image.fromarray(im).save(ip)
                gt=np.zeros((8,8),bool);gt[1:5,1:5]=True;gp=f'gt/{sid}.png';e.save_mask(cls.baseline,gp,gt)
                samples.append(dict(sample_id=sid,dataset_id=ds,image_path=str(ip),gt_path=str(cls.baseline/gp),original_size=[8,8],
                    image_sha256=e.sha256_file(ip),gt_sha256=e.sha256_file(cls.baseline/gp),decoded_sha256=hashlib.sha256(str((8,8)).encode()+im.tobytes()).hexdigest()))
                empty=(ds==e.DEEP and k<=26) or (ds==e.WEB and k<=11);pred=np.zeros((8,8),bool) if empty else gt.copy()
                ck=[];hashes={}
                for m in sorted(e.E14_METHODS):
                    relative=f'masks_original/{m}/{sid}.png';e.save_mask(cls.baseline,relative,pred)
                    r=dict(sample_id=sid,dataset_id=ds,method=m,status='ok',mask_path=relative,predicted_pixels=int(pred.sum()))
                    records.append(r);ck.append(r);hashes[relative]=e.sha256_file(cls.baseline/relative)
                e.dump(cls.baseline/f'checkpoints/{sid}.json',dict(sample_id=sid,complete=True,records=ck,file_sha256=hashes))
        e.dump(cls.baseline/'samples_used.json',dict(samples=samples));e.dump(cls.baseline/'records.json',records)
        e.dump(cls.baseline/'config_used.json',bc)
        e.dump(cls.baseline/'run_metadata.json',dict(experiment_id='P1_E14_FIXED_FLOOD_VALIDATION',run_status='completed',completed_images=1075,saved_mask_records=8600,identity={'config_sha256':e.canonical_sha(bc)}))
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def setUp(self):Processor.seen=[];Processor.calls=0;Processor.fail_at=None
    def argv(self,out,*extra):return ['--baseline',str(self.baseline),'--output',str(out),*extra]
    def mocked(self):return contextlib.ExitStack()
    def run_fake(self,out,*extra):
        with patch.object(e,'validate_runtime',runtime),patch.object(e,'snapshot_output',snapshot):
            with contextlib.redirect_stdout(__import__('io').StringIO()),contextlib.redirect_stderr(__import__('io').StringIO()):return e.main(self.argv(out,*extra))
    def test_selection_integrity_and_GT_independence(self):
        samples,ev,selected,ident=e.load_baseline(self.baseline,self.cfg)
        self.assertEqual(len(selected),61);self.assertEqual(sum(s.startswith('deepflood') for s in selected),26)
        # No GT metric enters the criterion; only dataset and cached Text_OR emptiness.
        self.assertEqual(set(selected),{r['sample_id'] for r in ev if r['dataset_id']==e.WEB or r['text_empty']})
        self.assertEqual(len(ident['cached_mask_identity']),64)
    def test_full_run_protocol_isolation_and_evaluate_only(self):
        out=self.root/'complete';self.assertEqual(self.run_fake(out),0)
        self.assertEqual(Processor.calls,305);self.assertEqual(len(Processor.seen),305)
        self.assertEqual(len({id(s) for s in Processor.seen}),305)
        meta=e.read(out/'run_metadata.json');self.assertEqual(meta['text_forward_calls'],305);self.assertEqual(meta['image_encode_calls'],305)
        scores=e.read(out/'metrics_summary.json')['scopes'];self.assertEqual(scores['Deepflood_full1040']['water_c010__empty_fallback']['images'],1040)
        self.assertEqual(scores['Deepflood_empty26_diagnostic']['water_c010__standalone']['images'],26)
        self.assertEqual(scores['WebCOOS_full35']['water_c010__standalone']['images'],35)
        rows=e.read(out/'metrics_per_image.json')
        untouched=[r for r in rows if r['scope']=='Deepflood_full1040' and r['method']=='water_c010__empty_fallback' and r['prediction_source']=='cached_E14_unchanged']
        self.assertEqual(len(untouched),1014)
        byid={r['sample_id']:r for r in rows if r['scope']=='Deepflood_full1040' and r['method']=='E14_Union_OR'}
        self.assertTrue(all(r['iou']==byid[r['sample_id']]['iou'] for r in untouched))
        with patch.object(e,'validate_runtime',side_effect=AssertionError('Must not load GPU')):
            with contextlib.redirect_stdout(__import__('io').StringIO()):self.assertEqual(e.main(self.argv(out,'--evaluate-only')),0)
    def test_failure_resume_counters_and_tamper_rejection(self):
        out=self.root/'resume';Processor.fail_at=3;self.assertEqual(self.run_fake(out),2)
        first=e.read(out/'run_metadata.json');self.assertEqual(first['text_forward_calls'],2);self.assertEqual(first['text_forward_attempts'],3)
        self.assertEqual(first['saved_prediction_masks'],2)
        firstmask=out/'predictions/water_c010/deepflood_0001.png';digest=e.sha256_file(firstmask)
        Processor.fail_at=None;self.assertEqual(self.run_fake(out,'--resume'),0)
        meta=e.read(out/'run_metadata.json');self.assertEqual(meta['text_forward_calls'],305);self.assertEqual(meta['text_forward_attempts'],306)
        self.assertEqual(meta['image_encode_calls'],306);self.assertEqual(meta['run_status'],'completed');self.assertNotIn('error',meta)
        self.assertTrue(meta['recovered_errors']);self.assertEqual(e.sha256_file(firstmask),digest)
        saved_mask=firstmask.read_bytes();firstmask.write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError,'Committed E15 file changed'):self.run_fake(out,'--resume')
        firstmask.write_bytes(saved_mask)
        (out/'samples_used.json').write_text('{"samples": []}')
        with self.assertRaisesRegex(ValueError,'Saved input changed: samples_used.json'):self.run_fake(out,'--resume')
    def test_cached_baseline_tamper_rejected(self):
        p=self.baseline/'masks_original/Union_OR/deepflood_1040.png';old=p.read_bytes()
        try:
            p.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'Baseline cached mask changed'):e.load_baseline(self.baseline,self.cfg)
        finally:p.write_bytes(old)

if __name__=='__main__':unittest.main()
