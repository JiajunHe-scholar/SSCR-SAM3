import importlib.util,json,pathlib,sys,tempfile,unittest
import numpy as np
from PIL import Image
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_e19 as e19
from abcd_geometry import extract_component_boxes

class E19CpuTests(unittest.TestCase):
    def test_method_count(self):
        self.assertEqual(e19.methods('meta'),['Meta_water_c050_default'])
        self.assertEqual(len(e19.methods('boxes')),13)
        self.assertEqual(len(set(e19.methods('boxes'))),13)
    def test_empty_component_does_not_make_fake_box(self):
        d=extract_component_boxes(np.zeros((224,224),dtype=bool),min_area_px=64,max_boxes=3,padding_fraction=.10)
        self.assertEqual(d['boxes'],[])
    def test_padding_and_topk(self):
        mask=np.zeros((224,224),bool);mask[5:30,10:35]=1;mask[75:85,90:100]=1
        d=extract_component_boxes(mask,min_area_px=64,max_boxes=1,padding_fraction=0)
        self.assertEqual(len(d['boxes']),1);self.assertEqual(d['boxes'][0]['xyxy'],[10,5,35,30])
        p=extract_component_boxes(mask,min_area_px=64,max_boxes=1,padding_fraction=.1)
        self.assertEqual(p['boxes'][0]['xyxy'],[7,2,38,33])
        both=extract_component_boxes(mask,min_area_px=64,max_boxes=3,padding_fraction=0)
        self.assertEqual(len(both['boxes']),2)
    def test_accuracy(self):
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'gt.png'
            a=np.zeros((4,4),dtype=np.uint8);a[0:2,0:2]=1;Image.fromarray(a).save(path)
            s={'gt':path,'encoding':'zero_one','gt_water_value':1}
            pred=np.zeros((4,4),bool);pred[0:2,0:2]=1
            m=e19.metrics(pred,s)
            self.assertEqual(m['tp'],4);self.assertEqual(m['fp'],0);self.assertEqual(m['iou'],1)
            pred[2,2]=1;m=e19.metrics(pred,s);self.assertEqual(m['fp'],1);self.assertEqual(m['iou'],.8)
    def test_fixed48_is_stable(self):
        ids=json.loads((ROOT/'configs/fixed48.json').read_text())['selected']
        self.assertEqual(len(ids),48)
        self.assertEqual(len({x['sample_id'] for x in ids}),48)
    def test_result_identity_prevents_mixing(self):
        with tempfile.TemporaryDirectory() as d:
            d=pathlib.Path(d);x={'a':1};e19.check_run(d,x);e19.check_run(d,x)
            with self.assertRaises(ValueError):e19.check_run(d,{'a':2})
    def test_no_fake_gt_when_none(self):
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/'gt.png';Image.fromarray(np.zeros((3,3),dtype=np.uint8)).save(path)
            s={'gt':path,'encoding':'zero_one','gt_water_value':1}
            self.assertIsNone(e19.metrics(np.zeros((3,3),bool),s)['iou'])
    def test_meta_default_constructor_does_not_pass_confidence(self):
        import ast
        tree=ast.parse((ROOT/'scripts/run_e19.py').read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='Processor']
        self.assertEqual(len(calls),2)
        self.assertTrue(any(all(k.arg!='confidence_threshold' for k in c.keywords) for c in calls))
        self.assertTrue(any(any(k.arg=='confidence_threshold' for k in c.keywords) for c in calls))

if __name__=='__main__':unittest.main()
