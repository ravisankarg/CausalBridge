"""Explicit local metadata integration tests, never train a model here."""
import os,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'direct'))

@unittest.skipUnless(os.getenv('CHECK_LOCAL_INPUTS')=='1','requires local input files')
class Local(unittest.TestCase):
    def test_alignment(self):
        from corpus import tok, SOURCE, ROOT, orjson, read
        s,t=tok()
        data=orjson.loads((ROOT/'dev.json').read_bytes())
        with SOURCE.open('rb') as f:
            for lang,records in data.items():
                for rec in records[:5]:
                    a,b,p,x,l,_=read(f,rec,s,t)
                    self.assertEqual(l,lang)
                    self.assertEqual(len(a),129)
                    self.assertGreaterEqual(sum(exact for i,j,exact in p),32)
                    for i,j,exact in p:
                        u=s.decode(a[1:i+1],skip_special_tokens=False)
                        v=t.decode(b[1:j+1],skip_special_tokens=False)
                        self.assertTrue(x.startswith(u) and u.startswith(v))
                        self.assertEqual(u==v,bool(exact))
    def test_plans(self):
        from run import batch_list, SEEDS
        orders=[]
        for seed in SEEDS:
            schedule,sha=batch_list(79,seed)
            self.assertEqual(len(schedule),790)
            self.assertEqual(schedule,batch_list(79,seed)[0])
            self.assertTrue(all(x!=y for x,y in schedule))
            self.assertEqual(sorted(x for x,_ in schedule),sorted(y for _,y in schedule))
            orders.append([x[1] for x,_ in schedule])
        self.assertNotEqual(orders[0],orders[1])
        self.assertEqual(sorted(orders[0]),sorted(orders[2]))
    def test_disjoint(self):
        from corpus import ROOT, SIZES, orjson
        seen=set()
        for name,n in [('dev',48),('test',1024)]+[(str(x),x-y) for x,y in zip(SIZES,[0]+SIZES)]:
            obj=orjson.loads((ROOT/(name+'.json')).read_bytes())
            self.assertEqual(len(obj),10)
            ids=[key for records in obj.values() for _,key in records]
            self.assertEqual(len(set(ids)),10*n)
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
if __name__=='__main__':unittest.main()
