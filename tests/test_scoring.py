"""No numerical experiment runs unless CHECK_CUDA_ANALYSIS is explicitly enabled."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'direct'))


@unittest.skipUnless(os.environ.get('CHECK_LOCAL_INPUTS')=='1','local trainer packages needed')
class EvaluationGates(unittest.TestCase):
    def test_primary_requires_full_cohort(self):
        from analyze import paths, require_complete, SEEDS
        with tempfile.TemporaryDirectory() as tmp:
            files=paths('test',5,SEEDS,Path(tmp))
            self.assertEqual(len(files),30)
            self.assertTrue(all(p.name.endswith('-10000640.test.json') for p in files.values()))
            # No valid records in this directory. Check existence without parsing.
            for f in list(files.values())[:-1]:
                f.write_text('must not parse')
            with self.assertRaisesRegex(SystemExit,'1 missing'):
                require_complete(files)
            with self.assertRaises(ValueError):
                paths('test',5,[17])
            with self.assertRaises(ValueError):
                paths('test',0,SEEDS)

    def test_whitespace_and_partial_bytes(self):
        from corpus import aligned
        from types import SimpleNamespace
        # The two decoders consume the space and the first character at different steps.
        a=SimpleNamespace(tokens=['▁a','▁','é','x'])
        b=SimpleNamespace(tokens=['a','▁','<0xC3>','<0xA9>','x'])
        self.assertEqual(aligned('a éx',a,b,None,None),[(1,1,1),(3,4,1)])
        b=SimpleNamespace(tokens=['a','▁éx'])
        self.assertEqual(aligned('a éx',a,b,None,None),[(1,1,1),(3,1,0)])


@unittest.skipUnless(os.environ.get('CHECK_CUDA_ANALYSIS')=='1','exclusive local CUDA required')
class CudaAnalysis(unittest.TestCase):
    def test_constant_advantage(self):
        from analyze import lock, paired, t, D
        with lock():
            x=t.full((3,10,10,6),30,device=D)
            x[:,1]+=1
            _,bounds=paired(x,draws=256)
            self.assertAlmostEqual(bounds[0][0],100/127)
            self.assertAlmostEqual(bounds[0][1],100/127)
            self.assertEqual(bounds[1],[0,0])
