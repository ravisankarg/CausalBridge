"""No GPU work, secrets, downloads, or corpus files needed for these contract tests."""
import ast
import csv
import hashlib
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def literal(file,key):
    nodes=ast.parse((ROOT/'direct'/file).read_text()).body
    return next(ast.literal_eval(s.value) for s in nodes if isinstance(s,ast.Assign)
                and any(isinstance(v,ast.Name) and v.id==key for v in s.targets))
class Contract(unittest.TestCase):
    def test_goals(self):
        goals=literal('corpus.py','GOALS')
        self.assertEqual(goals,[100000,500000,1000000,2500000,5000000,10000000,25000000,50000000])
        self.assertEqual(literal('corpus.py','WINDOW'),128)
        self.assertEqual([(g+1279)//1280 for g in goals],[79,391,782,1954,3907,7813,19532,39063])
    def test_design(self):
        self.assertEqual(literal('model.py','ARMS'),['ce','overlap','project','candidate','hidden','shared','reverse','dual','hybrid','shuffled'])
        self.assertEqual(literal('model.py','SEEDS'),[17,29,43])
        self.assertEqual(literal('model.py','K'),32)
    def test_prior_exclusions(self):
        excluded=(ROOT/'direct/previous.sha256').read_text().splitlines()
        self.assertEqual(len(excluded),2766)
        self.assertTrue(all(len(bytes.fromhex(row))==32 for row in excluded))
        self.assertEqual(excluded,sorted(set(excluded)))
    def test_prior_metrics(self):
        with (ROOT/'multi/metrics.csv').open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),240)
        for seed in ['17','29','43']:
            arms={r['arm'] for r in rows if r['seed']==seed}
            self.assertEqual(len(arms),13)
            for a in arms:
                total=sum(int(r['tokens']) for r in rows if r['seed']==seed and r['arm']==a)
                self.assertEqual(total,12038)
    def test_protocol_hashes(self):
        for entry in (ROOT/'evidence/protocol.sha256').read_text().splitlines():
            digest,path=entry.split()
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),digest,path)
if __name__=='__main__':unittest.main()
