import unittest
from ladg.sampling import build_batches

class SamplingTest(unittest.TestCase):
    def test_coverage_and_donor_groups(self):
        rows=[{"group_id":g,"annotation_status":s} for g,s in
              [("a","complete"),("a","complete"),("b","negative"),("c","complete"),
               ("d","none"),("e","partial"),("f","none"),("g","none"),("h","none")]]
        batches=build_batches(rows,4,42)
        self.assertEqual(sorted(i for b in batches for i in b),list(range(len(rows))))
        self.assertEqual(batches,build_batches(rows,4,42))
        pairable=sum(sum(rows[i]["annotation_status"] in ("complete","negative") for i in b)
                     for b in batches if len({rows[i]["group_id"] for i in b
                     if rows[i]["annotation_status"] in ("complete","negative")})>=2)
        self.assertEqual(pairable,4)
    def test_impossible_pairs(self):
        rows=[{"group_id":"a","annotation_status":"complete"} for _ in range(11)]
        for seed in range(42,47):
            batches=build_batches(rows,4,seed)
            self.assertEqual(sorted(i for b in batches for i in b),list(range(11)))
            self.assertTrue(all(0<len(b)<=4 for b in batches))
