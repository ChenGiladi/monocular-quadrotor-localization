"""Check the aggregation unit, strict threshold, timing and failure paths."""
import sys
from pathlib import Path
import tempfile
import unittest
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import benchmark as b


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_scores = {v["method"]: v for v in b.calculate("test",b.REF)}
        cls.replica = {v["method"]: v for v in b.calculate("replica",b.REF)}

    def test_denominators(self):
        r=self.test_scores["support"]
        self.assertEqual((r["scenes"],r["observed"],r["frames"],r["detected"]),(128,125,3677,2988))
        self.assertEqual(len(self.test_scores),15)
        self.assertAlmostEqual(r["mean_cm"],4.69,places=2)
        self.assertAlmostEqual(self.test_scores["depth"]["mean_over_support"],5.69,places=2)
        self.assertAlmostEqual(self.test_scores["shadow_tree"]["mean_over_support"],2.45,places=2)

    def test_followup(self):
        self.assertEqual(self.replica["support"]["detected"],3897)
        self.assertEqual([self.replica[k]["above_44cm"] for k in ("support","depth","shadow_height")],[14,498,54])

    def test_timing_sessions(self):
        rows=list(b.timing())
        self.assertEqual(len(rows),8)
        self.assertEqual({r["session"] for r in rows},{"A","B"})
        self.assertTrue(all(r["images"]==125 for r in rows))

    def test_malformed_rows_rejected(self):
        rows=b.read(b.REF/"dev_rows.json")
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)
            (folder/"dev_all.json").write_bytes((b.REF/"dev_all.json").read_bytes())
            for case in ("missing","duplicate","nan","wrong_error"):
                with self.subTest(case=case):
                    test=json.loads(json.dumps(rows))
                    if case=="missing": test.pop()
                    if case=="duplicate": test[-1]=test[0]
                    if case=="nan": test[0]["xyz"]["support"][0]=float("nan")
                    if case=="wrong_error": test[0]["errors"]["support"]+=0.1
                    (folder/"dev_rows.json").write_text(json.dumps(test))
                    with self.assertRaises(ValueError):
                        b.calculate("dev",folder)


if __name__=="__main__":
    unittest.main()
