import unittest,tempfile
from pathlib import Path
from common import option_score,ensemble,save,valid_complete,prediction_filename
class TestReference(unittest.TestCase):
    def test_identifier_paths(self):
        a=prediction_filename("CIN1/person/image")
        self.assertNotIn("/",a)
        self.assertEqual(a,prediction_filename("CIN1/person/image"))
        self.assertNotEqual(a,prediction_filename("CIN2/person/image"))
    def test_counterbalance(self):
        # Same semantic preference encoded under reversed option labels.
        self.assertAlmostEqual(option_score(1,3,'B'),option_score(3,1,'A'))
        self.assertAlmostEqual(ensemble([option_score(1,3,'B'),option_score(3,1,'A')]),0.8807970779778823)
    def test_extreme(self):
        self.assertEqual(option_score(-10000,10000,'B'),1)
        self.assertEqual(option_score(10000,-10000,'B'),0)
    def test_reject_missing_or_invalid(self):
        with self.assertRaises(ValueError):ensemble([.4])
        with self.assertRaises(ValueError):option_score(float('nan'),0,'A')
    def test_completion_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'complete.json'
            self.assertFalse(valid_complete(p,90));save(p,{'fits':75})
            self.assertFalse(valid_complete(p,90));save(p,{'fits':90})
            self.assertTrue(valid_complete(p,90))
if __name__=='__main__':unittest.main()
