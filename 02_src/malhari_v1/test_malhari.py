import unittest
from prepare import parse
class CaseIdentity(unittest.TestCase):
 def test_grade_namespaces(self):
  a=parse('Malhari Dataset/Malhari_Dataset_V1/colposcopic/CIN1/P (1)/1.jpg')
  b=parse('Malhari Dataset/Malhari_Dataset_V1/colposcopic/CIN2/P (1)/1.jpg')
  self.assertNotEqual(a[1],b[1]);self.assertEqual(a[1],'CIN1_P01')
 def test_invalid_member(self):
  with self.assertRaises(ValueError):parse('../../1.jpg')
if __name__=='__main__':unittest.main()
