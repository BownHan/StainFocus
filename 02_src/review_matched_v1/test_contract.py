import json
from pathlib import Path
import numpy as np
from review_metrics import counts

def test_empty_convention():
    empty=np.zeros((8,8),bool); full=np.ones_like(empty)
    assert counts(empty,empty)['dice']==1
    assert counts(empty,full)['dice']==0
    assert counts(full,empty)['dice']==0
    assert counts(full,full)['dice']==1
    assert counts(empty,full)['lesion_positive']

def test_fixed_protocol():
    p=json.loads(Path(__file__).with_name('protocol.json').read_text())
    assert p['fits']==len(p['tasks'])*len(p['variants'])*len(p['folds'])*len(p['seeds'])==60
    assert p['epochs']==45 and p['patience']==8
    assert 'no base-output auxiliary' in p['segmentation']['loss']

if __name__=='__main__':
    test_empty_convention(); test_fixed_protocol(); print('CONTRACTS_PASSED')
