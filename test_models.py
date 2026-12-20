"""Small CPU architecture tests. No patient data or network requests."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch
from torchvision import models

src = Path(__file__).resolve().parent / '02_src'
(src.parent/'05_runs').mkdir(exist_ok=True)
sys.path[:0] = [str(src / folder) for folder in ('segmentation_v042','review_matched_v1')]
from seg_data import StrongSegmenter
from v4_dual import StrongClassifier
from refine import Refine
from test_segmentation import test_masks, test_boot

def random_init(builder):
    return lambda **kwargs: builder(**{**kwargs, 'weights': None})

@torch.inference_mode()
def test_models():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    with patch.object(models,'resnet18',random_init(models.resnet18)), patch.object(models,'resnet34',random_init(models.resnet34)):
        cls = StrongClassifier().eval()
        seg = StrongSegmenter().eval()
    x = torch.rand(3,3,224,224)
    y = cls(x,torch.tensor([0,0,1]),2,enabled=True,highres=torch.rand(3,3,384,384),phases=torch.tensor([1,2,0]))
    assert y['probability'].shape == (2,) and y['heat_logits'].shape == (3,1,7,7)
    pred = seg(x,enabled=True,companion_images=x[[1,0,2]],has_companion=torch.tensor([True,True,False]))
    assert pred['mask_logits'].shape == (3,1,224,224)
    for channels in (2304,2048):
        result = Refine(channels).eval()(torch.rand(1,channels,32,32),torch.rand(1,3,64,64))
        assert result.shape == (1,1,224,224) and result.isfinite().all()

if __name__ == '__main__':
    test_models()
    test_masks()
    test_boot()
    print('Classifier, segmenter, both refinement heads and scoring passed.')
