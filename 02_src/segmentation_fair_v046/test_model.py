import torch
from torch import nn

from model import MultiScaleStainSegmenter


class TinyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.ReLU())
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.layer2 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU())
        self.layer3 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU())
        self.layer4 = nn.Sequential(nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.ReLU())
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 1), nn.ReLU())
        self.decode = nn.ModuleList([block(768,256), block(384,128),
                                     block(192,64), block(128,32)])
        self.full = nn.Sequential(nn.Conv2d(32,16,1), nn.ReLU())
        self.output = nn.Conv2d(16,1,1)

    def forward(self, x):
        size = x.shape[-2:]
        stem = self.stem(x)
        a = self.layer1(self.pool(stem))
        b, c, d = self.layer2(a), None, None
        c = self.layer3(b)
        d = self.layer4(c)
        x = d
        for block, skip in zip(self.decode, (c,b,a,stem)):
            x = block(torch.cat([torch.nn.functional.interpolate(
                x, size=skip.shape[-2:], mode='bilinear', align_corners=False), skip], 1))
        return self.output(self.full(torch.nn.functional.interpolate(
            x, size=size, mode='bilinear', align_corners=False)))


def test_unpaired_is_exact_core_and_paired_shapes():
    torch.manual_seed(3)
    model = MultiScaleStainSegmenter(TinyCore()).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        base = model.core(x)
        unpaired = model(x, enabled=True, companion_images=x.flip(0),
                         has_companion=torch.zeros(2, dtype=torch.bool))['mask_logits']
        paired = model(x, enabled=True, companion_images=x.flip(0),
                       has_companion=torch.ones(2, dtype=torch.bool))['mask_logits']
    assert unpaired.shape == paired.shape == (2, 1, 224, 224)
    assert torch.equal(base, unpaired)
    assert torch.isfinite(paired).all()
