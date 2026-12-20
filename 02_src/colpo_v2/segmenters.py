"""Independent U-Net, nested U-Net++, and VGG19-depth SegNet architectures."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout, count=2):
        layers = []
        for i in range(count):
            layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
        super().__init__(*layers)


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        channels = [base * 2**i for i in range(5)]
        self.encoder = nn.ModuleList([ConvBlock(3 if i == 0 else channels[i - 1], c) for i, c in enumerate(channels)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(channels[i], channels[i - 1], 2, 2) for i in range(4, 0, -1)])
        self.decoder = nn.ModuleList([ConvBlock(channels[i], channels[i - 1]) for i in range(4, 0, -1)])
        self.output = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.encoder):
            x = layer(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in range(4):
            x = self.decoder[i](torch.cat([self.up[i](x), skips[3 - i]], 1))
        return self.output(x)


class UNetPlusPlus(nn.Module):
    """Zhou et al. nested dense skip graph, final X(0,4) head, no deep supervision."""
    def __init__(self, base=32):
        super().__init__()
        self.nodes = nn.ModuleDict()
        self.channels = [base * 2**i for i in range(5)]
        for i in range(5):
            self.nodes[f'{i}_0'] = ConvBlock(3 if i == 0 else self.channels[i - 1], self.channels[i])
        for j in range(1, 5):
            for i in range(5 - j):
                self.nodes[f'{i}_{j}'] = ConvBlock(j * self.channels[i] + self.channels[i + 1], self.channels[i])
        self.output = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        nodes = {}
        for i in range(5):
            nodes[i, 0] = self.nodes[f'{i}_0'](x if i == 0 else F.max_pool2d(nodes[i - 1, 0], 2))
        for j in range(1, 5):
            for i in range(5 - j):
                up = F.interpolate(nodes[i + 1, j - 1], size=nodes[i, 0].shape[-2:], mode='bilinear', align_corners=False)
                nodes[i, j] = self.nodes[f'{i}_{j}'](torch.cat([nodes[i, k] for k in range(j)] + [up], 1))
        return self.output(nodes[0, 4])


class SegNetVGG19(nn.Module):
    """VGG19 encoder depth, max-pool index transfer and symmetric unpool decoder."""
    def __init__(self):
        super().__init__()
        channels = [64, 128, 256, 512, 512]
        counts = [2, 2, 4, 4, 4]
        self.encoder = nn.ModuleList([ConvBlock(3 if i == 0 else channels[i - 1], c, counts[i]) for i, c in enumerate(channels)])
        self.decoder = nn.ModuleList()
        for i in range(4, -1, -1):
            cin, cout = channels[i], channels[i - 1] if i else 64
            layers = []
            for j in range(counts[i]):
                out = cout if j == counts[i] - 1 else cin
                layers += [nn.Conv2d(cin, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
                cin = out
            self.decoder.append(nn.Sequential(*layers))
        self.output = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        sizes, indices = [], []
        for layer in self.encoder:
            x = layer(x)
            sizes.append(x.size())
            x, index = F.max_pool2d(x, 2, return_indices=True)
            indices.append(index)
        for j, layer in enumerate(self.decoder):
            i = 4 - j
            x = layer(F.max_unpool2d(x, indices[i], 2, output_size=sizes[i]))
        return self.output(x)


def build(name):
    return {'unet': UNet, 'unetpp': UNetPlusPlus, 'segnet_vgg19': SegNetVGG19, 'resnet34_unet_imagenet': ResNet34UNet}[name]()


class ResNet34UNet(nn.Module):
    """Independent single-image pretrained ResNet encoder with ordinary U-Net skips."""
    def __init__(self):
        super().__init__()
        encoder = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4
        self.decode = nn.ModuleList([ConvBlock(768, 256), ConvBlock(384, 128), ConvBlock(192, 64), ConvBlock(128, 32)])
        self.full = ConvBlock(32, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        size = x.shape[-2:]
        s = self.stem(x)
        a = self.layer1(self.pool(s))
        b = self.layer2(a)
        c = self.layer3(b)
        x = self.layer4(c)
        for block, skip in zip(self.decode, [c, b, a, s]):
            x = block(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False), skip], 1))
        return self.output(self.full(F.interpolate(x, size=size, mode='bilinear', align_corners=False)))
