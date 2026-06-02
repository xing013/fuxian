import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, down=True, use_norm=True):
        super().__init__()
        if down:
            conv = nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=not use_norm)
        else:
            conv = nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=not use_norm)
        layers = [conv]
        if use_norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True) if down else nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(ch, affine=True),
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    """DAGAN-compatible image-to-image generator.

    The original project calls generator(x)[3], so this module returns four
    progressively enhanced tensors. The last tensor is the final prediction.
    """

    def __init__(self, params=None):
        super().__init__()
        params = params or {}
        in_ch = int(params.get("in_ch", 3))
        out_ch = int(params.get("out_ch", 3))
        base = int(params.get("hidden_dim", 256)) // 4
        base = max(32, min(base, 64))

        self.enc1 = ConvBlock(in_ch, base, down=True, use_norm=False)
        self.enc2 = ConvBlock(base, base * 2, down=True)
        self.enc3 = ConvBlock(base * 2, base * 4, down=True)
        self.mid = nn.Sequential(
            ResidualBlock(base * 4),
            ResidualBlock(base * 4),
            ResidualBlock(base * 4),
        )
        self.dec3 = ConvBlock(base * 4, base * 2, down=False)
        self.dec2 = ConvBlock(base * 4, base, down=False)
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, out_ch, 3, 1, 1),
            nn.Sigmoid(),
        )
        self.side1 = nn.Sequential(nn.Conv2d(base * 2, out_ch, 3, 1, 1), nn.Sigmoid())
        self.side2 = nn.Sequential(nn.Conv2d(base, out_ch, 3, 1, 1), nn.Sigmoid())
        self.side3 = nn.Sequential(nn.Conv2d(base * 4, out_ch, 3, 1, 1), nn.Sigmoid())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        z = self.mid(e3)
        d3 = self.dec3(z)
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        out = self.dec1(torch.cat([d2, e1], dim=1))

        side_low = F.interpolate(self.side3(z), size=x.shape[-2:], mode="bilinear", align_corners=False)
        side_mid = F.interpolate(self.side1(d3), size=x.shape[-2:], mode="bilinear", align_corners=False)
        side_high = F.interpolate(self.side2(d2), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return side_low, side_mid, side_high, out
