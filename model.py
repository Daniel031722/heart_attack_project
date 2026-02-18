import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.c1 = DoubleConv(3, 64)
        self.p1 = nn.MaxPool2d(2)

        self.c2 = DoubleConv(64, 128)
        self.p2 = nn.MaxPool2d(2)

        self.c3 = DoubleConv(128, 256)

        self.u1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.c4 = DoubleConv(256, 128)

        self.u2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.c5 = DoubleConv(128, 64)

        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        c1 = self.c1(x)
        c2 = self.c2(self.p1(c1))
        c3 = self.c3(self.p2(c2))

        x = self.u1(c3)
        x = torch.cat([x, c2], dim=1)
        x = self.c4(x)

        x = self.u2(x)
        x = torch.cat([x, c1], dim=1)
        x = self.c5(x)

        return self.out(x)
