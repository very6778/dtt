#!/usr/bin/env python3
from __future__ import annotations

import torch
import torch.nn as nn

from dtt_ane_rewrite.bandsequence_ane import BandSequenceANEConvModule


class ConvBNReLU(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1):
        super().__init__()
        p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TFCResANE(nn.Module):
    """
    Conv-only residual TFC block.
    Replaces TFC_TDF + recurrent/linear-heavy paths with ANE-friendly ops.
    """

    def __init__(self, c_in: int, c_out: int, depth: int = 3, k: int = 3):
        super().__init__()
        layers = []
        for i in range(depth):
            layers.append(ConvBNReLU(c_in if i == 0 else c_out, c_out, k=k, s=1))
        self.body = nn.Sequential(*layers)
        self.short = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.short(x)


class DTTNetANECore(nn.Module):
    """
    ANE-targeted spectrogram core.
    Input/Output:
      x: (B, 4, F, T)  ->  y: (B, 4, F, T)
    Notes:
    - STFT/iSTFT intentionally outside this model for %100 ANE core placement.
    - LSTM/Linear paths intentionally removed.
    """

    def __init__(
        self,
        dim_c_in: int = 4,
        dim_c_out: int = 4,
        num_blocks: int = 5,
        base_channels: int = 32,
        depth_per_block: int = 3,
        kernel_size: int = 3,
    ):
        super().__init__()
        if num_blocks % 2 != 1:
            raise ValueError("num_blocks must be odd, e.g. 5")
        self.n = num_blocks // 2
        g = base_channels
        scale = (2, 2)

        self.first_conv = nn.Sequential(
            nn.Conv2d(dim_c_in, g, kernel_size=1, bias=False),
            nn.BatchNorm2d(g),
            nn.ReLU(),
        )

        c = g
        self.encoding_blocks = nn.ModuleList()
        self.ds = nn.ModuleList()
        for _ in range(self.n):
            self.encoding_blocks.append(TFCResANE(c, c, depth=depth_per_block, k=kernel_size))
            self.ds.append(
                nn.Sequential(
                    nn.Conv2d(c, c + g, kernel_size=scale, stride=scale, bias=False),
                    nn.BatchNorm2d(c + g),
                    nn.ReLU(),
                )
            )
            c += g

        self.bottleneck_block1 = TFCResANE(c, c, depth=depth_per_block, k=kernel_size)
        # Keeps dual-path sequence idea (across time + across subbands) without LSTM/Linear.
        self.bottleneck_block2 = BandSequenceANEConvModule(
            input_dim_size=c,
            n_heads=2,
            num_layers=4,
            k_kernel=3,
            t_kernel=5,
        )

        self.us = nn.ModuleList()
        self.decoding_blocks = nn.ModuleList()
        for _ in range(self.n):
            self.us.append(
                nn.Sequential(
                    nn.ConvTranspose2d(c, c - g, kernel_size=scale, stride=scale, bias=False),
                    nn.BatchNorm2d(c - g),
                    nn.ReLU(),
                )
            )
            c -= g
            self.decoding_blocks.append(TFCResANE(c, c, depth=depth_per_block, k=kernel_size))

        self.final_conv = nn.Conv2d(c, dim_c_out, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keep original DTT orientation switch for compatibility with known shape flow.
        x = self.first_conv(x)         # (B, 32, F, T)
        x = x.transpose(-1, -2)        # (B, 32, T, F)

        skips = []
        for i in range(self.n):
            x = self.encoding_blocks[i](x)
            skips.append(x)
            x = self.ds[i](x)

        x = self.bottleneck_block1(x)
        x = self.bottleneck_block2(x)

        for i in range(self.n):
            x = self.us[i](x)
            x = x * skips[-i - 1]
            x = self.decoding_blocks[i](x)

        x = x.transpose(-1, -2)        # back to (B, C, F, T)
        x = self.final_conv(x)
        return x


if __name__ == "__main__":
    m = DTTNetANECore().eval()
    inp = torch.zeros((1, 4, 2048, 256), dtype=torch.float32)
    with torch.no_grad():
        out = m(inp)
    print("in:", tuple(inp.shape), "out:", tuple(out.shape))
