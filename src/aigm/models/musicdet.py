"""MusicDET (`spec-nf`): a normalising flow over a log spectrogram, scored by its likelihood.

Ported from https://github.com/Chaolei98/MusicDET (`model.py: SpecNF`, `NF_model/`), keeping only
the parts `spec-nf` uses, with the settings `build_model` passes (K=2, L=1, R=5, global K=1).
Behaviour kept as upstream runs it, including what differs from its own description:
- the permutation between flow steps reverses the channels (`flow_permutation='permute'`);
  the invertible 1 x 1 convolution is defined upstream but not selected;
- ActNorm does not add its log-determinant to the objective;
- the SpecAugment module is constructed but never called;
- every convolution, including the flow's zero-initialised ones, gets Kaiming initialisation.
Added here: the model takes our 10 s clips and crops the 4 s (64,600 samples) upstream uses:
a random crop in training, `eval_windows` evenly spaced crops at evaluation (1 = the centre crop
of upstream's test script), with their mean NLL as the score. Each crop is scaled to RMS 1, as
upstream's loader does. `f_max_hz` keeps only the spectrogram bins up to that frequency (7000:
225 of 257 bins, a 32 x 56 x 100 flow input), so that the flow does not model the empty band
above our common low-pass; None keeps all bins, as upstream.

MIT License, Copyright (c) 2026 Chaolei Han. Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions: The above
copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED.
"""

from __future__ import annotations

import math

import torch
import torchaudio
from torch import nn

CROP = 64_600  # 4.04 s at 16 kHz -> 404 frames -> a 32 x 64 x 100 input to the flow
N_FFT, RATE = 512, 16_000
LOG_2PI = math.log(2 * math.pi)


def split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = x.size(1)
    return x[:, : c // 2], x[:, c // 2 :]


def cross(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[:, 0::2], x[:, 1::2]


def squeeze2d(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    x = x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * 4, h // 2, w // 2)


class ActNorm(nn.Module):
    """Per-channel affine map, initialised from the first training batch."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.register_buffer("inited", torch.tensor(0, dtype=torch.uint8))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.logs = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.inited:
            if not self.training:
                raise RuntimeError("ActNorm is not initialised; train the model first")
            with torch.no_grad():
                bias = -x.mean(dim=(0, 2, 3), keepdim=True)
                var = ((x + bias) ** 2).mean(dim=(0, 2, 3), keepdim=True)
                self.bias.copy_(bias)
                self.logs.copy_(torch.log(1.0 / (var.sqrt() + 1e-6)))
                self.inited.fill_(1)
        return (x + self.bias) * torch.exp(self.logs)


class Conv(nn.Module):
    """3 x 3 convolution followed by ActNorm (upstream `Conv2d`)."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv.weight.data.normal_(0.0, 0.05)
        self.actnorm = ActNorm(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.actnorm(self.conv(x))


class ConvZeros(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv.weight.data.zero_()
        self.conv.bias.data.zero_()
        self.logs = nn.Parameter(torch.zeros(cout, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) * torch.exp(self.logs * 3)


class FlowStep(nn.Module):
    """ActNorm, channel reversal, affine coupling. Returns z and the coupling's log-det."""

    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.actnorm = ActNorm(channels)
        self.register_buffer("reverse", torch.arange(channels - 1, -1, -1), persistent=False)
        self.block = nn.Sequential(
            Conv(channels // 2, hidden), nn.ReLU(), Conv(hidden, hidden), nn.ReLU(),
            ConvZeros(hidden, channels),
        )  # fmt: skip

    def forward(self, x: torch.Tensor, logdet: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.actnorm(x)[:, self.reverse]
        z1, z2 = split(z)
        shift, scale = cross(self.block(z1))
        scale = torch.sigmoid(scale + 2.0) + 1e-6
        z2 = (z2 + shift) * scale
        return torch.cat((z1, z2), dim=1), logdet + torch.log(scale).sum(dim=(1, 2, 3))


class MultiBandGlow(nn.Module):
    """Upstream `MultiBandGlowC` with L=1: per frequency band a squeeze and K flow steps, then
    `global_k` steps over the joined bands, and a Gaussian prior N(+R, I) for label 0 (real) or
    N(-R, I) for label 1 (generated). Returns the NLL in bits per input dimension."""

    def __init__(self, shape=(32, 64, 100), bands=2, hidden=256, k=2, global_k=1, radius=5.0):
        super().__init__()
        c, f, t = shape
        self.shape, self.bands, self.band_f = tuple(shape), bands, f // bands
        self.band_flows = nn.ModuleList(
            nn.ModuleList(FlowStep(c * 4, hidden) for _ in range(k)) for _ in range(bands)
        )
        self.global_flow = nn.ModuleList(FlowStep(c * 4 * bands, hidden) for _ in range(global_k))
        self.radius = radius

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        assert tuple(x.shape[1:]) == self.shape, f"input shape {tuple(x.shape[1:])}"
        logdet = x.new_zeros(x.shape[0])
        parts = []
        for i, steps in enumerate(self.band_flows):
            z = squeeze2d(x[:, :, i * self.band_f : (i + 1) * self.band_f])
            for step in steps:
                z, logdet = step(z, logdet)
            parts.append(z)
        z = torch.cat(parts, dim=1)
        for step in self.global_flow:
            z, logdet = step(z, logdet)
        mean = (1.0 - 2.0 * labels.to(z.dtype)).view(-1, 1, 1, 1) * self.radius  # +R real, -R gen
        log_p = (-0.5 * ((z - mean) ** 2 + LOG_2PI)).sum(dim=(1, 2, 3))
        return -(logdet + log_p) / (math.log(2.0) * math.prod(self.shape))


class MusicDET(nn.Module):
    """Waveform [batch, samples] at 16 kHz in, NLL per clip out (higher = less like real music).

    `forward(wave, labels)` is the training objective; `score(wave)` is the detection score, the
    NLL under the real prior. Labels select the prior: 0 real, 1 generated (class-conditional).
    """

    def __init__(self, k: int = 2, radius: float = 5.0, global_k: int = 1, hidden: int = 256,
                 eval_windows: int = 1, f_max_hz: float | None = None) -> None:  # fmt: skip
        super().__init__()
        self.spec = torchaudio.transforms.Spectrogram(n_fft=N_FFT, hop_length=160,
                                                      win_length=N_FFT, power=2)  # fmt: skip
        self.bins = N_FFT // 2 + 1 if f_max_hz is None else int(f_max_hz * N_FFT / RATE) + 1
        height = self.bins
        for _ in range(2):  # the two stride-2 convolutions, then the first row is dropped
            height = (height - 1) // 2 + 1
        height -= 1
        if height % 4:  # two bands, each squeezed by 2
            raise ValueError(f"f_max_hz={f_max_hz} gives a flow input height of {height}, "
                             "which is not divisible by 4")
        self.conv1 = nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.flow = MultiBandGlow((32, height, 100), 2, hidden, k, global_k, radius)
        for conv in self.modules():  # as upstream: every convolution, the flow's zero ones too
            if isinstance(conv, nn.Conv2d):
                nn.init.kaiming_normal_(conv.weight, a=0, mode="fan_out")
        self.eval_windows = eval_windows

    def _crops(self, wave: torch.Tensor) -> torch.Tensor:
        """[batch, samples] -> [batch, windows, CROP], RMS 1 per crop."""
        n = wave.shape[1]
        if n < CROP:
            pad = CROP - n
            wave = nn.functional.pad(wave, (pad // 2, pad - pad // 2))
            n = CROP
        if self.training:
            starts = torch.randint(0, n - CROP + 1, (wave.shape[0], 1), device=wave.device)
        else:
            count = self.eval_windows
            spaced = [(n - CROP) // 2] if count == 1 else \
                [round(i * (n - CROP) / (count - 1)) for i in range(count)]  # fmt: skip
            starts = torch.tensor(spaced, device=wave.device).expand(wave.shape[0], -1)
        index = starts.unsqueeze(-1) + torch.arange(CROP, device=wave.device)
        crops = torch.gather(wave.unsqueeze(1).expand(-1, starts.shape[1], -1), 2, index)
        return crops / torch.sqrt((crops**2).mean(dim=-1, keepdim=True) + 1e-8)

    def _nll(self, wave: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """[batch, CROP] -> NLL [batch]"""
        x = torch.log(self.spec(wave.float())[:, : self.bins] + 1e-10).unsqueeze(1)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = nn.functional.selu(self.bn2(self.conv2(x)))
        return self.flow(x[:, :, 1:, 1:], labels)

    def forward(self, wave: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        with torch.autocast(device_type=wave.device.type, enabled=False):
            crops = self._crops(wave.float())
            b, w, _ = crops.shape
            if labels is None:
                labels = torch.zeros(b, dtype=torch.long, device=wave.device)
            nll = self._nll(crops.reshape(b * w, CROP), labels.repeat_interleave(w))
            return nll.view(b, w).mean(dim=1)

    def score(self, wave: torch.Tensor) -> torch.Tensor:
        return self.forward(wave)
