"""Deep variational mode decomposition with separated mode-center bands."""

import torch
from torch import nn

from .normalization import RevIN


class DVMD_MLP(nn.Module):
    def __init__(self, input_len, d_model, dropout=0.1):
        super().__init__()
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(input_len)
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(input_len, d_model)
        self.linear2 = nn.Linear(d_model, input_len)

    def forward(self, x):
        residual = self.activation(self.linear1(x))
        return self.norm(x + self.dropout(self.linear2(residual)))


class DVMD_Omega(nn.Module):
    def __init__(self, input_len, d_model, level, level_num, dropout=0.1):
        super().__init__()
        self.activation1 = nn.GELU()
        self.activation2 = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)
        self.linear1 = nn.Linear(input_len, d_model)
        self.linear2 = nn.Linear(d_model, 1)
        self.level = level
        self.level_num = level_num

    def forward(self, x):
        x = self.activation1(self.linear1(x))
        x = self.activation2(self.dropout(self.linear2(x)))
        if self.level == 0:
            return x * (0.5 ** self.level_num)
        scale = 0.5 ** (self.level_num + 1 - self.level)
        return x * scale + scale


class Model(nn.Module):
    """Decompose inputs shaped [batch, time, variables].

    Returns the reconstruction, mean bandwidth penalty, and aggregate spectral
    weights. With case_study=True, also returns real IMFs and their power spectra.
    Frequency-band constraints separate centers, not entire mode spectra.
    """

    def __init__(self, input_len=96, level_num=5, d_model=512, dropout=0.1):
        super().__init__()
        self.input_len = input_len
        self.level_num = level_num
        self.d_model = d_model
        self.MLP_A = nn.ModuleList([
            DVMD_MLP(input_len, d_model, dropout) for _ in range(level_num)
        ])
        self.MLP_Phi = nn.ModuleList([
            DVMD_MLP(input_len, d_model, dropout) for _ in range(level_num)
        ])
        self.MLP_Omega = nn.ModuleList([
            DVMD_Omega(input_len, d_model, level, level_num, dropout)
            for level in range(level_num)
        ])
        frequencies = torch.arange(input_len // 2 + 1) / input_len
        self.register_buffer(
            "frequency_modes", frequencies[None, None, :], persistent=False
        )
        self.revin = RevIN()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, case_study=False):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3 or x.shape[1] != self.input_len:
            raise ValueError("x must have shape [batch, input_len, variables]")
        batch, length, variables = x.shape
        self.revin(x, "stats")
        x_enc = self.revin(x, "norm").transpose(1, 2)
        reconstruction = torch.zeros_like(x_enc)
        bandwidth_penalty = 0
        spectral_weights = 0
        frequencies = self.frequency_modes.expand(batch, variables, length // 2 + 1)
        imfs, power_spectra = [], []
        for level in range(self.level_num):
            amplitude = self.MLP_A[level](x_enc)
            phase = self.MLP_Phi[level](x_enc)
            center = self.MLP_Omega[level](x_enc).expand(
                batch, variables, length // 2 + 1
            )
            mode = amplitude * torch.cos(phase)
            analytic_mode = mode + 1j * amplitude * torch.sin(phase)
            spectrum = 2 * torch.fft.fft(analytic_mode)[..., :length // 2 + 1] / length
            power = torch.abs(spectrum) ** 2
            bandwidth = torch.sum((frequencies - center) ** 2 * power, dim=-1)
            bandwidth_penalty = bandwidth_penalty + bandwidth.mean() / self.level_num
            spectral_weights = spectral_weights + torch.softmax(
                torch.abs(spectrum) / 0.05, dim=-1
            )
            reconstruction = reconstruction + mode
            if case_study:
                imfs.append(mode.unsqueeze(-1))
                power_spectra.append(power.unsqueeze(-1))
        reconstruction = self.revin(reconstruction.transpose(1, 2), "denorm")
        outputs = (reconstruction, bandwidth_penalty, spectral_weights)
        if case_study:
            return outputs + (torch.cat(imfs, dim=-1), torch.cat(power_spectra, dim=-1))
        return outputs
