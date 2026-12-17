"""Spectral quality, progressive selection, and paired linear mixup primitives.

These functions operate on tensors only. They do not load datasets, fit a model,
run forecasting experiments, or read observations outside a supplied split.
"""

import math

import torch


def spectral_overlap(left, right, eps=1e-8):
    """Return intersection-over-union along the last (frequency) axis."""
    if left.shape != right.shape:
        raise ValueError("spectral weights must have identical shapes")
    intersection = torch.minimum(left, right).sum(dim=-1)
    union = torch.maximum(left, right).sum(dim=-1)
    return intersection / union.clamp_min(eps)


def neighbor_quality_scores(spectral_weights, reconstruction_rmse=None, eps=1e-8):
    """Score a time-ordered collection from a single training split.

    spectral_weights: [windows, variables, frequency_bins], returned by DVMD.
    reconstruction_rmse: optional [windows, variables] reconstruction errors;
        when supplied, reproduce the prototype's inverse-RMSE weighting.
    Returns (window_scores, variable_scores), with larger scores ranked first.
    Boundary windows use their one available neighbor; interior scores average
    the left and right overlaps. No validation/test neighbors are appended.
    """
    if spectral_weights.ndim != 3 or spectral_weights.shape[0] < 2:
        raise ValueError("provide at least two ordered windows shaped [N, V, F]")
    adjacent = spectral_overlap(spectral_weights[:-1], spectral_weights[1:], eps)
    variable_scores = torch.zeros_like(spectral_weights[..., 0])
    variable_scores[0] = adjacent[0]
    variable_scores[-1] = adjacent[-1]
    if spectral_weights.shape[0] > 2:
        variable_scores[1:-1] = (adjacent[:-1] + adjacent[1:]) / 2
    if reconstruction_rmse is not None:
        if reconstruction_rmse.shape != variable_scores.shape:
            raise ValueError("reconstruction_rmse must have shape [N, V]")
        variable_scores = variable_scores / reconstruction_rmse.clamp_min(eps)
    return variable_scores.mean(dim=-1), variable_scores


def curriculum_ratio(epoch, alpha=0.2):
    """Fraction included at a one-based epoch: min(alpha * epoch, 1)."""
    if epoch < 1 or int(epoch) != epoch:
        raise ValueError("epoch must be a positive integer")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    return min(alpha * epoch, 1.0)


def select_curriculum_indices(scores, ratio):
    """Select floor(N * ratio) windows, in descending quality-score order."""
    if scores.ndim != 1 or not scores.is_floating_point():
        raise ValueError("scores must be a one-dimensional floating-point tensor")
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must lie in [0, 1]")
    if not torch.isfinite(scores).all():
        raise ValueError("scores must be finite")
    count = math.floor(scores.numel() * ratio)
    return torch.argsort(scores, descending=True, stable=True)[:count]


def linear_mixup(inputs_a, targets_a, inputs_b, targets_b, coefficient=None):
    """Mix one input-target pair using the same scalar coefficient for both."""
    if inputs_a.shape != inputs_b.shape or targets_a.shape != targets_b.shape:
        raise ValueError("the two input shapes and two target shapes must match")
    if inputs_a.device != targets_a.device:
        raise ValueError("inputs and targets must be on the same device")
    if coefficient is None:
        coefficient = torch.rand((), device=inputs_a.device)
    weight = torch.as_tensor(coefficient, device=inputs_a.device, dtype=inputs_a.dtype)
    if weight.numel() != 1 or not torch.isfinite(weight).all() or not 0 <= weight.item() <= 1:
        raise ValueError("coefficient must be a finite scalar in [0, 1]")
    return (
        weight * inputs_a + (1 - weight) * inputs_b,
        weight * targets_a + (1 - weight) * targets_b,
    )
