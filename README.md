# FADS: Deep Variational Mode Decomposition for Robust Load Forecasting through Frequency-Aware Data Selection

This repository contains a partial release of the FADS implementation. The manuscript is under revision at **IEEE Internet of Things Journal (IoT-J)**.

## Included code

- `fads/dvmd.py`: the DVMD network, including amplitude and phase branches, constrained center-frequency branches, analytic modes, reconstruction, bandwidth penalties, and spectral representations.
- `fads/normalization.py`: window-wise reversible normalization used by DVMD.
- `fads/selection.py`: spectral overlap, neighboring-window quality scores, progressive sample selection, and linear mixup with a shared coefficient for inputs and targets.

The repository does not yet include training or evaluation entry points, dataset loaders, forecasting baselines, experiment scripts, datasets, pretrained weights, or reproduction results. The present code is therefore a core source release, not a stand-alone reproduction package. The complete version will be released once the work is accepted.

## Core methods

DVMD processes multivariate windows in parallel and assigns each mode center to a predefined frequency band. The constraint provides **center-frequency separation**, rather than a guarantee of strict mode orthogonality or disjoint mode spectra.

The network returns the reconstructed window, its mean bandwidth penalty, and the aggregate Softmax-normalized Fourier-magnitude weights. The optional case-study output also contains individual real modes and their power spectra.

FADS compares spectral representations of time-ordered neighboring windows. `neighbor_quality_scores` uses only the windows supplied to it; pass training-split windows only when constructing a curriculum. Boundary windows use one available neighbor. Optional reconstruction-RMSE weighting follows the prototype scoring implementation. Higher quality scores are selected first, and the selected fraction increases with the curriculum epoch. `linear_mixup` applies one coefficient to both the historical inputs and corresponding observed future targets.

## Minimal example

Python 3.9 or newer and PyTorch 2.1 or newer are required. From the repository directory:

```bash
pip install -r requirements.txt
```

```python
import torch
from fads import DVMD, curriculum_ratio, neighbor_quality_scores, select_curriculum_indices

model = DVMD(input_len=96, level_num=5, d_model=512, dropout=0.1).eval()
windows = torch.randn(8, 96, 3)  # Ordered input windows; shape [N, T, V].
with torch.no_grad():
    reconstruction, bandwidth, spectra = model(windows)
    scores, variable_scores = neighbor_quality_scores(spectra)
    selected = select_curriculum_indices(scores, curriculum_ratio(epoch=1))
```

This example illustrates tensor shapes and the core interfaces only. Without trained weights, its scores are not meaningful data-quality estimates. DVMD is a decomposition model, not a forecasting head.

## Status

Only the model structure and core methods are released at this stage. The complete training and evaluation package, experiment configuration, and citation record will be added after manuscript acceptance.
