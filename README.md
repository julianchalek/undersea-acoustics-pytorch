# PyTorch lesson: classifying underwater sounds

A self-directed project for learning PyTorch on acoustic data, built with Claude on Dec 23, 2026, but run manually. It uses synthetic underwater sounds, so nothing needs to be downloaded.

## Files

- `undersea_acoustics_pytorch.ipynb`: the lesson notebook (10 sections, an exercise in each)
- `environment.yml`: the environment. conda installs only Python 3.12 and pip; pip installs everything else (CPU-only PyTorch, numpy, scipy, xarray, netCDF4, matplotlib, JupyterLab)
- `undersea_acoustics_pytorch.pdf`: the notebook with all outputs, as a PDF
- `README.md`: this file

## Setup

```bash
conda env create -f environment.yml
conda activate undersea-torch
jupyter lab
```

The notebook runs on the CPU, or on the GPU (`mps`) of an Apple Silicon Mac if available. A full run takes about 4 minutes on 8 CPU cores.

## What the notebook covers

1. Setup and random seeds
2. Making synthetic clips: ocean noise, ship tones and propeller hiss, whale upcalls, sonar pings, multipath echoes, a range of SNRs. Stored as a labeled xarray Dataset.
3. Tensor basics and moving between xarray and PyTorch (`torch.from_numpy(da.values)`)
4. Spectrograms with `torch.stft` (Fourier analysis), standardized with training-set statistics only
5. A small CNN (`nn.Module`), explained layer by layer
6. The training loop (cross-entropy, Adam, best-validation checkpoint), with history kept in xarray
7. Test-set evaluation: confusion matrix, precision and recall, false-alarm rate, accuracy by SNR (`groupby_bins`)
8. Uncertainty with Monte Carlo dropout (predictive entropy)
9. Saving the model (`acoustic_cnn.pt`) and results (`test_results.nc`); both files are made when you run the notebook
10. Next steps: 1D CNN on raw waveforms, augmentation, detection, multi-label, real datasets (ShipsEar, DeepShip, NOAA NCEI passive acoustics, Watkins Marine Mammal Sound Database)

xarray is used throughout. pandas is used only to display the confusion matrix as a table (`DataArray.to_pandas()`).

## Results

On 1,000 synthetic test clips (seed 0):

| Measure | Value |
|---|---|
| Test accuracy | 0.920 |
| False-alarm rate (noise called a source) | 0.004 |
| Recall: ship / whale / sonar | 0.832 / 0.864 / 0.988 |
| Lowest SNR bin with accuracy of at least 80% | -9 to -6 dB |
| Mistakes caught by referring the least certain third of clips (threshold chosen on the validation set) | 71 of 80 |

Almost all mistakes are ships and whales at very low SNR that the model calls background noise. The last section of the notebook explains the results and their limits.

## About this project

A self-directed learning project. The data is synthetic, so the results show the method, not performance on real ocean recordings.
