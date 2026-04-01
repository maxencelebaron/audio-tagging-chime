# Audio Tagging with Denoising Autoencoders

> MVA - Audio Signal Analysis, Indexing and Transformations course | ENS Paris-Saclay
>
> Author: Pako Maxence TEKOU

## Overview

This project re-implements and evaluates deep learning approaches for *environmental audio tagging*
on the *CHiME-Home dataset* - domestic clip audio with background noise and multiple acoustic sources.
The goal is to automatically assign semantic labels to audio clips.

## Approach

Following the reference article, three architectures are compared:

- *SyDAE* (Symmetric Denoising Autoencoder) - unsupervised feature learning
- *AsyDAE* (Asymmetric Denoising Autoencoder) - unsupervised feature learning
- *CNN*: supervised baseline

Features extracted by the autoencoders are fed into an MLP classifier. Performance is evaluated
using EER (Equal Error Rate) and F-score.

## Key Results

- CNN achieves the best performance across all metrics (lowest EER, highest F-score)
- AsyDAE + MLP reaches similar performance to a standalone MLP
- Convolutions better capture local spectrogram structure

## Repository Structure
```
├── experimental_setup.ipynb               # Main experiment notebook
├── dataset.py                             # Dataset loading and preprocessing
├── visualizations.py                      # Visualization utilities
├── models/                                # Model definitions
├── slide_audio_signal_analysis_project.pdf  # Presentation slides
├── Unsupervised-Audio-Tagging.pdf         # Reference article
└── requirements.txt
```

## Reference

[1] Y. Xu, Q. Huang, W. Wang, P. Foster, S. Sigtia, P. J. B. Jackson, and M. D. Plumbley,
"Unsupervised Feature Learning Based on Deep Models for Environmental Audio Tagging,"
*IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 25, no. 6, pp. 1230–1241, 2017.
