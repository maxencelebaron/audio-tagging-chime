import torch
import torch.nn.functional as F
import torchaudio.transforms as T
import numpy as np
import matplotlib.pyplot as plt
from typing import List
from sklearn.metrics import roc_curve, recall_score, precision_score, f1_score


plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
})
TAGS = ['c', 'f', 'm', 'v', 'p', 'b', 'o']


# LABEL DISTRIBUTION

def plot_label_distribution(
    labels_list: List[torch.Tensor],
    dataset_names: List[str],
    tag_names: List[str],
    title: str = 'Label distribution across datasets',
    figsize: tuple = (12, 5)
):
    """
    Plot the distribution of labels across one or more datasets.

    Args:
        labels_list   : list of tensors of shape (n_chunks, n_tags)
        dataset_names : name of each dataset (e.g. ['Refined', 'Raw'])
        tag_names     : name of each tag (e.g. ['Child speech', ...])
        title         : plot title
        figsize       : figure size
    """
    n_datasets = len(labels_list)
    x = np.arange(len(tag_names))
    width = 0.8 / n_datasets

    fig, ax = plt.subplots(figsize=figsize)

    for i, (labels, name) in enumerate(zip(labels_list, dataset_names)):
        counts = labels.sum(dim=0).numpy()
        offset = (i - n_datasets / 2 + 0.5) * width
        bars = ax.bar(x + offset, counts, width, label=name)

        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                str(int(bar.get_height())),
                ha='center', va='bottom', fontsize=8
            )

    ax.set_xlabel('Tag')
    ax.set_ylabel('Number of chunks')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(tag_names, rotation=15)
    ax.legend()
    plt.tight_layout()
    plt.show()
    return fig


# SPECTROGRAM

def plot_spectrogram(
    features: torch.Tensor,
    title: str,
    xlabel: str = 'Frames',
    ylabel: str = 'Features',
    cmap: str = 'inferno',
    figsize: tuple = (12, 4)
):
    """
    Display any 2D feature matrix as a heatmap.
    Works for MFB, MFCC, DAE features, etc.

    Args:
        features : tensor of shape (n_frames, n_features)
        title    : plot title
        xlabel   : x-axis label
        ylabel   : y-axis label
        cmap     : colormap
        figsize  : figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    img = ax.imshow(
        features.numpy().T,     # (n_features, n_frames) for correct orientation
        aspect='auto',
        origin='lower',
        cmap=cmap
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.colorbar(img, ax=ax)
    plt.tight_layout()
    plt.show()
    return fig


# FEATURES COMPARISON

def plot_features_comparison(
    features_list: List[torch.Tensor],
    titles: List[str],
    xlabel: str = 'Frames',
    ylabel: str = 'Features',
    cmap: str = 'inferno',
    figsize: tuple = (14, 4)
):
    """
    Compare multiple feature matrices side by side.
    Useful for: MFCC vs MFB, before/after normalization, before/after DAE.

    Args:
        features_list : list of tensors of shape (n_frames, n_features)
        titles        : title for each subplot
        xlabel        : x-axis label
        ylabel        : y-axis label
        cmap          : colormap
        figsize       : figure size
    """
    n = len(features_list)
    fig, axes = plt.subplots(1, n, figsize=figsize)

    if n == 1:
        axes = [axes]

    for ax, features, title in zip(axes, features_list, titles):
        img = ax.imshow(
            features.numpy().T,
            aspect='auto',
            origin='lower',
            cmap=cmap
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        plt.colorbar(img, ax=ax)

    plt.tight_layout()
    plt.show()
    return fig


# FEATURE DISTRIBUTION

def plot_feature_distribution(
    features_list: List[torch.Tensor],
    titles: List[str],
    feature_idx: int = 0,
    figsize: tuple = (12, 4)
):
    """
    Plot the value distribution of a single feature dimension.
    Useful for visualizing normalization effect or DAE transformation.

    Args:
        features_list : list of tensors of shape (n_frames, n_features)
        titles        : title for each distribution
        feature_idx   : index of the feature dimension to visualize
        figsize       : figure size
    """
    fig, axes = plt.subplots(1, len(features_list), figsize=figsize)

    if len(features_list) == 1:
        axes = [axes]

    for ax, features, title in zip(axes, features_list, titles):
        values = features[:, feature_idx].numpy()
        ax.hist(values, bins=50, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Value')
        ax.set_ylabel('Count')
        ax.set_title(f"{title}\n(feature {feature_idx})")
        ax.axvline(values.mean(), color='red', linestyle='--', label=f'mean={values.mean():.2f}')
        ax.axvline(values.mean() + values.std(), color='orange', linestyle='--', label=f'std={values.std():.2f}')
        ax.axvline(values.mean() - values.std(), color='orange', linestyle='--')
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.show()
    return fig


def plot_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    title: str = 'Waveform',
    figsize: tuple = (12, 3)
):
    """
    Plot an audio signal as a time series.

    Args:
        waveform    : tensor of shape (1, n_samples) or (n_samples,)
        sample_rate : sampling rate in Hz
        title       : plot title
        figsize     : figure size
    """
    if waveform.dim() == 2:
        waveform = waveform.squeeze(0)      # (n_samples,)

    n_samples = waveform.shape[0]
    time = torch.linspace(0, n_samples / sample_rate, n_samples).numpy()

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(time, waveform.numpy(), linewidth=0.5, color='steelblue')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.tight_layout()
    plt.show()
    return fig


def plot_stft_spectrogram(
    waveform,
    sample_rate,
    title,
    window_size,
    hop_size,
    figsize=(12, 4),
):
    """
    Plot the raw spectrogram (without Mel compression).
    """
    transform = T.Spectrogram(n_fft=window_size, hop_length=hop_size)
    spec = transform(waveform).squeeze(0)
    log_spec = 10 * torch.log10(spec + 1e-8)

    fig, ax = plt.subplots(figsize=figsize)
    img = ax.imshow(
        log_spec.numpy(),
        aspect='auto',
        origin='lower',
        cmap='magma'
    )
    ax.set_xlabel('Frames')
    ax.set_ylabel('Frequency bins')
    ax.set_title(title)
    plt.colorbar(img, ax=ax, label='dB')
    plt.tight_layout()
    plt.show()
    return fig


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """
    Compute EER and related metrics at the EER threshold.

    Args:
        y_true  : binary ground truth (n_samples,)
        y_score : predicted scores (n_samples,)
    Returns:
        dict with keys: eer, recall, precision, f_score
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

    # Binarise les scores au seuil EER
    eer_threshold = thresholds[eer_idx]
    y_pred = (y_score >= eer_threshold).astype(int)

    recall = recall_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f_score = f1_score(y_true, y_pred, zero_division=0)

    return {
        "eer":       eer,
        "recall":    recall,
        "precision": precision,
        "f_score":   f_score,
    }


def compute_eer_all_tags(
    y_true: np.ndarray,
    y_score: np.ndarray,
    tag_names: List[str] = TAGS
) -> dict:
    """
    Compute EER and related metrics for each tag then average.

    Args:
        y_true  : (n_samples, n_tags)
        y_score : (n_samples, n_tags)
    Returns:
        dict with mean EER, recall, precision, f_score across tags
    """
    results = [
        compute_eer(y_true[:, i], y_score[:, i]) for i in range(len(tag_names))
    ]

    return {
        metric: np.mean([r[metric] for r in results])
        for metric in ("eer", "recall", "precision", "f_score")
    }


# ROC CURVES

def plot_roc_curves(
    y_true: np.ndarray,
    y_score: np.ndarray,
    tag_names: List[str] = TAGS,
    title: str = 'ROC curves per tag',
    figsize: tuple = (10, 7)
):
    """
    Plot ROC curve for each tag on the same figure.
    Marks the EER point on each curve.

    Args:
        y_true  : (n_samples, n_tags)
        y_score : (n_samples, n_tags)
    """
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.tab10(np.linspace(0, 1, len(tag_names)))

    for i, (tag, color) in enumerate(zip(tag_names, colors)):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_score[:, i])
        fnr = 1 - tpr
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

        ax.plot(fpr, tpr, color=color, label=f'{tag} (EER={eer:.3f})')
        ax.scatter(fpr[eer_idx], tpr[eer_idx], color=color, s=60, zorder=5)

    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.show()
    return fig


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer = model.cnn[10]  # Conv2d(64, 128)
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def compute(self, x, class_idx):
        device = next(self.model.parameters()).device
        x = x.to(device)
        self.model.zero_grad()
        output = self.model(x.unsqueeze(0))  # (1, 7)

        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, 128, 1, 1)
        cam = (weights * self.activations).sum(dim=1).squeeze()  # (H, W)
        cam = F.relu(cam)
        cam = cam / (cam.max() + 1e-8)

        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(40, 91),
            mode='bilinear',
            align_corners=False
        ).squeeze()

        return cam.cpu().numpy()


def plot_gradcam(model, dataset, sample_idx, class_idx):
    model.eval()
    x, y = dataset[sample_idx]

    grad_cam = GradCAM(model)
    cam = grad_cam.compute(x, class_idx)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].imshow(x.numpy(), aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title('MFB original')
    axes[0].set_xlabel('Frames')
    axes[0].set_ylabel('Mel filters')

    axes[1].imshow(x.numpy(), aspect='auto', origin='lower', cmap='viridis')
    axes[1].imshow(cam, aspect='auto', origin='lower', cmap='jet', alpha=0.5)
    axes[1].set_title(f'Grad-CAM')
    axes[1].set_xlabel('Frames')
    axes[1].set_ylabel('Mel filters')

    plt.tight_layout()
    plt.show()
    return fig
