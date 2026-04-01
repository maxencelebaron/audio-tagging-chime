import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import Dataset
from tqdm import trange


TAGS = ['c', 'f', 'm', 'v', 'p', 'b', 'o']


def parse_labels(majorityvote) -> torch.Tensor:
    """
    Convert a majorityvote string to a binary vector of shape (7,).

    Example:
        'cv'  [1, 0, 0, 1, 0, 0, 0]
        NaN   [0, 0, 0, 0, 0, 0, 0]
    """
    # Handle NaN or missing annotations
    if not isinstance(majorityvote, str):
        return torch.zeros(len(TAGS), dtype=torch.float32)

    return torch.tensor(
        [1.0 if tag in majorityvote else 0.0 for tag in TAGS],
        dtype=torch.float32
    )


def get_audio_path(chunks_dir: str, chunkname: str) -> str:
    """
    Build the path to the 16kHz mono audio file for a given chunkname.

    Args:
        chunks_dir : path to the chunks directory
        chunkname  : chunk unique identifier (e.g. 'CR_lounge_230110_1501.s1200_chunk21')
    Returns:
        full path to the .wav file
    """
    filename = f"{chunkname}.16kHz.wav"
    return os.path.join(chunks_dir, filename)


def read_chunk_annotation(chunks_dir: str, chunkname: str) -> str:
    """
    Read the majorityvote annotation from a chunk's CSV file.

    Args:
        chunks_dir : path to the chunks directory
        chunkname  : chunk unique identifier
    Returns:
        majorityvote string (e.g. 'cv')
    """
    csv_path = os.path.join(chunks_dir, f"{chunkname}.csv")
    df = pd.read_csv(csv_path, header=None, index_col=0).squeeze()
    return df['majorityvote']


# CONTEXT EXPANSION
def expand_context(features: torch.Tensor, context_size: int = 91) -> torch.Tensor:
    """
    Expand each frame with its surrounding context frames.
    For each frame t, concatenates frames [t-tau, ..., t, ..., t+tau]
    where tau = (context_size - 1) // 2.

    Args:
        features     : tensor of shape (n_frames, n_features)
        context_size : total number of context frames (default: 91)
    Returns:
        expanded tensor of shape (n_frames, context_size * n_features)
    """
    tau = (context_size - 1) // 2
    n_frames, n_features = features.shape

    # Pad with edge replication at boundaries
    features_padded = F.pad(features.T, (tau, tau), mode='replicate').T
    expanded = features_padded.unfold(0, context_size, 1).reshape(n_frames, -1)

    return expanded


# BACKGROUND NOISE ESTIMATION
def estimate_background_noise(features: torch.Tensor, T: int = 6) -> torch.Tensor:
    """
    Estimate background noise as the mean of the first T frames.
    This noise vector is appended to each frame's feature vector.

    Args:
        features : tensor of shape (n_frames, n_features)
        T        : number of frames used for noise estimation (default: 6)
    Returns:
        noise vector of shape (n_features,)
    """
    return features[:T].mean(dim=0)


def append_noise(features: torch.Tensor, T: int = 6) -> torch.Tensor:
    """
    Append background noise estimate to each frame.

    Args:
        features : tensor of shape (n_frames, n_features)
        T        : number of frames used for noise estimation
    Returns:
        tensor of shape (n_frames, n_features + noise_dim)
    """
    noise = estimate_background_noise(features, T)           # (n_features,)
    noise_repeated = noise.unsqueeze(0).expand(features.shape[0], -1)  # (n_frames, n_features)
    return torch.cat([features, noise_repeated], dim=1)      # (n_frames, n_features * 2)


class DNNDataset(Dataset):
    def __init__(self, data_dir, context_size=91, hop=7, T=6, use_noise=True):
        self.labels = torch.load(os.path.join(data_dir, 'labels.pt'))
        self.n_chunks = len(self.labels)
        self.n_frames = 399
        self.context_size = context_size
        self.T = T
        self.use_noise = use_noise
        self.cache = {}
        self.hop = hop
        self.frames_per_chunk = self.n_frames // self.hop

        self.chunks = [
            torch.load(os.path.join(data_dir, f"{i}.pt"))
            for i in trange(self.n_chunks, desc=f"Loading {data_dir}")
        ]

    def __len__(self):
        return self.n_chunks * self.frames_per_chunk

    def __getitem__(self, idx):
        chunk_idx = idx // self.frames_per_chunk
        frame_pos = idx % self.frames_per_chunk
        frame_idx = frame_pos * self.hop

        if chunk_idx not in self.cache:
            chunk = self.chunks[chunk_idx]
            self.cache[chunk_idx] = (
                expand_context(chunk, self.context_size),  # (399, 4550)
                estimate_background_noise(chunk, self.T)   # (50,)
            )

        chunk_expanded, noise = self.cache[chunk_idx]
        frame = chunk_expanded[frame_idx]  # (4550,)

        if self.use_noise:
            features = torch.cat([frame, noise], dim=0)  # (4600,)
        else:
            features = frame

        return features, self.labels[chunk_idx]


class DAEDataset(Dataset):
    def __init__(self, data_dir, window_size=7, symmetric=False):
        self.labels = torch.load(os.path.join(data_dir, 'labels.pt'))
        self.n_chunks = len(self.labels)
        self.n_frames = 399
        self.window_size = window_size
        tau = window_size // 2

        self.inputs = []
        self.targets = []

        for i in trange(self.n_chunks, desc=f"Loading {data_dir}"):
            chunk = torch.load(os.path.join(data_dir, f"{i}.pt"))  # (399, 40)

            chunk_padded = torch.nn.functional.pad(
                chunk.T, (tau, tau), mode='replicate'
            ).T                                                      # (399 + 2*tau, 40)

            for frame_idx in range(self.n_frames):
                window = chunk_padded[frame_idx:frame_idx + window_size]
                input_frames = window.reshape(-1)                    # (280,)

                if symmetric:
                    target = input_frames
                else:
                    target = chunk[frame_idx]                        # (40,)

                self.inputs.append(input_frames)
                self.targets.append(target)

        self.inputs = torch.stack(self.inputs)                       # (n_chunks * 399, 280)
        self.targets = torch.stack(self.targets)                     # (n_chunks * 399, 40)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


class CNNDataset(Dataset):
    def __init__(self, data_dir, context_size=91, hop=7):
        self.labels = torch.load(os.path.join(data_dir, 'labels.pt'))
        self.n_chunks = len(self.labels)
        self.n_frames = 399
        self.context_size = context_size
        self.hop = hop
        self.tau = (context_size - 1) // 2
        self.frames_per_chunk = self.n_frames // self.hop

        self.chunks = [
            torch.load(os.path.join(data_dir, f"{i}.pt"))
            for i in trange(self.n_chunks, desc=f"Loading {data_dir}")
        ]

    def __len__(self):
        return self.n_chunks * self.frames_per_chunk

    def __getitem__(self, idx):
        chunk_idx = idx // self.frames_per_chunk
        frame_pos = idx % self.frames_per_chunk
        frame_idx = frame_pos * self.hop

        chunk = self.chunks[chunk_idx]

        chunk_padded = F.pad(chunk.T, (self.tau, self.tau), mode='replicate').T

        window = chunk_padded[frame_idx: frame_idx + self.context_size]
        window = window.T

        return window, self.labels[chunk_idx]


class ChunkSubset(Dataset):
    def __init__(self, dataset, chunk_indices):
        self.dataset = dataset
        fpq = dataset.frames_per_chunk
        self.frame_indices = [
            chunk_idx * fpq + frame_pos
            for chunk_idx in chunk_indices
            for frame_pos in range(fpq)
        ]

    def __len__(self):
        return len(self.frame_indices)

    def __getitem__(self, idx):
        return self.dataset[self.frame_indices[idx]]
