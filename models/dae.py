import torch.nn as nn


class Encoder(nn.Module):
    """
    Shared encoder for SyDAE and AsyDAE.
    Compresses input to a compact bottleneck code.

    Args:
        input_size            : input dimension (e.g. 7 * 40 = 280)
        hidden_size           : hidden layer dimension (500)
        bottleneck_size       : bottleneck dimension (50 for AsyDAE, 200 for SyDAE)
        bottleneck_activation : 'relu' or 'linear'
    """
    def __init__(
        self,
        input_dim,
        middle_dim,
        bottleneck_activation: str = 'relu'
    ):
        super(Encoder, self).__init__()
        hidden_dim = 500

        if bottleneck_activation == 'relu':
            bottleneck_act = nn.ReLU()
        elif bottleneck_activation == 'linear':
            bottleneck_act = nn.Identity()
        else:
            raise ValueError(f"bottleneck_activation must be 'relu' or 'linear', got: {bottleneck_activation}")

        self.mlp = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, middle_dim),
            bottleneck_act
        )

    def forward(self, x):
        return self.mlp(x)


class Decoder(nn.Module):
    """
    Shared decoder for SyDAE and AsyDAE.
    Reconstructs the original feature space from the bottleneck code.

    Args:
        bottleneck_size : bottleneck dimension (50 for AsyDAE, 200 for SyDAE)
        hidden_size     : hidden layer dimension (500)
        output_size     : output dimension
                          - AsyDAE : 40  (middle frame only)
                          - SyDAE  : 280 (all 7 frames reconstructed)
    """
    def __init__(self, middle_dim, output_dim):
        super(Decoder, self).__init__()
        hidden_dim = 500

        self.mlp = nn.Sequential(
            nn.Linear(middle_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.mlp(x)


class SyDAE(nn.Module):
    """
    Symmetric Deep Denoising Auto-Encoder.

    - Input  : 7 MFB frames → size 7 * 40 = 280
    - Bottleneck : 200 units
    - Output : 7 MFB frames → size 7 * 40 = 280 (same as input)

    Encoder and decoder weights are untied, as per the paper.
    """
    def __init__(
        self,
        input_dim,
        output_dim,
        middle_dim=200,
        bottleneck_activation: str = 'relu'
    ):
        super(SyDAE, self).__init__()
        self.encoder = Encoder(input_dim, middle_dim, bottleneck_activation)
        self.decoder = Decoder(middle_dim, output_dim)

    def forward(self, x):
        h = self.encoder(x)
        return self.decoder(h)

    def encode(self, x):
        """ Extract bottleneck code only (used after training) """
        return self.encoder(x)


class AsyDAE(nn.Module):
    """
    Asymmetric Deep Denoising Auto-Encoder.

    - Input  : 7 MFB frames → size 7 * 40 = 280
    - Bottleneck : 50 units
    - Output : 1 MFB frame  → size 40 (middle frame only)

    The asymmetry comes from the output being smaller than the input.
    The network is forced to compress contextual information from 7 frames
    to reconstruct only the middle frame.
    """
    def __init__(
        self,
        input_dim,
        output_dim,
        middle_dim=50,
        bottleneck_activation: str = 'relu'
    ):
        super(AsyDAE, self).__init__()
        self.encoder = Encoder(input_dim, middle_dim, bottleneck_activation)
        self.decoder = Decoder(middle_dim, output_dim)

    def forward(self, x):
        h = self.encoder(x)
        return self.decoder(h)

    def encode(self, x):
        """ Extract bottleneck code only (used after training) """
        return self.encoder(x)
