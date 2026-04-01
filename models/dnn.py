import torch.nn as nn


class DNN(nn.Module):
    def __init__(self, input_dim, output_dim=7, dropout=False):
        super(DNN, self).__init__()
        hidden_dim_1 = 1000
        hidden_dim_2 = 500

        layers = []

        if dropout:
            layers.append(nn.Dropout(0.1))
        layers.append(nn.Linear(input_dim, hidden_dim_1))
        layers.append(nn.ReLU())
        if dropout:
            layers.append(nn.Dropout(0.2))
        layers.append(nn.Linear(hidden_dim_1, hidden_dim_2))
        layers.append(nn.ReLU())
        if dropout:
            layers.append(nn.Dropout(0.2))
        layers.append(nn.Linear(hidden_dim_2, output_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class CNN(nn.Module):
    def __init__(self, output_dim=7, dropout=False):
        super(CNN, self).__init__()
        dropout_rate = 0.2 if dropout else 0

        self.cnn = nn.Sequential(
            # Bloc 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),               # (n_mels/2, n_frames/2)
            nn.Dropout2d(dropout_rate),

            # Bloc 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),               # (n_mels/4, n_frames/4)
            nn.Dropout2d(dropout_rate),

            # Bloc 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),     # input size is fixed
            nn.Dropout2d(dropout_rate),
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, output_dim),
        )

    def forward(self, x):
        # x : (batch, n_mels, n_frames) add the channel
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.flatten(1)
        return self.classifier(x)
