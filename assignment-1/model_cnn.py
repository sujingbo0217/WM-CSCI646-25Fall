import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """
    https://www.kaggle.com/code/faressayah/cifar-10-images-classification-using-cnns-88
    """
    def __init__(self, kernel_size: int = 3, pooling_size: int = 2, num_classes: int = 10,):
        super(CNN, self).__init__()
        """
        Conv:
        out_size = (in_size + 2*padding - kernel_size) / stride + 1
        Pooling:
        out_size = (in_size - kernel_size) / stride + 1
        """
        self.block1 = nn.Sequential(
            # 3x32x32 -> 32x32x32
            nn.Conv2d(3, 32, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # 32x32x32 -> 32x16x16
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
            nn.Dropout(0.1),
        )

        self.block2 = nn.Sequential(
            # 32x16x16 -> 64x16x16
            nn.Conv2d(32, 64, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # 64x16x16 -> 64x8x8
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
            nn.Dropout(0.2),
        )

        self.block3 = nn.Sequential(
            # 64x8x8 -> 128x8x8
            nn.Conv2d(64, 128, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # 128x8x8 -> 128x4x4
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
        )

        # Fully connected layers
        self.fc1 = nn.Linear(128*4*4, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # Xavier initialization
        # for m in self.modules():
        #     if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        #         nn.init.xavier_uniform_(m.weight)
        #         if m.bias is not None:
        #             nn.init.zeros_(m.bias)

        # Kaiming initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class CNN0(nn.Module):
    def __init__(self, kernel_size=3, pooling_size=2, dropout=0.25, ):
        super(CNN0, self).__init__()
        """
        Conv:
        out_size = (in_size + 2*padding - kernel_size) / stride + 1
        Pooling:
        out_size = (in_size - kernel_size) / stride + 1
        """
        self.network = nn.Sequential(
            # 3x32x32 -> 32x32x32
            nn.Conv2d(3, 32, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # 32x32x32 -> 64x32x32
            nn.Conv2d(32, 64, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # 64x32x32 -> 64x16x16
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
            nn.Dropout(dropout),
            # 64x16x16 -> 128x16x16
            nn.Conv2d(64, 128, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # 128x16x16 -> 128x8x8
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
            nn.Dropout(dropout),
            # 128x8x8 -> 8192
            nn.Flatten(),
            nn.Linear(128*8*8, 256),
            nn.ReLU(),
            # 256 -> 10
            nn.Linear(256, 10)
        )

        # Xavier Initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        y_pred = self.network(x)
        return y_pred
