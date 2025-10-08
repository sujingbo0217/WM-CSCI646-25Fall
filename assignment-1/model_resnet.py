import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50


class ResNet18(nn.Module):
    def __init__(self, num_classes: int = 100, ):
        super(ResNet18, self).__init__()
        self.network = resnet18(pretrained=False)
        self.network.fc = nn.Linear(self.network.fc.in_features, num_classes)

        # Xavier initialization for the final layer
        # nn.init.xavier_uniform_(self.network.fc.weight)
        # if self.network.fc.bias is not None:
        #     nn.init.zeros_(self.network.fc.bias)

        # Kaiming initialization
        nn.init.kaiming_uniform_(self.network.fc.weight, nonlinearity='relu')
        if self.network.fc.bias is not None:
            nn.init.zeros_(self.network.fc.bias)

    def forward(self, x):
        y_pred = self.network(x)
        return y_pred


class ResNet34(nn.Module):
    def __init__(self, num_classes: int = 100, ):
        super(ResNet34, self).__init__()
        self.network = resnet34(pretrained=False)
        self.network.fc = nn.Linear(self.network.fc.in_features, num_classes)

        # Xavier initialization for the final layer
        # nn.init.xavier_uniform_(self.network.fc.weight)
        # if self.network.fc.bias is not None:
        #     nn.init.zeros_(self.network.fc.bias)

        # Kaiming initialization
        nn.init.kaiming_uniform_(self.network.fc.weight, nonlinearity='relu')
        if self.network.fc.bias is not None:
            nn.init.zeros_(self.network.fc.bias)

    def forward(self, x):
        y_pred = self.network(x)
        return y_pred


class ResNet50(nn.Module):
    def __init__(self, num_classes: int = 100, ):
        super(ResNet50, self).__init__()
        self.network = resnet50(pretrained=False, )
        self.network.fc = nn.Linear(self.network.fc.in_features, num_classes)

        # Xavier initialization for the final layer
        # nn.init.xavier_uniform_(self.network.fc.weight)
        # if self.network.fc.bias is not None:
        #     nn.init.zeros_(self.network.fc.bias)

        # Kaiming initialization
        nn.init.kaiming_uniform_(self.network.fc.weight, nonlinearity='relu')
        if self.network.fc.bias is not None:
            nn.init.zeros_(self.network.fc.bias)

    def forward(self, x):
        y_pred = self.network(x)
        return y_pred


class ResNet(nn.Module):
    """
    https://www.kaggle.com/code/yiweiwangau/cifar-100-resnet-pytorch-75-17-accuracy
    """
    def __init__(self, kernel_size: int = 3, pooling_size: int = 2, num_classes: int = 10,):
        super(ResNet, self).__init__()
        """
        Conv:
        out_size = (in_size + 2*padding - kernel_size) / stride + 1
        Pooling:
        out_size = (in_size - kernel_size) / stride + 1
        """
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
        )

        self.res1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
        )

        self.res2 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
        )

        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 1028, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(1028),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=pooling_size, stride=2),
        )

        self.res3 = nn.Sequential(
            nn.Conv2d(1028, 1028, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(1028),
            nn.ReLU(),
            nn.Conv2d(1028, 1028, kernel_size=kernel_size, padding=1, stride=1),
            nn.BatchNorm2d(1028),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.MaxPool2d(kernel_size=pooling_size, ),
            nn.Flatten(),
            nn.Linear(1028, num_classes),
        )

        # Kaiming initialization
        # for m in self.modules():
        #     if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        #         nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        #         if m.bias is not None:
        #             nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.res1(x) + x
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.res2(x) + x
        x = self.conv5(x)
        x = self.res3(x) + x
        x = self.classifier(x)
        return x
