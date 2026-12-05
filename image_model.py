import torch.nn as nn
import torchvision.models as models


class ImageDeepfakeModel(nn.Module):

    def __init__(self, num_classes=2):

        super().__init__()

        self.resnet = models.resnet18(
            weights="DEFAULT"
        )

        # replace final layer

        self.resnet.fc = nn.Linear(
            self.resnet.fc.in_features,
            num_classes
        )


    def forward(self, x):

        return self.resnet(x)