import torch
import torch.nn as nn

class LeNet5(nn.Module):
    def __init__(self, num_classes=7):
        super(LeNet5, self).__init__()

        # Feature extraction
        # Block 1: Conv → ReLU → AvgPool
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3,   # RGB input
                      out_channels=6,  # 6 filters
                      kernel_size=5),  # 5x5 filter
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

        # Block 2: Conv → ReLU → AvgPool
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=6,
                      out_channels=16,
                      kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),  # 16 filters, 5x5 feature map
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)    # 7 output classes
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.classifier(x)
        return x


# Sanity check
if __name__ == '__main__':
    model = LeNet5(num_classes=7)
    print(model)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # Test forward pass with a dummy batch
    dummy = torch.randn(32, 3, 32, 32)  # 32 images, RGB, 32x32
    output = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {output.shape}")  # Should be [32, 7]
    print("\nLeNet-5 architecture working correctly!")