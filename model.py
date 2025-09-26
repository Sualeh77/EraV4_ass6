from torch import nn

class MnistFullyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # First block
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),  # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(8),
            # nn.Dropout(p=0.05),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1), # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.05),
            nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        )
        
        # Second block
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(16),
            # nn.Dropout(p=0.05),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(p=0.05),
            nn.MaxPool2d(2, 2)  # 14x14 -> 7x7
        )
        
        # Third block
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1), # 7x7 -> 7x7
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(p=0.05),
            nn.Conv2d(32, 16, kernel_size=1, stride=1)  # 1x1 conv for dimension reduction
        )
        
        # Final classification layer - fully convolutional
        self.block4 = nn.Sequential(
            nn.Conv2d(16, 10, kernel_size=1, stride=1),  # 1x1 conv for 10 classes
            nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
        )
        
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)  # Flatten to (batch_size, 10)
        return x

class MnistFullyCNNSmall(nn.Module):
    def __init__(self):
        super().__init__()
        # First block
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),  # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(8),
            # nn.Dropout(p=0.05),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1), # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.05),
            nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        )
        
        # Second block
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(16),
            # nn.Dropout(p=0.05),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(p=0.05),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
            nn.Conv2d(32, 16, kernel_size=1, stride=1)  # 1x1 conv for dimension reduction
        )
        
        # Third block
        self.block3 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), # 7x7 -> 7x7
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(p=0.05),
            nn.Conv2d(32, 16, kernel_size=1, stride=1)  # 1x1 conv for dimension reduction
        )
        
        # Final classification layer - fully convolutional
        self.block4 = nn.Sequential(
            nn.Conv2d(16, 10, kernel_size=1, stride=1),  # 1x1 conv for 10 classes
            nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
        )
        
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)  # Flatten to (batch_size, 10)
        return x

class MnistFullyCNNSmaller(nn.Module):
    def __init__(self):
        super().__init__()
        # First block
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),  # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(8),
            # nn.Dropout(p=0.05),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1), # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.05),
            nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        )
        
        # Second block
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(16),
            # nn.Dropout(p=0.05),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.05),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
        )
        
        # Third block
        self.block3 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1), # 7x7 -> 7x7
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Dropout(p=0.05),
            nn.Conv2d(32, 16, kernel_size=1, stride=1)  # 1x1 conv for dimension reduction
        )
        
        # Final classification layer - fully convolutional
        self.block4 = nn.Sequential(
            nn.Conv2d(16, 10, kernel_size=1, stride=1),  # 1x1 conv for 10 classes
            nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
        )
        
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)  # Flatten to (batch_size, 10)
        return x

class MnistFullyCNNSmaller8kParams(nn.Module):
    # 7.5k parameters
    def __init__(self):
        super().__init__()
        # First block
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),  # 28x28 -> 28x28 | RF= RF_in + (k-1).J_in = 3
            nn.ReLU(),
            nn.BatchNorm2d(8),
            nn.Dropout(p=0.03),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1), # 28x28 -> 28x28 | RF=5 | J_out = 1
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.03),
            nn.MaxPool2d(2, 2),  # 28x28 -> 14x14 | RF = 6 | J_out = 2
            nn.Conv2d(16, 8, kernel_size=1, stride=1)  # 1x1 conv for dimension reduction
        )
        
        # Second block
        self.block2 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14 | RF=10 | J_out = 2
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.03),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14 | RF=14 | J_out = 2
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.03),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7 | RF = 16 | J_out = 4
        )
        
        # Third block
        self.block3 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1), # 7x7 -> 7x7 | RF=24 | J_out = 4
            nn.ReLU(),
            nn.BatchNorm2d(16),
            # nn.Dropout(p=0.03),
        )
        
        # Final classification layer - fully convolutional
        self.block4 = nn.Sequential(
            nn.Conv2d(16, 10, kernel_size=1, stride=1),  # 1x1 conv for 10 classes
            nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
        )
        
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)  # Flatten to (batch_size, 10)
        return x

class MnistFullyCNNTiny4kParams(nn.Module):
    def __init__(self):
        super().__init__()
        # First block
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),  # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(8),
            # nn.Dropout(p=0.03),
            nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1), # 28x28 -> 28x28
            nn.ReLU(),
            nn.BatchNorm2d(8),
            nn.Dropout(p=0.03),
            nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        )
        
        # Second block
        self.block2 = nn.Sequential(
            nn.Conv2d(8, 12, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(12),
            # nn.Dropout(p=0.03),
            nn.Conv2d(12, 12, kernel_size=3, stride=1, padding=1), # 14x14 -> 14x14
            nn.ReLU(),
            nn.BatchNorm2d(12),
            nn.Dropout(p=0.03),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
        )
        
        # Third block
        self.block3 = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=3, stride=1, padding=1), # 7x7 -> 7x7
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Dropout(p=0.03),
        )
        
        # Final classification layer - fully convolutional
        self.block4 = nn.Sequential(
            nn.Conv2d(16, 10, kernel_size=1, stride=1),  # 1x1 conv for 10 classes
            nn.AdaptiveAvgPool2d((1, 1))  # Global average pooling
        )
        
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = x.view(x.size(0), -1)  # Flatten to (batch_size, 10)
        return x
