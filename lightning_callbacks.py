"""
Custom PyTorch Lightning Callbacks

Callbacks allow you to add custom functionality at specific points
in the training process without modifying the main training code.

Common use cases:
- Custom logging
- Model evaluation
- Learning rate scheduling
- Custom metrics computation
"""

import lightning as L
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import torch.nn.functional as F

class PredictionVisualizationCallback(L.Callback):
    """
    Custom callback to visualize predictions during training
    
    This callback will:
    - Generate prediction visualizations every N epochs
    - Save them to the experiment directory
    - Log sample predictions
    """
    
    def __init__(self, every_n_epochs: int = 10, num_samples: int = 8):
        super().__init__()
        self.every_n_epochs = every_n_epochs
        self.num_samples = num_samples
    
    def on_validation_epoch_end(self, trainer, pl_module):
        """Called at the end of validation epoch"""
        
        # Only run every N epochs
        if (trainer.current_epoch + 1) % self.every_n_epochs != 0:
            return
            
        print(f"\n🔍 Generating predictions visualization (Epoch {trainer.current_epoch + 1})")
        
        # Get a batch from validation dataloader
        val_dataloader = trainer.datamodule.val_dataloader()
        batch = next(iter(val_dataloader))
        images, labels = batch
        
        # Move to device
        images = images.to(pl_module.device)
        labels = labels.to(pl_module.device)
        
        # Get predictions
        pl_module.eval()
        with torch.no_grad():
            logits = pl_module(images[:self.num_samples])
            probabilities = F.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1)
        
        # Create visualization
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.flatten()
        
        for i in range(self.num_samples):
            # Convert image to numpy
            img = images[i].cpu().squeeze().numpy()
            
            # Plot image
            axes[i].imshow(img, cmap='gray')
            axes[i].axis('off')
            
            # Get prediction info
            true_label = labels[i].item()
            pred_label = predictions[i].item()
            confidence = probabilities[i][pred_label].item()
            
            # Color coding
            color = 'green' if true_label == pred_label else 'red'
            
            # Set title
            axes[i].set_title(
                f'True: {true_label}, Pred: {pred_label}\nConf: {confidence:.2f}',
                fontsize=9,
                color=color,
                fontweight='bold'
            )
        
        plt.suptitle(f'Predictions - Epoch {trainer.current_epoch + 1}', fontsize=14)
        plt.tight_layout()
        
        # Save to logger directory
        save_path = Path(trainer.logger.log_dir) / f'predictions_epoch_{trainer.current_epoch + 1}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"💾 Predictions saved to: {save_path}")

class MetricsLoggingCallback(L.Callback):
    """
    Custom callback for advanced metrics logging
    """
    
    def __init__(self):
        super().__init__()
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
    
    def on_train_epoch_end(self, trainer, pl_module):
        """Log training metrics"""
        # Get metrics from the logged values
        train_loss = trainer.callback_metrics.get('train/loss_epoch', 0)
        train_acc = trainer.callback_metrics.get('train/accuracy', 0)
        
        self.train_losses.append(float(train_loss))
        self.train_accuracies.append(float(train_acc))
    
    def on_validation_epoch_end(self, trainer, pl_module):
        """Log validation metrics"""
        val_loss = trainer.callback_metrics.get('val/loss', 0)
        val_acc = trainer.callback_metrics.get('val/accuracy', 0)
        
        self.val_losses.append(float(val_loss))
        self.val_accuracies.append(float(val_acc))
        
        # Print epoch summary
        epoch = trainer.current_epoch + 1
        print(f"📈 Epoch {epoch} Summary:")
        print(f"   Train - Loss: {self.train_losses[-1]:.4f}, Acc: {self.train_accuracies[-1]:.3f}")
        print(f"   Val   - Loss: {self.val_losses[-1]:.4f}, Acc: {self.val_accuracies[-1]:.3f}")
    
    def on_fit_end(self, trainer, pl_module):
        """Create and save training history plot"""
        if not self.train_losses:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss plot
        ax1.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        ax1.plot(epochs, self.val_losses, 'r-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Training Accuracy')
        ax2.plot(epochs, self.val_accuracies, 'r-', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        save_path = Path(trainer.logger.log_dir) / 'training_history.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Training history saved to: {save_path}")