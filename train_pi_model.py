#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
from termcolor import colored
import os
import math
from itertools import combinations

# Configuration variables
CSV_FILE = "pi_digits_combinations.csv"
TRAIN_SIZE = 10000
VAL_SIZE = 1000
BATCH_SIZE = 128
LEARNING_RATE = 0.004  # Higher initial LR for OneCycle
NUM_EPOCHS = 1000000
PLOT_UPDATE_INTERVAL = 1
PRINT_INTERVAL = 10
PLOT_FILE = "training_stats.png"
N = 20  # Binary string length (input size)
OUTPUT_SIZE = 10  # Digits 0-9
HIDDEN_SIZE = 1024  # Increased hidden size
NUM_RESIDUAL_BLOCKS = 7  # 7 residual blocks
DROPOUT_RATE = 0.15  # Lower dropout for memorization
LABEL_SMOOTHING = 0.05  # Label smoothing epsilon
SPECTRAL_ENTROPY_WEIGHT = 0.001  # Weight for spectral entropy penalty
SPECTRAL_ENTROPY_FREQUENCY = 20  # Apply regularization every N batches
SVD_EFFECTIVE_RANK_THRESHOLD = 0.01  # Threshold for effective rank calculation (fraction of max singular value)
ENCODING = "utf-8"

def binary_string_to_combination_index(binary_string, n, k):
    """Convert binary string back to combination index."""
    # Find positions of '1's
    ones_positions = [i for i, bit in enumerate(binary_string) if bit == '1']
    # Generate all combinations in lexicographic order and find index
    all_combinations = list(combinations(range(n), k))
    ones_tuple = tuple(ones_positions)
    try:
        return all_combinations.index(ones_tuple)
    except ValueError:
        return 0  # Fallback

class PiDigitsDataset(Dataset):
    def __init__(self, binary_strings, digit_values):
        self.binary_strings = binary_strings
        self.digit_values = digit_values
    
    def __len__(self):
        return len(self.binary_strings)
    
    def __getitem__(self, idx):
        # Convert binary string to tensor of floats
        binary_tensor = torch.tensor([float(bit) for bit in self.binary_strings[idx]], dtype=torch.float32)
        # Convert digit to integer label
        digit_label = torch.tensor(int(self.digit_values[idx]), dtype=torch.long)
        return binary_tensor, digit_label

class ResidualBlock(nn.Module):
    """Residual MLP block with LayerNorm and GELU activation."""
    def __init__(self, hidden_size, dropout_rate):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(dropout_rate)
        )
    
    def forward(self, x):
        return x + self.block(x)

class PiPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, num_residual_blocks, output_size, dropout_rate):
        super(PiPredictor, self).__init__()
        
        # Projection from binary input to hidden size
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(hidden_size, dropout_rate)
            for _ in range(num_residual_blocks)
        ])
        
        # Layer norm before output
        self.final_norm = nn.LayerNorm(hidden_size)
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, output_size)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights for better training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x):
        # x is binary features (batch_size, input_size)
        # Project to hidden size
        x = self.input_projection(x)  # (batch_size, hidden_size)
        
        # Pass through residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        # Final normalization
        x = self.final_norm(x)
        
        # Output
        x = self.output_layer(x)
        return x

def load_data(csv_file, train_size, val_size):
    """Load data from CSV and split into train and validation sets."""
    binary_strings = []
    digit_values = []
    
    print(colored(f"Loading data from {csv_file}...", "yellow"))
    with open(csv_file, "r", encoding=ENCODING) as file:
        reader = csv.DictReader(file)
        for idx, row in enumerate(reader):
            if idx >= train_size + val_size:
                break
            binary_strings.append(row['combination_binary'])
            digit_values.append(row['digit_value'])
    
    # Split into train and validation
    train_binary = binary_strings[:train_size]
    train_digits = digit_values[:train_size]
    val_binary = binary_strings[train_size:train_size + val_size]
    val_digits = digit_values[train_size:train_size + val_size]
    
    print(colored(f"Loaded {len(train_binary):,} training samples", "green"))
    print(colored(f"Loaded {len(val_binary):,} validation samples", "green"))
    
    return train_binary, train_digits, val_binary, val_digits

class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing."""
    def __init__(self, smoothing=0.0):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, pred, target):
        log_prob = nn.functional.log_softmax(pred, dim=-1)
        num_classes = pred.size(-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_prob)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_prob, dim=-1))

def spectral_entropy_penalty(model, epsilon=1e-8):
    """
    Compute spectral entropy penalty for all linear layers in the model.
    This encourages low-rank structure by penalizing high entropy in singular value distributions.
    
    Args:
        model: The neural network model
        epsilon: Small value to avoid log(0)
    
    Returns:
        Total spectral entropy penalty across all linear layers
    """
    total_penalty = 0.0
    num_layers = 0
    
    for module in model.modules():
        if isinstance(module, nn.Linear):
            # Get weight matrix (out_features x in_features)
            weight = module.weight
            
            # Compute SVD
            try:
                # Use linalg.svd for better compatibility (torch.svd is deprecated)
                U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
                # S contains singular values
                
                # Normalize singular values to get probability distribution
                S_normalized = S / (S.sum() + epsilon)
                
                # Compute entropy: -sum(p * log(p))
                # Add epsilon to avoid log(0)
                entropy = -(S_normalized * torch.log(S_normalized + epsilon)).sum()
                
                total_penalty += entropy
                num_layers += 1
            except RuntimeError:
                # If SVD fails (e.g., NaN), skip this layer
                continue
    
    return total_penalty / max(num_layers, 1)  # Average across layers

def compute_svd_metrics(model, threshold=0.01):
    """
    Compute SVD-related metrics for all linear layers in the model.
    
    Args:
        model: The neural network model
        threshold: Threshold for effective rank (fraction of max singular value)
    
    Returns:
        Dictionary with SVD metrics:
        - avg_effective_rank: Average effective rank across layers
        - avg_max_singular_value: Average maximum singular value
        - avg_mean_singular_value: Average mean singular value
        - avg_rank: Average full rank across layers
        - avg_significant_singular_values: Average number of significant singular values
    """
    effective_ranks = []
    max_singular_values = []
    mean_singular_values = []
    ranks = []
    significant_singular_counts = []
    
    for module in model.modules():
        if isinstance(module, nn.Linear):
            weight = module.weight
            
            try:
                U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
                
                # Full rank
                rank = S.shape[0]
                ranks.append(rank)
                
                # Maximum singular value
                max_sv = S[0].item() if len(S) > 0 else 0.0
                max_singular_values.append(max_sv)
                
                # Mean singular value
                mean_sv = S.mean().item()
                mean_singular_values.append(mean_sv)
                
                # Effective rank: number of singular values above threshold
                threshold_value = max_sv * threshold
                effective_rank = (S > threshold_value).sum().item()
                effective_ranks.append(effective_rank)
                
                # Significant singular values (above 1% of max)
                significant_count = (S > threshold_value).sum().item()
                significant_singular_counts.append(significant_count)
                
            except RuntimeError:
                continue
    
    num_layers = max(len(ranks), 1)
    
    return {
        'avg_effective_rank': sum(effective_ranks) / num_layers if effective_ranks else 0.0,
        'avg_max_singular_value': sum(max_singular_values) / num_layers if max_singular_values else 0.0,
        'avg_mean_singular_value': sum(mean_singular_values) / num_layers if mean_singular_values else 0.0,
        'avg_rank': sum(ranks) / num_layers if ranks else 0.0,
        'avg_significant_singular_values': sum(significant_singular_counts) / num_layers if significant_singular_counts else 0.0,
    }

def calculate_accuracy(model, dataloader, device):
    """Calculate accuracy on a dataset."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for binary_tensor, digit_label in dataloader:
            binary_tensor = binary_tensor.to(device)
            digit_label = digit_label.to(device)
            outputs = model(binary_tensor)
            _, predicted = torch.max(outputs.data, 1)
            total += digit_label.size(0)
            correct += (predicted == digit_label).sum().item()
    model.train()
    return 100.0 * correct / total

def update_plot(epochs, train_losses, val_losses, train_accuracies, val_accuracies, 
                spectral_entropies=None, svd_metrics=None, plot_file="training_stats.png"):
    """Update the training statistics plot."""
    has_svd = svd_metrics is not None and len(svd_metrics) > 0
    has_entropy = spectral_entropies is not None and len(spectral_entropies) > 0
    
    # Determine number of subplots
    num_plots = 2
    if has_entropy:
        num_plots += 1
    if has_svd:
        num_plots += 3  # Effective rank, max singular value, mean singular value
    
    if num_plots > 2:
        plt.figure(figsize=(6 * min(num_plots, 3), 5 * ((num_plots + 2) // 3)))
    else:
        plt.figure(figsize=(12, 5))
    
    plot_idx = 1
    
    # Plot losses
    plt.subplot((num_plots + 2) // 3, 3, plot_idx)
    plt.plot(epochs, train_losses, label='Training Loss', color='blue', linewidth=2)
    plt.plot(epochs, val_losses, label='Validation Loss', color='red', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plot_idx += 1
    
    # Plot accuracies
    plt.subplot((num_plots + 2) // 3, 3, plot_idx)
    plt.plot(epochs, train_accuracies, label='Training Accuracy', color='blue', linewidth=2)
    plt.plot(epochs, val_accuracies, label='Validation Accuracy', color='red', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plot_idx += 1
    
    # Plot spectral entropy (complexity)
    if has_entropy:
        plt.subplot((num_plots + 2) // 3, 3, plot_idx)
        plt.plot(epochs, spectral_entropies, label='Spectral Entropy', color='green', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Spectral Entropy', fontsize=12)
        plt.title('Network Complexity (Spectral Entropy)', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_idx += 1
    
    # Plot SVD metrics
    if has_svd:
        # Ensure epochs and svd_metrics have the same length
        min_len = min(len(epochs), len(svd_metrics))
        epochs_svd = epochs[:min_len]
        svd_metrics_sliced = svd_metrics[:min_len]
        
        # Extract metrics
        effective_ranks = [m['avg_effective_rank'] for m in svd_metrics_sliced]
        max_singular_values = [m['avg_max_singular_value'] for m in svd_metrics_sliced]
        mean_singular_values = [m['avg_mean_singular_value'] for m in svd_metrics_sliced]
        ranks = [m['avg_rank'] for m in svd_metrics_sliced]
        
        # Effective rank
        plt.subplot((num_plots + 2) // 3, 3, plot_idx)
        plt.plot(epochs_svd, effective_ranks, label='Effective Rank', color='purple', linewidth=2)
        plt.plot(epochs_svd, ranks, label='Full Rank', color='orange', linewidth=2, linestyle='--', alpha=0.7)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Rank', fontsize=12)
        plt.title('Weight Matrix Rank', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_idx += 1
        
        # Max singular value
        plt.subplot((num_plots + 2) // 3, 3, plot_idx)
        plt.plot(epochs_svd, max_singular_values, label='Max Singular Value', color='coral', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Singular Value', fontsize=12)
        plt.title('Maximum Singular Value', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_idx += 1
        
        # Mean singular value
        plt.subplot((num_plots + 2) // 3, 3, plot_idx)
        plt.plot(epochs_svd, mean_singular_values, label='Mean Singular Value', color='teal', linewidth=2)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Singular Value', fontsize=12)
        plt.title('Mean Singular Value', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_idx += 1
    
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()

def main():
    print(colored("=" * 60, "cyan"))
    print(colored("Pi Digits Neural Network Training", "cyan", attrs=['bold']))
    print(colored("=" * 60, "cyan"))
    
    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(colored(f"Using device: {device}", "green"))
    if torch.cuda.is_available():
        print(colored(f"GPU: {torch.cuda.get_device_name(0)}", "green"))
        print(colored(f"CUDA Version: {torch.version.cuda}", "green"))
    
    # Load data
    train_binary, train_digits, val_binary, val_digits = load_data(
        CSV_FILE, TRAIN_SIZE, VAL_SIZE
    )
    
    # Create datasets
    train_dataset = PiDigitsDataset(train_binary, train_digits)
    val_dataset = PiDigitsDataset(val_binary, val_digits)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Initialize model
    print(colored("\nInitializing neural network...", "yellow"))
    model = PiPredictor(
        input_size=N,  # Binary string length
        hidden_size=HIDDEN_SIZE,
        num_residual_blocks=NUM_RESIDUAL_BLOCKS,
        output_size=OUTPUT_SIZE,
        dropout_rate=DROPOUT_RATE
    )
    model = model.to(device)
    print(colored(f"Model architecture:", "green"))
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(colored(f"Total parameters: {total_params:,}", "green"))
    print(colored(f"Trainable parameters: {trainable_params:,}", "green"))
    
    # Loss with label smoothing and optimizer
    criterion = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    
    # OneCycle LR scheduler
    steps_per_epoch = len(train_loader)
    total_steps = NUM_EPOCHS * steps_per_epoch
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=total_steps,
        pct_start=0.1,  # 10% warmup
        anneal_strategy='cos'
    )
    print(colored(f"Using OneCycle LR scheduler (max_lr={LEARNING_RATE}, total_steps={total_steps:,})", "green"))
    print(colored(f"Spectral entropy penalty weight: {SPECTRAL_ENTROPY_WEIGHT}", "green"))
    print(colored(f"Spectral entropy regularization frequency: every {SPECTRAL_ENTROPY_FREQUENCY} batches", "green"))
    
    # Training tracking
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    spectral_entropies = []  # Track complexity over time
    svd_metrics_list = []  # Track SVD metrics over time
    epochs_list = []
    
    print(colored(f"\nStarting training for {NUM_EPOCHS:,} epochs...", "cyan"))
    print(colored(f"Plot will be updated every {PLOT_UPDATE_INTERVAL} epochs", "yellow"))
    print(colored("=" * 60, "cyan"))
    
    # Training loop
    batch_count = 0  # Track batch count for regularization frequency
    for epoch in range(1, NUM_EPOCHS + 1):
        # Training phase
        model.train()
        running_train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for binary_tensor, digit_label in train_loader:
            binary_tensor = binary_tensor.to(device)
            digit_label = digit_label.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(binary_tensor)
            loss = criterion(outputs, digit_label)
            
            # Add spectral entropy penalty (only every N batches)
            batch_count += 1
            if batch_count % SPECTRAL_ENTROPY_FREQUENCY == 0:
                spectral_penalty = spectral_entropy_penalty(model)
                total_loss = loss + SPECTRAL_ENTROPY_WEIGHT * spectral_penalty
            else:
                total_loss = loss
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            scheduler.step()  # Update learning rate
            
            # Statistics
            running_train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += digit_label.size(0)
            train_correct += (predicted == digit_label).sum().item()
        
        avg_train_loss = running_train_loss / len(train_loader)
        train_accuracy = 100.0 * train_correct / train_total
        
        # Compute spectral entropy and SVD metrics for tracking
        model.eval()
        with torch.no_grad():
            current_entropy = spectral_entropy_penalty(model)
            current_svd_metrics = compute_svd_metrics(model, threshold=SVD_EFFECTIVE_RANK_THRESHOLD)
        model.train()
        spectral_entropies.append(current_entropy.item())
        svd_metrics_list.append(current_svd_metrics)
        
        # Validation phase
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for binary_tensor, digit_label in val_loader:
                binary_tensor = binary_tensor.to(device)
                digit_label = digit_label.to(device)
                outputs = model(binary_tensor)
                loss = criterion(outputs, digit_label)
                running_val_loss += loss.item()
        
        avg_val_loss = running_val_loss / len(val_loader)
        val_accuracy = calculate_accuracy(model, val_loader, device)
        
        # Store statistics
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_accuracy)
        val_accuracies.append(val_accuracy)
        epochs_list.append(epoch)
        
        # Print progress
        if epoch % PRINT_INTERVAL == 0 or epoch == 1:
            current_lr = scheduler.get_last_lr()[0]
            current_entropy = spectral_entropies[-1] if spectral_entropies else 0.0
            if svd_metrics_list:
                current_svd = svd_metrics_list[-1]
                print(colored(
                    f"Epoch [{epoch:5d}/{NUM_EPOCHS}] | "
                    f"LR: {current_lr:.6f} | "
                    f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                    f"Train Acc: {train_accuracy:.2f}% | Val Acc: {val_accuracy:.2f}% | "
                    f"Entropy: {current_entropy:.4f} | "
                    f"Eff Rank: {current_svd['avg_effective_rank']:.1f} | "
                    f"Max SV: {current_svd['avg_max_singular_value']:.3f}",
                    "blue"
                ))
            else:
                print(colored(
                    f"Epoch [{epoch:5d}/{NUM_EPOCHS}] | "
                    f"LR: {current_lr:.6f} | "
                    f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
                    f"Train Acc: {train_accuracy:.2f}% | Val Acc: {val_accuracy:.2f}% | "
                    f"Spectral Entropy: {current_entropy:.4f}",
                    "blue"
                ))
        
        # Update plot
        if epoch % PLOT_UPDATE_INTERVAL == 0:
            update_plot(epochs_list, train_losses, val_losses, train_accuracies, 
                       val_accuracies, spectral_entropies, svd_metrics_list, PLOT_FILE)
    
    # Final plot update
    update_plot(epochs_list, train_losses, val_losses, train_accuracies, 
               val_accuracies, spectral_entropies, svd_metrics_list, PLOT_FILE)
    
    # Save model
    model_save_path = "pi_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
        'spectral_entropies': spectral_entropies,
        'svd_metrics': svd_metrics_list,
    }, model_save_path)
    print(colored(f"Model saved to {model_save_path}", "green"))
    
    print(colored("\n" + "=" * 60, "cyan"))
    print(colored("Training completed!", "green", attrs=['bold']))
    print(colored("=" * 60, "cyan"))
    print(colored(f"Final Training Accuracy: {train_accuracies[-1]:.2f}%", "green"))
    print(colored(f"Final Validation Accuracy: {val_accuracies[-1]:.2f}%", "green"))

if __name__ == "__main__":
    main()

