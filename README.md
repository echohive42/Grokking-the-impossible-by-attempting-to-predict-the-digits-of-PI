# Predicting Digits of Pi

An experimental machine learning project that attempts to predict digits of Pi using a neural network. This project explores whether a deep learning model can learn patterns in the sequence of Pi digits by encoding digit positions as binary combination representations, using spectral entropy regularization 

**Key Feature**: This project implements **spectral entropy regularization** inspired by ["The Complexity Dynamics of Grokking"](https://github.com/brantondemoss/GrokkingComplexity) by DeMoss et al. This regularization method encourages the model to find minimal, compressible representations by penalizing weight matrices with high spectral entropy, potentially leading to better generalization.

## Overview

This project implements a novel approach to predicting Pi digits by:
1. Converting raw Pi digits into structured CSV format
2. Encoding digit positions as binary strings using mathematical combinations
3. Training a deep residual neural network with spectral entropy regularization to predict the next digit based on position encoding

The core hypothesis is that by representing positions as unique binary combinations (C(20,10) = 184,756 combinations), the model might discover patterns in how Pi digits relate to their positions. The spectral entropy regularization encourages the model to learn simpler, more generalizable representations by penalizing configurations where many singular values of the weight matrices contribute to the outcome, seeking lower-rank solutions that capture the essence of the problem rather than memorizing it.

## Project Structure

```
.
├── digits.txt                    # Raw Pi digits file (input)
├── convert_digits_to_csv.py      # Converts digits.txt to position-based CSV
├── pi_digits.csv                 # Output: position and digit value pairs
├── convert_to_combination_csv.py # Converts positions to binary combination encoding
├── pi_digits_combinations.csv    # Output: binary strings and digit values
├── train_pi_model.py             # Main training script for the neural network
├── pi_model.pth                  # Trained model checkpoint
├── training_stats.png            # Training/validation loss and accuracy plots
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## How It Works

### Step 1: Digit Conversion (`convert_digits_to_csv.py`)

Converts raw Pi digits from `digits.txt` into a structured CSV format:
- Reads digits from `digits.txt`
- Removes the "3." prefix if present
- Creates `pi_digits.csv` with columns: `position`, `value`
- Each row represents one decimal digit with its position in the sequence

**Usage:**
```bash
python convert_digits_to_csv.py
```

### Step 2: Combination Encoding (`convert_to_combination_csv.py`)

Maps each digit position to a unique binary string representation using mathematical combinations:
- Uses C(20,10) = 184,756 unique combinations
- Each position is mapped to a combination index
- The combination is converted to a 20-bit binary string (10 ones, 10 zeros)
- Creates `pi_digits_combinations.csv` with columns: `combination_binary`, `digit_value`

**Configuration:**
- `N = 20`: Total number of items
- `K = 10`: Number of items to choose
- This creates 184,756 unique binary patterns

**Usage:**
```bash
python convert_to_combination_csv.py
```

### Step 3: Model Training (`train_pi_model.py`)

Trains a deep residual neural network to predict Pi digits:

**Architecture:**
- **Input**: 20-bit binary string (from combination encoding)
- **Hidden Layers**: 1024 units with 7 residual blocks
- **Output**: 10 classes (digits 0-9)
- **Activation**: GELU with LayerNorm
- **Regularization**: Dropout (15%), label smoothing (5%), and spectral entropy penalty

**Training Features:**
- AdamW optimizer with weight decay
- OneCycle learning rate scheduler
- Label smoothing for better generalization
- Spectral entropy regularization (inspired by "Complexity Dynamics of Grokking" by DeMoss et al.)
- Real-time training statistics visualization with complexity metrics
- Model checkpointing

**Configuration:**
- `TRAIN_SIZE = 10000`: Training samples
- `VAL_SIZE = 1000`: Validation samples
- `BATCH_SIZE = 128`: Batch size
- `NUM_EPOCHS = 100000`: Maximum training epochs
- `HIDDEN_SIZE = 1024`: Hidden layer size
- `NUM_RESIDUAL_BLOCKS = 7`: Number of residual blocks
- `SPECTRAL_ENTROPY_WEIGHT = 0.001`: Weight for spectral entropy penalty
- `SPECTRAL_ENTROPY_FREQUENCY = 100`: Apply regularization every N batches

**Usage:**
```bash
python train_pi_model.py
```

The script will:
- Load data from `pi_digits_combinations.csv`
- Initialize the neural network
- Train for the specified number of epochs
- Track spectral entropy and SVD metrics (effective rank, singular values) throughout training
- Save the model to `pi_model.pth`
- Generate `training_stats.png` with loss, accuracy, and complexity metrics

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

**Dependencies:**
- `torch` - PyTorch for neural network training
- `numpy` - Numerical operations
- `termcolor` - Colored terminal output
- `matplotlib` - Plotting training statistics

## Workflow

1. **Prepare Input Data**: Place your Pi digits in `digits.txt` (one continuous string, optionally starting with "3.")

2. **Convert to CSV**: Run `convert_digits_to_csv.py` to create `pi_digits.csv`

3. **Encode Combinations**: Run `convert_to_combination_csv.py` to create `pi_digits_combinations.csv`

4. **Train Model**: Run `train_pi_model.py` to train the neural network

5. **Monitor Training**: Check `training_stats.png` for real-time training progress

## Model Architecture Details

The `PiPredictor` model uses a residual MLP architecture:

```
Input (20-bit binary) 
  ↓
Linear Projection (20 → 1024)
  ↓
[Residual Block 1] → [Residual Block 2] → ... → [Residual Block 7]
  ↓
LayerNorm
  ↓
Output Layer (1024 → 10)
  ↓
Softmax → Digit Prediction (0-9)
```

Each residual block contains:
- LayerNorm
- Linear layer → GELU → Dropout
- Linear layer → Dropout
- Residual connection

## Spectral Entropy Regularization

This project implements spectral entropy regularization inspired by the "Complexity Dynamics of Grokking" paper by DeMoss et al. This regularization method encourages the model to find a minimal representation of the data/solution via a spectral-entropy loss which penalizes configurations where many singular values of the weight matrices contribute to the outcome, whereas we are seeking a lower rank.

**How it works:**
- For each linear layer, computes the SVD (Singular Value Decomposition) of the weight matrix
- Calculates the Shannon entropy of the normalized singular value distribution
- Penalizes high entropy (spread-out singular values) to encourage low-rank structure
- Applied periodically during training (configurable via `SPECTRAL_ENTROPY_FREQUENCY`)

**What it measures:**
- **Spectral Entropy**: Complexity metric - lower entropy indicates more compressible, lower-rank representations
- **Effective Rank**: Number of significant singular values (above threshold)
- **Full Rank**: Theoretical maximum rank of weight matrices
- **Singular Values**: Maximum and mean singular values tracking weight matrix structure

**Benefits:**
- Encourages simpler, more compressible internal representations
- May improve generalization by favoring essential patterns over memorization
- Provides insights into network complexity dynamics during training
- Tracks how the model's internal structure evolves over time

The regularization is applied every N batches (default: 100) to balance effectiveness with computational cost, as SVD computation can be expensive for large matrices.

## Notes

- This is an experimental project exploring whether neural networks can learn patterns in Pi digits
- The combination encoding approach provides a unique way to represent positions
- The model attempts to memorize and generalize patterns in the digit sequence
- Results may vary depending on the amount of training data and model capacity
- **Important**: Pi digits are believed to be essentially random, so this is primarily an exploration of regularization techniques and complexity dynamics rather than a realistic prediction task

## Output Files

- `pi_digits.csv`: Position-based digit data
- `pi_digits_combinations.csv`: Binary-encoded digit data
- `pi_model.pth`: Trained model checkpoint (includes model weights, optimizer state, training history, spectral entropies, and SVD metrics)
- `training_stats.png`: Visualization of training/validation loss, accuracy, spectral entropy, and SVD metrics (effective rank, singular values) over epochs

