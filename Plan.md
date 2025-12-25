# WaveStack Execution Plan - Agent Instructions

## Project Context

You are helping implement WaveStack, a novel neural architecture that replaces transformer attention with three specialized computational lanes based on mathematical basis functions:
- **Trigonometric lane**: Semantic relationships
- **Polynomial lane**: Syntactic/hierarchical structure  
- **Wavelet lane**: Temporal patterns and transitions

**Key Innovation**: Natural mathematical specialization without explicit supervision, with full traceability of model decisions.

**Current Status**: Clean restart after previous lane collapse issues. Building from scratch with rigorous experimental validation.

---

## Phase 1: Architecture Implementation & Validation (Days 1-3)

### Objective
Implement core architecture and verify no immediate collapse on small-scale training.

### Tasks

#### 1.1 Project Setup
```bash
# Create project structure
mkdir -p wavestack/{models/lanes,training,evaluation,configs,experiments/logs}
cd wavestack

# Initialize git repo
git init
echo "*.pyc\n__pycache__/\n*.pt\n*.pth\nlogs/\ndata/" > .gitignore

# Create requirements.txt
cat > requirements.txt << EOF
torch>=2.0.0
numpy>=1.24.0
tiktoken>=0.5.0
tensorboard>=2.14.0
pyyaml>=6.0
tqdm>=4.66.0
datasets>=2.14.0
EOF

pip install -r requirements.txt
```

#### 1.2 Implement Lane Modules

**File: `models/lanes/trigonometric.py`**
```python
"""
Trigonometric Lane - handles semantic relationships via sin/cos transformations
Uses RoPE-style position encoding
"""

import torch
import torch.nn as nn
import math

class TrigonometricLane(nn.Module):
    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Layer norm
        self.norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, mask=None):
        """
        x: [batch, seq_len, hidden_dim]
        Returns: [batch, seq_len, hidden_dim]
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Apply sinusoidal transformation (key innovation)
        q = torch.sin(q)
        k = torch.cos(k)
        
        # Transpose for attention: [batch, num_heads, seq_len, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = torch.matmul(attn, v)  # [batch, num_heads, seq_len, head_dim]
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        
        # Final projection
        out = self.out_proj(out)
        out = self.dropout(out)
        
        # Residual + norm
        return self.norm(x + out)
```

**File: `models/lanes/polynomial.py`**
```python
"""
Polynomial Lane - handles hierarchical/syntactic structure via Chebyshev polynomials
Uses learned absolute position embeddings
"""

import torch
import torch.nn as nn

class PolynomialLane(nn.Module):
    def __init__(self, hidden_dim, poly_order=4, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.poly_order = poly_order
        
        # Chebyshev polynomial projections (one per order)
        self.poly_projs = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(poly_order + 1)
        ])
        
        # Combine polynomial outputs
        self.combine = nn.Linear(hidden_dim * (poly_order + 1), hidden_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
    def chebyshev_basis(self, x, order):
        """
        Compute Chebyshev polynomial of given order
        T_0(x) = 1
        T_1(x) = x
        T_n(x) = 2x*T_{n-1}(x) - T_{n-2}(x)
        """
        if order == 0:
            return torch.ones_like(x)
        elif order == 1:
            return x
        else:
            T_prev2 = torch.ones_like(x)
            T_prev1 = x
            for _ in range(2, order + 1):
                T_curr = 2 * x * T_prev1 - T_prev2
                T_prev2 = T_prev1
                T_prev1 = T_curr
            return T_prev1
    
    def forward(self, x, mask=None):
        """
        x: [batch, seq_len, hidden_dim]
        Returns: [batch, seq_len, hidden_dim]
        """
        # Apply Chebyshev polynomials of different orders
        poly_outputs = []
        for order, proj in enumerate(self.poly_projs):
            # Normalize x to [-1, 1] for Chebyshev stability
            x_norm = torch.tanh(x)
            
            # Apply Chebyshev basis element-wise
            poly_features = self.chebyshev_basis(x_norm, order)
            
            # Project
            poly_out = proj(poly_features)
            poly_outputs.append(poly_out)
        
        # Concatenate all polynomial orders
        combined = torch.cat(poly_outputs, dim=-1)
        
        # Combine and add residual
        out = self.combine(combined)
        out = self.norm1(x + out)
        
        # FFN with residual
        ffn_out = self.ffn(out)
        out = self.norm2(out + ffn_out)
        
        return out
```

**File: `models/lanes/wavelet.py`**
```python
"""
Wavelet Lane - handles temporal patterns via multi-scale convolutions
Position encoding implicit in receptive fields
1.5x parameter capacity vs other lanes
"""

import torch
import torch.nn as nn

class WaveletLane(nn.Module):
    def __init__(self, hidden_dim, num_scales=4, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        
        # Multi-scale dilated convolutions (wavelet-like decomposition)
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=hidden_dim,
                out_channels=hidden_dim // num_scales,
                kernel_size=3,
                padding='same',
                dilation=2**i
            ) for i in range(num_scales)
        ])
        
        # Combine multi-scale features
        self.combine = nn.Linear(hidden_dim, hidden_dim)
        
        # FFN (1.5x capacity via wider intermediate)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 6),  # 1.5x the typical 4x
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 6, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, mask=None):
        """
        x: [batch, seq_len, hidden_dim]
        Returns: [batch, seq_len, hidden_dim]
        """
        # Transpose for conv: [batch, hidden_dim, seq_len]
        x_t = x.transpose(1, 2)
        
        # Apply multi-scale convolutions
        scale_outputs = []
        for conv in self.convs:
            scale_out = conv(x_t)
            scale_out = torch.relu(scale_out)
            scale_outputs.append(scale_out)
        
        # Concatenate scales: [batch, hidden_dim, seq_len]
        multi_scale = torch.cat(scale_outputs, dim=1)
        
        # Transpose back: [batch, seq_len, hidden_dim]
        multi_scale = multi_scale.transpose(1, 2)
        
        # Combine and add residual
        out = self.combine(multi_scale)
        out = self.norm1(x + out)
        
        # FFN with residual
        ffn_out = self.ffn(out)
        out = self.norm2(out + ffn_out)
        
        return out
```

#### 1.3 Implement Mixing and Full Model

**File: `models/mixer.py`**
```python
"""
Cross-lane mixing mechanism with learned weights
"""

import torch
import torch.nn as nn

class LaneMixer(nn.Module):
    def __init__(self, trig_dim, poly_dim, wave_dim, output_dim):
        super().__init__()
        self.trig_dim = trig_dim
        self.poly_dim = poly_dim
        self.wave_dim = wave_dim
        self.output_dim = output_dim
        
        total_dim = trig_dim + poly_dim + wave_dim
        
        # Learned mixing weights
        self.mix_weights = nn.Parameter(torch.ones(3) / 3)  # Start equal
        
        # Projection to output dimension
        self.project = nn.Linear(total_dim, output_dim)
        
        # Back-projections to lane-specific dimensions
        self.to_trig = nn.Linear(output_dim, trig_dim)
        self.to_poly = nn.Linear(output_dim, poly_dim)
        self.to_wave = nn.Linear(output_dim, wave_dim)
        
    def forward(self, trig_out, poly_out, wave_out):
        """
        Mix lane outputs and project back to lane-specific dimensions
        
        Returns: (trig_next, poly_next, wave_next, mixed)
        """
        # Normalize mixing weights
        weights = torch.softmax(self.mix_weights, dim=0)
        
        # Weight each lane
        trig_weighted = weights[0] * trig_out
        poly_weighted = weights[1] * poly_out
        wave_weighted = weights[2] * wave_out
        
        # Concatenate
        concatenated = torch.cat([trig_weighted, poly_weighted, wave_weighted], dim=-1)
        
        # Project to shared dimension
        mixed = self.project(concatenated)
        
        # Project back to lane-specific dimensions for next layer
        trig_next = self.to_trig(mixed)
        poly_next = self.to_poly(mixed)
        wave_next = self.to_wave(mixed)
        
        return trig_next, poly_next, wave_next, mixed
```

**File: `models/wavestack.py`**
```python
"""
Full WaveStack model with three-lane architecture
"""

import torch
import torch.nn as nn
from .lanes.trigonometric import TrigonometricLane
from .lanes.polynomial import PolynomialLane
from .lanes.wavelet import WaveletLane
from .mixer import LaneMixer

class WaveStackLayer(nn.Module):
    def __init__(self, trig_dim, poly_dim, wave_dim, mixing_freq=1, layer_idx=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.mixing_freq = mixing_freq
        
        # Three lanes
        self.trig_lane = TrigonometricLane(trig_dim)
        self.poly_lane = PolynomialLane(poly_dim)
        self.wave_lane = WaveletLane(wave_dim)
        
        # Mixer (if this layer mixes)
        self.should_mix = (layer_idx % mixing_freq == 0)
        if self.should_mix:
            self.mixer = LaneMixer(trig_dim, poly_dim, wave_dim, trig_dim)
        
    def forward(self, trig_in, poly_in, wave_in, mask=None):
        # Process through each lane (with lane-preserving residuals)
        trig_out = self.trig_lane(trig_in, mask)
        poly_out = self.poly_lane(poly_in, mask)
        wave_out = self.wave_lane(wave_in, mask)
        
        # Mix if appropriate
        if self.should_mix:
            trig_next, poly_next, wave_next, mixed = self.mixer(trig_out, poly_out, wave_out)
            return trig_next, poly_next, wave_next, mixed
        else:
            # No mixing, pass through directly
            return trig_out, poly_out, wave_out, None


class WaveStack(nn.Module):
    def __init__(self, vocab_size, trig_dim, poly_dim, wave_dim, num_layers, 
                 max_seq_len=2048, mixing_freq=1, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.trig_dim = trig_dim
        self.poly_dim = poly_dim
        self.wave_dim = wave_dim
        self.num_layers = num_layers
        
        # Token embeddings (shared across lanes initially)
        self.token_embed = nn.Embedding(vocab_size, trig_dim + poly_dim + wave_dim)
        
        # Lane-specific position encodings
        self.trig_pos_embed = nn.Embedding(max_seq_len, trig_dim)  # Learned (will use RoPE in trig lane)
        self.poly_pos_embed = nn.Embedding(max_seq_len, poly_dim)  # Learned absolute
        # Wavelet: no explicit position encoding (implicit in convolutions)
        
        # WaveStack layers
        self.layers = nn.ModuleList([
            WaveStackLayer(trig_dim, poly_dim, wave_dim, mixing_freq, layer_idx=i)
            for i in range(num_layers)
        ])
        
        # Output head
        total_dim = trig_dim + poly_dim + wave_dim
        self.output_norm = nn.LayerNorm(total_dim)
        self.output_proj = nn.Linear(total_dim, vocab_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Orthogonal initialization for lane separation"""
        # Different seeds per lane type
        for name, param in self.named_parameters():
            if 'trig' in name and 'weight' in name:
                torch.manual_seed(42)
                nn.init.orthogonal_(param) if param.dim() >= 2 else nn.init.normal_(param, std=0.02)
            elif 'poly' in name and 'weight' in name:
                torch.manual_seed(43)
                nn.init.orthogonal_(param) if param.dim() >= 2 else nn.init.normal_(param, std=0.02)
            elif 'wave' in name and 'weight' in name:
                torch.manual_seed(44)
                # Spectral initialization for wavelets
                nn.init.orthogonal_(param) if param.dim() >= 2 else nn.init.normal_(param, std=0.02)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        # Small mixer weights initially
        for layer in self.layers:
            if layer.should_mix:
                nn.init.constant_(layer.mixer.mix_weights, 0.0)  # Will be softmaxed to 1/3 each
    
    def forward(self, input_ids, mask=None):
        """
        input_ids: [batch, seq_len]
        Returns: logits [batch, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        token_embeds = self.token_embed(input_ids)
        token_embeds = self.dropout(token_embeds)
        
        # Split into lane-specific inputs
        trig_in = token_embeds[:, :, :self.trig_dim]
        poly_in = token_embeds[:, :, self.trig_dim:self.trig_dim+self.poly_dim]
        wave_in = token_embeds[:, :, self.trig_dim+self.poly_dim:]
        
        # Add position encodings
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        trig_in = trig_in + self.trig_pos_embed(positions)
        poly_in = poly_in + self.poly_pos_embed(positions)
        # wave_in: no explicit position encoding
        
        # Process through layers
        for layer in self.layers:
            trig_in, poly_in, wave_in, mixed = layer(trig_in, poly_in, wave_in, mask)
        
        # Concatenate final lane outputs
        final_out = torch.cat([trig_in, poly_in, wave_in], dim=-1)
        final_out = self.output_norm(final_out)
        
        # Project to vocabulary
        logits = self.output_proj(final_out)
        
        return logits
    
    def get_lane_activations(self):
        """Return activation statistics for each lane (for metrics)"""
        # TODO: Implement activation tracking
        pass
```

#### 1.4 Implement Metrics

**File: `training/metrics.py`**
```python
"""
Comprehensive metrics for WaveStack evaluation
"""

import torch
import numpy as np
from scipy.stats import entropy

class WaveStackMetrics:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.lane_activations = {'trig': [], 'poly': [], 'wave': []}
        self.losses = []
        self.perplexities = []
    
    def update_lane_activations(self, trig_acts, poly_acts, wave_acts):
        """
        Track activation magnitudes per lane
        Acts are tensors of shape [batch, seq_len, hidden_dim]
        """
        self.lane_activations['trig'].append(trig_acts.detach().abs().mean().item())
        self.lane_activations['poly'].append(poly_acts.detach().abs().mean().item())
        self.lane_activations['wave'].append(wave_acts.detach().abs().mean().item())
    
    def update_loss(self, loss):
        self.losses.append(loss.item())
    
    def compute_perplexity(self):
        """Compute perplexity from recent losses"""
        if not self.losses:
            return float('inf')
        avg_loss = np.mean(self.losses[-100:])  # Last 100 steps
        return np.exp(avg_loss)
    
    def compute_lane_utilization_entropy(self):
        """
        H = -Σ(p_i * log(p_i))
        Target: > 0.95 (near-maximum of 1.099 for 3 lanes)
        """
        if not all(self.lane_activations.values()):
            return 0.0
        
        # Average activations per lane
        trig_avg = np.mean(self.lane_activations['trig'])
        poly_avg = np.mean(self.lane_activations['poly'])
        wave_avg = np.mean(self.lane_activations['wave'])
        
        # Compute proportions
        total = trig_avg + poly_avg + wave_avg
        if total == 0:
            return 0.0
        
        probs = np.array([trig_avg, poly_avg, wave_avg]) / total
        
        # Shannon entropy
        return entropy(probs, base=2)
    
    def compute_cross_lane_orthogonality(self, trig_out, poly_out, wave_out):
        """
        Cosine similarity between lane outputs
        Target: < 0.3 between any two lanes
        """
        # Flatten to vectors
        trig_flat = trig_out.flatten()
        poly_flat = poly_out.flatten()
        wave_flat = wave_out.flatten()
        
        # Compute cosine similarities
        cos = torch.nn.functional.cosine_similarity
        
        trig_poly = cos(trig_flat.unsqueeze(0), poly_flat.unsqueeze(0), dim=1).item()
        trig_wave = cos(trig_flat.unsqueeze(0), wave_flat.unsqueeze(0), dim=1).item()
        poly_wave = cos(poly_flat.unsqueeze(0), wave_flat.unsqueeze(0), dim=1).item()
        
        return {
            'trig_poly': abs(trig_poly),
            'trig_wave': abs(trig_wave),
            'poly_wave': abs(poly_wave),
            'max': max(abs(trig_poly), abs(trig_wave), abs(poly_wave))
        }
    
    def get_summary(self):
        """Return dict of all current metrics"""
        return {
            'perplexity': self.compute_perplexity(),
            'utilization_entropy': self.compute_lane_utilization_entropy(),
            'avg_loss': np.mean(self.losses[-100:]) if self.losses else 0.0,
            'lane_activations': {
                k: np.mean(v[-100:]) if v else 0.0 
                for k, v in self.lane_activations.items()
            }
        }
```

#### 1.5 Implement Training Loop

**File: `training/train.py`**
```python
"""
Main training loop for WaveStack Phase 1
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml
import os

from models.wavestack import WaveStack
from training.metrics import WaveStackMetrics
from training.data import get_dataloader

def train_phase1(config_path):
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model
    model = WaveStack(
        vocab_size=config['vocab_size'],
        trig_dim=config['trig_dim'],
        poly_dim=config['poly_dim'],
        wave_dim=config['wave_dim'],
        num_layers=config['num_layers'],
        max_seq_len=config['max_seq_len'],
        mixing_freq=config['mixing_freq'],
        dropout=config['dropout']
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        betas=(0.9, 0.95),
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
    def lr_schedule(step):
        warmup_steps = config['warmup_steps']
        if step < warmup_steps:
            return step / warmup_steps
        else:
            # Cosine decay
            progress = (step - warmup_steps) / (config['total_steps'] - warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
    
    # Data
    train_loader = get_dataloader(
        dataset_name=config['dataset'],
        split='train',
        batch_size=config['batch_size'],
        seq_len=config['max_seq_len'],
        num_workers=4
    )
    
    # Metrics
    metrics = WaveStackMetrics()
    writer = SummaryWriter(log_dir=f"experiments/logs/phase1_{config['run_name']}")
    
    # Training loop
    model.train()
    step = 0
    accumulation_steps = config['gradient_accumulation']
    
    print(f"Starting training for {config['total_steps']} steps...")
    
    pbar = tqdm(total=config['total_steps'])
    
    while step < config['total_steps']:
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            logits = model(input_ids)
            
            # Compute loss
            loss = nn.functional.cross_entropy(
                logits.view(-1, config['vocab_size']),
                labels.view(-1),
                ignore_index=-100
            )
            
            # Scale loss for gradient accumulation
            loss = loss / accumulation_steps
            loss.backward()
            
            # Update metrics
            metrics.update_loss(loss * accumulation_steps)
            
            # Gradient accumulation
            if (step + 1) % accumulation_steps == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
                
                # Optimizer step
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                # Log metrics every 100 steps
                if step % 100 == 0:
                    summary = metrics.get_summary()
                    writer.add_scalar('Loss/train', summary['avg_loss'], step)
                    writer.add_scalar('Perplexity/train', summary['perplexity'], step)
                    writer.add_scalar('Metrics/utilization_entropy', summary['utilization_entropy'], step)
                    writer.add_scalar('LR', scheduler.get_last_lr()[0], step)
                    
                    for lane, act in summary['lane_activations'].items():
                        writer.add_scalar(f'Activations/{lane}', act, step)
                    
                    pbar.set_postfix({
                        'loss': f"{summary['avg_loss']:.4f}",
                        'ppl': f"{summary['perplexity']:.2f}",
                        'H': f"{summary['utilization_entropy']:.3f}"
                    })
                
                # Checkpoint every 5k steps
                if step % 5000 == 0 and step > 0:
                    checkpoint = {
                        'step': step,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'config': config,
                        'metrics': metrics.get_summary()
                    }
                    os.makedirs(f"experiments/checkpoints/phase1_{config['run_name']}", exist_ok=True)
                    torch.save(
                        checkpoint,
                        f"experiments/checkpoints/phase1_{config['run_name']}/step_{step}.pt"
                    )
                    print(f"\nCheckpoint saved at step {step}")
            
            step += 1
            pbar.update(1)
            
            if step >= config['total_steps']:
                break
    
    pbar.close()
    writer.close()
    print("Training complete!")
    
    # Final checkpoint
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'metrics': metrics.get_summary()
    }
    torch.save(
        checkpoint,
        f"experiments/checkpoints/phase1_{config['run_name']}/final.pt"
    )
    
    return model, metrics

if __name__ == '__main__':
    train_phase1('configs/phase1.yaml')
```

**File: `training/data.py`**
```python
"""
Data loading utilities for FineWeb-Edu
"""

import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import tiktoken

class FineWebDataset(Dataset):
    def __init__(self, split='train', seq_len=2048, num_samples=1_000_000):
        """
        split: 'train' or 'validation'
        seq_len: sequence length for training
        num_samples: number of sequences to use (for Phase 1, use small subset)
        """
        self.seq_len = seq_len
        self.tokenizer = tiktoken.get_encoding("gpt2")
        
        # Load FineWeb-Edu
        print(f"Loading FineWeb-Edu {split} split...")
        # For Phase 1, use sample-10BT
        dataset = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split=split,
            streaming=False
        )
        
        # Take subset for Phase 1
        if num_samples:
            dataset = dataset.select(range(min(num_samples, len(dataset))))
        
        # Tokenize all texts
        print("Tokenizing...")
        self.tokens = []
        for example in dataset:
            text = example['text']
            tokens = self.tokenizer.encode(text, allowed_special={'<|endoftext|>'})
            self.tokens.extend(tokens)
            
            # Stop if we have enough tokens
            if len(self.tokens) > num_samples * seq_len:
                break
        
        print(f"Loaded {len(self.tokens):,} tokens")
    
    def __len__(self):
        return len(self.tokens) // self.seq_len
    
    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1  # +1 for label
        
        chunk = self.tokens[start:end]
        
        # Pad if necessary
        if len(chunk) < self.seq_len + 1:
            chunk = chunk + [self.tokenizer.eot_token] * (self.seq_len + 1 - len(chunk))
        
        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        labels = torch.tensor(chunk[1:], dtype=torch.long)
        
        return {
            'input_ids': input_ids,
            'labels': labels
        }

def get_dataloader(dataset_name, split, batch_size, seq_len, num_workers=4):
    """Get dataloader for training/validation"""
    # For Phase 1, use small subset
    num_samples = 10_000 if split == 'train' else 1_000
    
    dataset = FineWebDataset(
        split=split,
        seq_len=seq_len,
        num_samples=num_samples
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True
    )
```

#### 1.6 Create Configuration

**File: `configs/phase1.yaml`**
```yaml
# Phase 1: Architecture Validation
# 50M parameters, 1B tokens

run_name: "validation_50m"

# Model architecture
vocab_size: 50257  # GPT-2 tokenizer
trig_dim: 128
poly_dim: 128
wave_dim: 192  # 1.5x capacity
num_layers: 6
max_seq_len: 2048
mixing_freq: 1  # Mix every layer
dropout: 0.1

# Training
batch_size: 32
gradient_accumulation: 4  # Effective batch size: 128
learning_rate: 3e-4
warmup_steps: 2000
total_steps: 50000
weight_decay: 0.1
gradient_clip: 1.0

# Data
dataset: "fineweb-edu"
```

#### 1.7 Run Phase 1 Training

```bash
# From wavestack/ directory
python training/train.py
```

### Success Criteria for Phase 1

After training completes, verify:
- [ ] Training completed without NaN losses
- [ ] All three lanes received gradients (check TensorBoard)
- [ ] Lane Utilization Entropy > 0.7
- [ ] Loss decreased monotonically
- [ ] Final perplexity < 100 (reasonable for small model)

### Decision Point

**If success criteria met**: Proceed to Phase 2
**If not met**: Debug architecture, check for:
- Gradient flow issues (vanishing/exploding)
- Lane collapse (one lane dominates activations)
- Data loading problems
- Hyperparameter misconfigurations

---

## Phase 2: Small-Scale Validation (Week 1-2)

### Objective
Demonstrate natural specialization at 150M parameter scale

### Tasks

#### 2.1 Scale Up Architecture

**File: `configs/phase2.yaml`**
```yaml
run_name: "specialization_150m"

vocab_size: 50257
trig_dim: 192
poly_dim: 192
wave_dim: 288  # 1.5x
num_layers: 12
max_seq_len: 2048
mixing_freq: 1
dropout: 0.1

batch_size: 64
gradient_accumulation: 8  # Effective: 512
learning_rate: 2e-4
warmup_steps: 5000
total_steps: 200000
weight_decay: 0.1
gradient_clip: 1.0

dataset: "fineweb-edu"
```

#### 2.2 Implement Advanced Metrics

**Add to `training/metrics.py`:**

```python
def compute_lane_specialization_index(self, diagnostic_results):
    """
    LSI = performance_on_native_task / avg_performance_on_other_tasks
    Target: > 2.0 for each lane
    
    diagnostic_results: dict with keys like 'trig_semantic', 'poly_syntax', 'wave_boundary'
    """
    # Compute LSI for each lane
    lsi = {}
    
    # Trigonometric lane: semantic tasks
    trig_native = diagnostic_results['trig_semantic']
    trig_others = (diagnostic_results['poly_semantic'] + diagnostic_results['wave_semantic']) / 2
    lsi['trig'] = trig_native / trig_others if trig_others > 0 else 0
    
    # Polynomial lane: syntax tasks  
    poly_native = diagnostic_results['poly_syntax']
    poly_others = (diagnostic_results['trig_syntax'] + diagnostic_results['wave_syntax']) / 2
    lsi['poly'] = poly_native / poly_others if poly_others > 0 else 0
    
    # Wavelet lane: boundary detection
    wave_native = diagnostic_results['wave_boundary']
    wave_others = (diagnostic_results['trig_boundary'] + diagnostic_results['poly_boundary']) / 2
    lsi['wave'] = wave_native / wave_others if wave_others > 0 else 0
    
    return lsi
```

#### 2.3 Create Diagnostic Test Suite

**File: `evaluation/diagnostics.py`**
```python
"""
Diagnostic tests to measure lane specialization
"""

import torch
from datasets import load_dataset

class DiagnosticSuite:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def run_all_tests(self):
        """Run complete diagnostic suite"""
        results = {}
        
        # Syntax tests (polynomial lane should excel)
        results['syntax'] = self.test_syntax()
        
        # Semantic tests (trigonometric lane should excel)
        results['semantic'] = self.test_semantics()
        
        # Boundary tests (wavelet lane should excel)
        results['boundary'] = self.test_boundaries()
        
        return results
    
    def test_syntax(self):
        """Test syntactic understanding using BLiMP-like examples"""
        # TODO: Implement subject-verb agreement tests
        # TODO: Implement nested dependency tests
        # Return accuracy per lane
        pass
    
    def test_semantics(self):
        """Test semantic understanding"""
        # TODO: Implement semantic similarity tests
        # TODO: Implement analogy tests
        # Return accuracy per lane
        pass
    
    def test_boundaries(self):
        """Test boundary detection"""
        # TODO: Implement sentence boundary prediction
        # TODO: Implement topic shift detection
        # Return accuracy per lane
        pass
```

#### 2.4 Run Phase 2 Training

```bash
python training/train.py --config configs/phase2.yaml
```

### Success Criteria for Phase 2

- [ ] Lane Utilization Entropy > 0.95
- [ ] LSI > 2.0 for each lane on native tasks
- [ ] Clear interpretable specialization patterns in diagnostics
- [ ] No manual intervention needed to prevent collapse
- [ ] Perplexity continues to decrease smoothly

### Deliverables

1. Trained 150M model with checkpoints
2. Complete specialization analysis report
3. Diagnostic test results showing lane-specific strengths

---

## Phase 3: Baseline Comparison (Week 2-4)

### Objective
Validate competitive performance with transformers

### Tasks

#### 3.1 Implement Transformer Baseline

**File: `models/transformer.py`**
```python
"""
Standard transformer baseline for comparison
Match WaveStack parameter count (~350M)
"""

import torch
import torch.nn as nn

class TransformerBaseline(nn.Module):
    def __init__(self, vocab_size, hidden_dim=512, num_layers=18, num_heads=8, max_seq_len=2048):
        super().__init__()
        # Standard GPT-2 style architecture
        # TODO: Implement
        pass
```

#### 3.2 Configuration for Both Models

**File: `configs/phase3_wavestack.yaml`**
```yaml
run_name: "comparison_350m_wavestack"

vocab_size: 50257
trig_dim: 256
poly_dim: 256
wave_dim: 384
num_layers: 18
max_seq_len: 2048
mixing_freq: 1
dropout: 0.1

batch_size: 128
gradient_accumulation: 16
learning_rate: 1e-4
warmup_steps: 10000
total_steps: 500000
weight_decay: 0.1
gradient_clip: 1.0

dataset: "fineweb-edu"
```

**File: `configs/phase3_transformer.yaml`**
```yaml
run_name: "comparison_350m_transformer"

vocab_size: 50257
hidden_dim: 512
num_layers: 18
num_heads: 8
max_seq_len: 2048
dropout: 0.1

# Match WaveStack training exactly
batch_size: 128
gradient_accumulation: 16
learning_rate: 1e-4
warmup_steps: 10000
total_steps: 500000
weight_decay: 0.1
gradient_clip: 1.0

dataset: "fineweb-edu"
```

#### 3.3 Run Parallel Training

```bash
# Terminal 1: WaveStack
python training/train.py --config configs/phase3_wavestack.yaml

# Terminal 2: Transformer baseline
python training/train.py --config configs/phase3_transformer.yaml --model transformer
```

#### 3.4 Comprehensive Evaluation

**File: `evaluation/compare.py`**
```python
"""
Compare WaveStack vs Transformer baseline
"""

def compare_models(wavestack_checkpoint, transformer_checkpoint):
    """
    Run comprehensive comparison:
    - Perplexity on FineWeb-Edu holdout
    - Perplexity on WikiText-103
    - Diagnostic test suite
    - Attribution analysis (WaveStack only)
    - Generation quality samples
    """
    # TODO: Implement full comparison
    pass
```

### Success Criteria for Phase 3

- [ ] WaveStack perplexity within 10% of transformer
- [ ] WaveStack maintains all specialization metrics
- [ ] Clear attribution story demonstrated
- [ ] Traceability advantage documented

### Deliverables

1. Both trained models (350M params each)
2. Comprehensive comparison report
3. Attribution case studies
4. Publication-ready figures

---

## Monitoring & Debugging

### Key Metrics to Watch

**Every 100 steps:**
- Training loss (should decrease smoothly)
- Lane Utilization Entropy (target: >0.95)
- Individual lane activations (should be balanced)
- Learning rate

**Every checkpoint (5k steps):**
- Validation perplexity
- Cross-lane orthogonality
- Gradient magnitudes per lane
- Memory usage

### Warning Signs

**Lane Collapse Indicators:**
- Utilization entropy drops below 0.7
- One lane's activations >>2x others
- Gradient flow concentrated in single lane

**Training Instability:**
- Loss spikes suddenly
- NaN in any metric
- Exploding gradients despite clipping

**Data Issues:**
- Loss not decreasing after 1000 steps
- Perplexity >500 for 50M model
- Extremely fast or slow steps (data loading problem)

### Debug Commands

```bash
# Monitor training
tensorboard --logdir experiments/logs

# Check checkpoint
python -c "import torch; print(torch.load('path/to/checkpoint.pt').keys())"

# Inspect model
python -c "from models.wavestack import WaveStack; m = WaveStack(...); print(sum(p.numel() for p in m.parameters()))"

# Test data loading
python -c "from training.data import get_dataloader; dl = get_dataloader('fineweb-edu', 'train', 32, 2048); print(next(iter(dl)))"
```

---

## Final Checklist Before Starting

- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] FineWeb-Edu accessible (test download small sample)
- [ ] GPU/MPS working (`python -c "import torch; print(torch.backends.mps.is_available())"`)
- [ ] Git repo initialized with .gitignore
- [ ] TensorBoard accessible
- [ ] Sufficient disk space (~50GB for data + checkpoints)
- [ ] Phase 1 config file created
- [ ] All code files in place

---

## Quick Reference

**Parameter counts:**
- Phase 1: ~50M (trig:128, poly:128, wave:192, 6 layers)
- Phase 2: ~150M (trig:192, poly:192, wave:288, 12 layers)  
- Phase 3: ~350M (trig:256, poly:256, wave:384, 18 layers)

**Expected training times (M1 Max):**
- Phase 1: 1-2 days
- Phase 2: 1 week
- Phase 3: 2-3 weeks

**Key metrics targets:**
- Lane Utilization Entropy: >0.95
- Lane Specialization Index: >2.0 per lane
- Cross-lane orthogonality: <0.3
- Perplexity vs baseline: within 10%

---

This execution plan should enable an agent to implement and run the full WaveStack experiment. Start with Phase 1 and validate success criteria before proceeding.