"""
Step 2e: Grid-Guided POI Prediction with Hierarchical Decoding

Key Innovation:
- Multi-task learning: Jointly predict Grid and POI
- Hierarchical decoding: Use Grid predictions to constrain POI search space
- Ablation study: Compare different guidance strategies

Strategy:
1. Coarse: Predict Top-K likely Grids (high accuracy, small search space)
2. Fine: Only select POIs within predicted Grids (spatially constrained)
3. Result: Better spatial consistency + reduced search space

Author: AI Assistant
Date: 2024-11-24
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import json
from collections import defaultdict
import argparse
from tqdm import tqdm

# ===================== Configuration =====================
parser = argparse.ArgumentParser(description='Grid-Guided POI Prediction')
parser.add_argument('--top_k_grid', type=int, default=10,
                   help='Number of top Grids to consider for guidance (default: 10)')
parser.add_argument('--grid_loss_weight', type=float, default=0.5,
                   help='Weight for Grid loss in multi-task learning (default: 0.5)')
parser.add_argument('--guidance_mode', type=str, default='hard',
                   choices=['none', 'soft', 'hard'],
                   help='Guidance strategy: none (baseline), soft (reweight), hard (mask)')
parser.add_argument('--lr', type=float, default=0.0001,
                   help='Learning rate (default: 0.0001)')
args = parser.parse_args()

TOP_K_GRID = args.top_k_grid
GRID_LOSS_WEIGHT = args.grid_loss_weight
GUIDANCE_MODE = args.guidance_mode
LEARNING_RATE = args.lr

print("=" * 80)
print("Grid-Guided POI Prediction - Step 2e")
print("=" * 80)
print(f"Configuration:")
print(f"  Top-K Grids for guidance: {TOP_K_GRID}")
print(f"  Grid loss weight: {GRID_LOSS_WEIGHT}")
print(f"  Guidance mode: {GUIDANCE_MODE}")
print(f"  Learning rate: {LEARNING_RATE}")
print("=" * 80)

# Intent list
INTENT_LIST = ['commute', 'dining', 'healthcare', 'other', 'recreation', 'residence', 'shopping', 'work']

# Load Grid mapping (Level 15)
print("\nLoading Grid mapping (Level 15)...")
with open('grid_mapping_level15.json', 'r') as f:
    grid_data = json.load(f)

poi_to_grid = {int(k): v for k, v in grid_data['poi_to_grid'].items()}
grid_profiles = grid_data['grid_profiles']

# Build Grid-to-POIs mapping (critical for guidance)
print("Building Grid-to-POIs mapping...")
grid_to_pois = defaultdict(list)
for poi_id, grid_id in poi_to_grid.items():
    grid_to_pois[grid_id].append(poi_id)

print(f"  Total Grids: {len(grid_to_pois)}")
print(f"  Avg POIs per Grid: {np.mean([len(pois) for pois in grid_to_pois.values()]):.1f}")

# Load category to intent mapping
print("\nLoading Intent mapping...")
with open('category_to_intent.json', 'r') as f:
    category_to_intent = json.load(f)

# Load data
print("\nLoading trajectory data...")

# Try different possible file locations
import os
possible_paths = [
    ('foursquare_tky.geo', 'foursquare_tky.dyna'),
    ('/root/Bigscity-LibCity/raw_data/foursquare_tky/foursquare_tky.geo',
     '/root/Bigscity-LibCity/raw_data/foursquare_tky/foursquare_tky.dyna'),
    ('./raw_data/foursquare_tky/foursquare_tky.geo',
     './raw_data/foursquare_tky/foursquare_tky.dyna')
]

geo_df, dyna_df = None, None
for geo_path, dyna_path in possible_paths:
    if os.path.exists(geo_path) and os.path.exists(dyna_path):
        try:
            geo_df = pd.read_csv(geo_path)
            dyna_df = pd.read_csv(dyna_path)
            print(f"  Loaded from: {geo_path}")
            break
        except:
            continue

if geo_df is None or dyna_df is None:
    raise FileNotFoundError("Could not find foursquare_tky.geo/dyna files!")

# Auto-detect column names FIRST
print(f"\nDetecting column names...")
print(f"  Available dyna columns: {list(dyna_df.columns)}")
print(f"  Available geo columns: {list(geo_df.columns)}")

# Robust column detection with error handling
if 'entity_id' in dyna_df.columns:
    user_col = 'entity_id'
elif 'user_id' in dyna_df.columns:
    user_col = 'user_id'
else:
    raise ValueError(f"Cannot find user column! Available: {list(dyna_df.columns)}")

if 'location' in dyna_df.columns:
    poi_col = 'location'
elif 'poi_id' in dyna_df.columns:
    poi_col = 'poi_id'
else:
    raise ValueError(f"Cannot find POI column! Available: {list(dyna_df.columns)}")

if 'time' in dyna_df.columns:
    time_col = 'time'
elif 'timestamp' in dyna_df.columns:
    time_col = 'timestamp'
else:
    raise ValueError(f"Cannot find time column! Available: {list(dyna_df.columns)}")

print(f"  Detected mapping: user={user_col}, poi={poi_col}, time={time_col}")

# Verify columns actually exist before using them
assert user_col in dyna_df.columns, f"{user_col} not in dyna_df!"
assert poi_col in dyna_df.columns, f"{poi_col} not in dyna_df!"
assert time_col in dyna_df.columns, f"{time_col} not in dyna_df!"

# Now print stats
print(f"\nDataset statistics:")
print(f"  POIs: {len(geo_df)}")
print(f"  Check-ins: {len(dyna_df)}")
print(f"  Users: {dyna_df[user_col].nunique()}")

# Build vocabularies
print("\nBuilding vocabularies...")

# POI vocab
poi_vocab = {'<PAD>': 0, '<UNK>': 1}
for poi_id in geo_df['geo_id'].unique():
    if poi_id not in poi_vocab:
        poi_vocab[poi_id] = len(poi_vocab)

# Grid vocab
grid_vocab = {'<PAD>': 0, '<UNK>': 1}
for grid_id in grid_profiles.keys():
    if grid_id not in grid_vocab:
        grid_vocab[grid_id] = len(grid_vocab)

# Intent vocab
intent_vocab = {'<PAD>': 0, '<UNK>': 1}
for intent in INTENT_LIST:
    if intent not in intent_vocab:
        intent_vocab[intent] = len(intent_vocab)

print(f"  POI vocab size: {len(poi_vocab)}")
print(f"  Grid vocab size: {len(grid_vocab)}")
print(f"  Intent vocab size: {len(intent_vocab)}")

# Map categories to intents
poi_id_to_category = dict(zip(geo_df['geo_id'], geo_df['type']))
poi_id_to_intent = {}
for poi_id, category in poi_id_to_category.items():
    intent = category_to_intent.get(category, 'other')
    poi_id_to_intent[poi_id] = intent

# Organize trajectories by user
print("\nOrganizing trajectories by user...")
user_trajectories = defaultdict(list)
for _, row in dyna_df.iterrows():
    user_id = row[user_col]
    poi_id = row[poi_col]

    # Get Grid and Intent
    grid_id = poi_to_grid.get(poi_id, '<UNK>')
    intent = poi_id_to_intent.get(poi_id, 'other')

    user_trajectories[user_id].append({
        'poi_id': poi_id,
        'grid_id': grid_id,
        'intent': intent,
        'timestamp': row[time_col]
    })

# Sort by timestamp
for user_id in user_trajectories:
    user_trajectories[user_id].sort(key=lambda x: x['timestamp'])

print(f"  Users with trajectories: {len(user_trajectories)}")

# User-level split
print("\nSplitting data (user-level, 72/8/20)...")
all_users = list(user_trajectories.keys())
train_users, temp_users = train_test_split(all_users, test_size=0.28, random_state=42)
val_users, test_users = train_test_split(temp_users, test_size=0.714, random_state=42)  # 0.714 * 0.28 ≈ 0.20

print(f"  Train users: {len(train_users)}")
print(f"  Val users: {len(val_users)}")
print(f"  Test users: {len(test_users)}")


# ===================== Dataset =====================
class GridGuidedPOIDataset(Dataset):
    """
    Dataset for Grid-Guided POI Prediction
    Returns: POI sequence, Grid sequence, Intent sequence, Intent dist, targets
    """
    def __init__(self, user_ids, user_trajectories, poi_vocab, grid_vocab, intent_vocab,
                 grid_profiles, max_len=20):
        self.sequences = []
        self.max_len = max_len
        self.poi_vocab = poi_vocab
        self.grid_vocab = grid_vocab
        self.intent_vocab = intent_vocab

        # Build sequences
        for user_id in user_ids:
            traj = user_trajectories[user_id]
            if len(traj) < 2:
                continue

            for i in range(1, len(traj)):
                seq_pois = [poi_vocab.get(t['poi_id'], poi_vocab['<UNK>'])
                           for t in traj[max(0, i - max_len):i]]
                seq_grids = [grid_vocab.get(t['grid_id'], grid_vocab['<UNK>'])
                            for t in traj[max(0, i - max_len):i]]
                seq_intents = [intent_vocab.get(t['intent'], intent_vocab['<UNK>'])
                              for t in traj[max(0, i - max_len):i]]

                target_poi = poi_vocab.get(traj[i]['poi_id'], poi_vocab['<UNK>'])
                target_grid = grid_vocab.get(traj[i]['grid_id'], grid_vocab['<UNK>'])
                target_intent = intent_vocab.get(traj[i]['intent'], intent_vocab['<UNK>'])

                # Compute user's intent distribution
                user_intent_counts = defaultdict(int)
                for t in traj[:i]:
                    user_intent_counts[t['intent']] += 1

                total = sum(user_intent_counts.values())
                intent_dist = [user_intent_counts.get(intent, 0) / total if total > 0 else 0.0
                              for intent in INTENT_LIST]

                if len(seq_pois) > 0 and target_poi != poi_vocab['<UNK>']:
                    self.sequences.append({
                        'poi_seq': seq_pois,
                        'grid_seq': seq_grids,
                        'intent_seq': seq_intents,
                        'intent_dist': intent_dist,
                        'target_poi': target_poi,
                        'target_grid': target_grid,
                        'target_intent': target_intent,
                        'seq_len': len(seq_pois)
                    })

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]

        # Padding
        poi_seq = seq['poi_seq'] + [self.poi_vocab['<PAD>']] * (self.max_len - len(seq['poi_seq']))
        grid_seq = seq['grid_seq'] + [self.grid_vocab['<PAD>']] * (self.max_len - len(seq['grid_seq']))
        intent_seq = seq['intent_seq'] + [self.intent_vocab['<PAD>']] * (self.max_len - len(seq['intent_seq']))

        return {
            'poi_seq': torch.LongTensor(poi_seq[-self.max_len:]),
            'grid_seq': torch.LongTensor(grid_seq[-self.max_len:]),
            'intent_seq': torch.LongTensor(intent_seq[-self.max_len:]),
            'intent_dist': torch.FloatTensor(seq['intent_dist']),
            'target_poi': torch.LongTensor([seq['target_poi']]),
            'target_grid': torch.LongTensor([seq['target_grid']]),
            'target_intent': torch.LongTensor([seq['target_intent']]),
            'seq_len': torch.LongTensor([seq['seq_len']])
        }


# Build datasets
print("\nBuilding datasets...")
train_dataset = GridGuidedPOIDataset(train_users, user_trajectories, poi_vocab, grid_vocab,
                                     intent_vocab, grid_profiles, max_len=20)
val_dataset = GridGuidedPOIDataset(val_users, user_trajectories, poi_vocab, grid_vocab,
                                   intent_vocab, grid_profiles, max_len=20)
test_dataset = GridGuidedPOIDataset(test_users, user_trajectories, poi_vocab, grid_vocab,
                                    intent_vocab, grid_profiles, max_len=20)

print(f"  Train sequences: {len(train_dataset)}")
print(f"  Val sequences: {len(val_dataset)}")
print(f"  Test sequences: {len(test_dataset)}")


# ===================== Model =====================
class GridGuidedPOIPredictor(nn.Module):
    """
    Grid-Guided POI Predictor with Multi-Task Learning

    Outputs:
    - poi_logits: [batch, num_pois] - POI prediction scores
    - grid_logits: [batch, num_grids] - Grid prediction scores (for guidance)
    - intent_logits: [batch, num_intents] - Intent prediction scores
    """
    def __init__(self, num_pois, num_grids, num_intents,
                 poi_dim=128, grid_dim=128, intent_dim=64, hidden_dim=256,
                 num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()

        # Embeddings
        self.poi_embedding = nn.Embedding(num_pois, poi_dim, padding_idx=0)
        self.grid_embedding = nn.Embedding(num_grids, grid_dim, padding_idx=0)
        self.intent_embedding = nn.Embedding(num_intents, intent_dim, padding_idx=0)

        # Intent distribution encoder
        self.intent_dist_encoder = nn.Sequential(
            nn.Linear(8, intent_dim),
            nn.ReLU(),
            nn.Linear(intent_dim, intent_dim)
        )

        # Fusion layer
        fused_dim = poi_dim + grid_dim + intent_dim * 2
        self.fusion = nn.Linear(fused_dim, hidden_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Multi-task heads
        self.poi_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_pois)
        )

        self.grid_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_grids)
        )

        self.intent_head = nn.Linear(hidden_dim, num_intents)

        self.dropout = nn.Dropout(dropout)

    def forward(self, poi_seq, grid_seq, intent_seq, intent_dist, seq_len):
        batch_size, seq_length = poi_seq.shape

        # Embeddings
        poi_emb = self.poi_embedding(poi_seq)
        grid_emb = self.grid_embedding(grid_seq)
        intent_emb = self.intent_embedding(intent_seq)

        # Intent distribution encoding
        intent_dist_emb = self.intent_dist_encoder(intent_dist)
        intent_dist_emb = intent_dist_emb.unsqueeze(1).expand(-1, seq_length, -1)

        # Fusion
        fused_emb = torch.cat([poi_emb, grid_emb, intent_emb, intent_dist_emb], dim=-1)
        fused_emb = self.fusion(fused_emb)
        fused_emb = self.dropout(fused_emb)

        # Mask padding
        # Ensure seq_len is 1D [batch_size]
        if seq_len.dim() == 0:
            seq_len = seq_len.unsqueeze(0)
        elif seq_len.dim() == 2:
            seq_len = seq_len.squeeze(1)

        mask = torch.arange(seq_length).expand(batch_size, seq_length).to(poi_seq.device)
        mask = mask >= seq_len.unsqueeze(1)

        # Transformer encoding
        encoded = self.transformer(fused_emb, src_key_padding_mask=mask)

        # Get last valid output
        last_idx = (seq_len - 1).clamp(min=0)
        last_output = encoded[torch.arange(batch_size), last_idx]

        # Multi-task outputs
        poi_logits = self.poi_head(last_output)
        grid_logits = self.grid_head(last_output)
        intent_logits = self.intent_head(last_output)

        return poi_logits, grid_logits, intent_logits


# Build model
print("\nBuilding model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device: {device}")

model = GridGuidedPOIPredictor(
    num_pois=len(poi_vocab),
    num_grids=len(grid_vocab),
    num_intents=len(intent_vocab),
    poi_dim=128,
    grid_dim=128,
    intent_dim=64,
    hidden_dim=256,
    num_heads=4,
    num_layers=2,
    dropout=0.1
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"  Total parameters: {total_params:,}")


# ===================== Training =====================
def train_epoch(model, dataloader, optimizer, criterion, device, grid_loss_weight):
    """Train for one epoch with multi-task learning"""
    model.train()
    total_loss = 0
    total_poi_loss = 0
    total_grid_loss = 0
    total_intent_loss = 0

    pbar = tqdm(dataloader, desc="Training", ncols=100)
    for batch in pbar:
        poi_seq = batch['poi_seq'].to(device)
        grid_seq = batch['grid_seq'].to(device)
        intent_seq = batch['intent_seq'].to(device)
        intent_dist = batch['intent_dist'].to(device)
        seq_len = batch['seq_len'].squeeze().to(device)

        target_poi = batch['target_poi'].squeeze().to(device)
        target_grid = batch['target_grid'].squeeze().to(device)
        target_intent = batch['target_intent'].squeeze().to(device)

        optimizer.zero_grad()

        # Forward
        poi_logits, grid_logits, intent_logits = model(poi_seq, grid_seq, intent_seq,
                                                        intent_dist, seq_len)

        # Multi-task loss
        loss_poi = criterion(poi_logits, target_poi)
        loss_grid = criterion(grid_logits, target_grid)
        loss_intent = criterion(intent_logits, target_intent)

        # Combined loss
        loss = loss_poi + grid_loss_weight * loss_grid + 0.3 * loss_intent

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        total_poi_loss += loss_poi.item()
        total_grid_loss += loss_grid.item()
        total_intent_loss += loss_intent.item()

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'poi': f'{loss_poi.item():.4f}',
            'grid': f'{loss_grid.item():.4f}'
        })

    n = len(dataloader)
    return {
        'loss': total_loss / n,
        'poi_loss': total_poi_loss / n,
        'grid_loss': total_grid_loss / n,
        'intent_loss': total_intent_loss / n
    }


def evaluate_with_guidance(model, dataloader, device, grid_to_pois, grid_vocab, poi_vocab,
                           top_k_grid=10, guidance_mode='hard', k_list=[1, 5, 10]):
    """
    Evaluate with Grid-Guided POI prediction (Vectorized)

    Guidance modes:
    - 'none': Baseline, no guidance (direct POI prediction)
    - 'soft': Soft guidance (boost scores of POIs in top-K Grids)
    - 'hard': Hard guidance (mask out POIs not in top-K Grids)
    """
    model.eval()

    # Build Grid ID to index mapping
    grid_id_to_idx = {grid_id: idx for grid_id, idx in grid_vocab.items()}
    poi_id_to_idx = {poi_id: idx for poi_id, idx in poi_vocab.items()}
    idx_to_grid_id = {idx: grid_id for grid_id, idx in grid_vocab.items()}

    # Pre-build Grid-to-POI matrix for vectorized operations
    # Shape: [num_grids, num_pois], value=1 if POI in Grid, 0 otherwise
    num_grids = len(grid_vocab)
    num_pois = len(poi_vocab)

    if guidance_mode != 'none':
        print(f"  Building Grid→POI matrix ({num_grids} x {num_pois})...")
        grid_poi_matrix = torch.zeros(num_grids, num_pois, dtype=torch.float32, device=device)

        for grid_id, poi_list in grid_to_pois.items():
            grid_idx = grid_id_to_idx.get(grid_id)
            if grid_idx is None:
                continue
            for poi_id in poi_list:
                poi_idx = poi_id_to_idx.get(poi_id)
                if poi_idx is not None:
                    grid_poi_matrix[grid_idx, poi_idx] = 1.0

        print(f"  Matrix built. Sparsity: {(grid_poi_matrix == 0).float().mean()*100:.1f}% zeros")

    results = {k: {'correct': 0, 'total': 0} for k in k_list}
    grid_acc = {'correct': 0, 'total': 0}

    pbar = tqdm(dataloader, desc=f"Evaluating ({guidance_mode})", ncols=100)
    with torch.no_grad():
        for batch in pbar:
            poi_seq = batch['poi_seq'].to(device)
            grid_seq = batch['grid_seq'].to(device)
            intent_seq = batch['intent_seq'].to(device)
            intent_dist = batch['intent_dist'].to(device)
            seq_len = batch['seq_len'].squeeze().to(device)

            target_poi = batch['target_poi'].squeeze().to(device)
            target_grid = batch['target_grid'].squeeze().to(device)

            # Forward
            poi_logits, grid_logits, intent_logits = model(poi_seq, grid_seq, intent_seq,
                                                            intent_dist, seq_len)

            batch_size = poi_logits.size(0)

            # Grid accuracy (for analysis)
            _, grid_pred = torch.max(grid_logits, dim=1)
            grid_acc['correct'] += (grid_pred == target_grid).sum().item()
            grid_acc['total'] += batch_size

            # Vectorized POI prediction with guidance
            if guidance_mode == 'none':
                # Baseline: no guidance
                final_logits = poi_logits

            elif guidance_mode == 'soft':
                # Soft guidance: boost POIs in top-K Grids (vectorized)
                # Get top-K Grids for each sample: [batch, top_k_grid]
                _, top_grid_indices = torch.topk(grid_logits, k=min(top_k_grid, grid_logits.size(1)), dim=1)

                # Create boost mask by gathering from grid_poi_matrix
                # For each sample, sum the POI membership across top-K Grids
                boost_mask = torch.zeros_like(poi_logits)  # [batch, num_pois]
                for i in range(batch_size):
                    # Get POI mask for top-K Grids: [top_k, num_pois] -> [num_pois]
                    poi_mask = grid_poi_matrix[top_grid_indices[i]].sum(dim=0)  # [num_pois]
                    boost_mask[i] = (poi_mask > 0).float() * 2.0  # Boost factor

                final_logits = poi_logits + boost_mask

            elif guidance_mode == 'hard':
                # Hard guidance: mask out POIs not in top-K Grids (vectorized)
                # Get top-K Grids for each sample: [batch, top_k_grid]
                _, top_grid_indices = torch.topk(grid_logits, k=min(top_k_grid, grid_logits.size(1)), dim=1)

                # Create hard mask
                final_logits = torch.full_like(poi_logits, float('-inf'))  # [batch, num_pois]
                for i in range(batch_size):
                    # Get POI mask for top-K Grids: [top_k, num_pois] -> [num_pois]
                    poi_mask = grid_poi_matrix[top_grid_indices[i]].sum(dim=0)  # [num_pois]
                    valid_pois = poi_mask > 0  # Boolean mask
                    final_logits[i, valid_pois] = poi_logits[i, valid_pois]

                    # Fallback: if no valid POIs, use original logits
                    if not valid_pois.any():
                        final_logits[i] = poi_logits[i]

            # Evaluate Recall@K (vectorized)
            # Ensure target_poi is 1D [batch_size]
            if target_poi.dim() == 0:
                target_poi_1d = target_poi.unsqueeze(0)
            elif target_poi.dim() == 2:
                target_poi_1d = target_poi.squeeze(1)
            else:
                target_poi_1d = target_poi

            for k in k_list:
                _, top_k_preds = torch.topk(final_logits, k=min(k, final_logits.size(1)), dim=1)  # [batch, k]
                # Check if target_poi is in top_k_preds
                target_expanded = target_poi_1d.unsqueeze(1).expand(-1, top_k_preds.size(1))  # [batch, k]
                hits = (top_k_preds == target_expanded).any(dim=1)  # [batch]
                results[k]['correct'] += hits.sum().item()
                results[k]['total'] += batch_size

            # Update progress bar with current metrics
            if results[5]['total'] > 0:
                current_recall5 = results[5]['correct'] / results[5]['total']
                current_grid_acc = grid_acc['correct'] / grid_acc['total']
                pbar.set_postfix({
                    'R@5': f'{current_recall5*100:.1f}%',
                    'Grid': f'{current_grid_acc*100:.1f}%'
                })

    # Compute metrics
    metrics = {}
    for k in k_list:
        recall = results[k]['correct'] / results[k]['total'] if results[k]['total'] > 0 else 0
        metrics[f'recall@{k}'] = recall

    metrics['grid_acc'] = grid_acc['correct'] / grid_acc['total'] if grid_acc['total'] > 0 else 0

    return metrics


# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=4)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4)

# Optimizer and loss
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=LEARNING_RATE/10)
criterion = nn.CrossEntropyLoss()

# Training loop
print("\n" + "=" * 80)
print("Training")
print("=" * 80)

best_val_recall = 0.0
epochs = 10

for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}/{epochs}")

    # Train
    train_metrics = train_epoch(model, train_loader, optimizer, criterion, device, GRID_LOSS_WEIGHT)
    print(f"  Train - Loss: {train_metrics['loss']:.4f} | "
          f"POI: {train_metrics['poi_loss']:.4f} | "
          f"Grid: {train_metrics['grid_loss']:.4f} | "
          f"Intent: {train_metrics['intent_loss']:.4f}")

    # Validate
    val_metrics = evaluate_with_guidance(model, val_loader, device, grid_to_pois,
                                        grid_vocab, poi_vocab, top_k_grid=TOP_K_GRID,
                                        guidance_mode=GUIDANCE_MODE, k_list=[1, 5, 10])
    print(f"  Val - Recall@1: {val_metrics['recall@1']*100:.2f}% | "
          f"Recall@5: {val_metrics['recall@5']*100:.2f}% | "
          f"Recall@10: {val_metrics['recall@10']*100:.2f}% | "
          f"Grid Acc: {val_metrics['grid_acc']*100:.2f}%")

    # Save best model
    if val_metrics['recall@5'] > best_val_recall:
        best_val_recall = val_metrics['recall@5']
        torch.save(model.state_dict(), f'best_model_step2e_{GUIDANCE_MODE}_k{TOP_K_GRID}.pt')
        print(f"  >> Best model saved (Recall@5: {best_val_recall*100:.2f}%)")

    scheduler.step()

# ===================== Final Evaluation =====================
print("\n" + "=" * 80)
print("Final Test Evaluation")
print("=" * 80)

# Load best model
model.load_state_dict(torch.load(f'best_model_step2e_{GUIDANCE_MODE}_k{TOP_K_GRID}.pt'))

# Test with current guidance mode
print(f"\nMode: {GUIDANCE_MODE.upper()} (Top-{TOP_K_GRID} Grids)")
test_metrics = evaluate_with_guidance(model, test_loader, device, grid_to_pois,
                                     grid_vocab, poi_vocab, top_k_grid=TOP_K_GRID,
                                     guidance_mode=GUIDANCE_MODE, k_list=[1, 5, 10, 20])

print(f"  Recall@1:  {test_metrics['recall@1']*100:.2f}%")
print(f"  Recall@5:  {test_metrics['recall@5']*100:.2f}%")
print(f"  Recall@10: {test_metrics['recall@10']*100:.2f}%")
print(f"  Recall@20: {test_metrics['recall@20']*100:.2f}%")
print(f"  Grid Acc:  {test_metrics['grid_acc']*100:.2f}%")

# ===================== Ablation Study =====================
if GUIDANCE_MODE != 'none':
    print("\n" + "=" * 80)
    print("Ablation Study: Comparing Guidance Strategies")
    print("=" * 80)

    # Test all three modes
    for mode in ['none', 'soft', 'hard']:
        print(f"\n[{mode.upper()}]")
        metrics = evaluate_with_guidance(model, test_loader, device, grid_to_pois,
                                        grid_vocab, poi_vocab, top_k_grid=TOP_K_GRID,
                                        guidance_mode=mode, k_list=[1, 5, 10, 20])

        print(f"  Recall@1:  {metrics['recall@1']*100:.2f}%")
        print(f"  Recall@5:  {metrics['recall@5']*100:.2f}%")
        print(f"  Recall@10: {metrics['recall@10']*100:.2f}%")
        print(f"  Recall@20: {metrics['recall@20']*100:.2f}%")

    # Test different Top-K values (for hard mode)
    print("\n" + "-" * 80)
    print("Ablation Study: Different Top-K Grid Values (Hard Mode)")
    print("-" * 80)

    for k_grid in [3, 5, 10, 15, 20]:
        metrics = evaluate_with_guidance(model, test_loader, device, grid_to_pois,
                                        grid_vocab, poi_vocab, top_k_grid=k_grid,
                                        guidance_mode='hard', k_list=[1, 5, 10])

        print(f"\nTop-{k_grid} Grids:")
        print(f"  Recall@1:  {metrics['recall@1']*100:.2f}%")
        print(f"  Recall@5:  {metrics['recall@5']*100:.2f}%")
        print(f"  Recall@10: {metrics['recall@10']*100:.2f}%")

# Save results
results_dict = {
    'guidance_mode': GUIDANCE_MODE,
    'top_k_grid': TOP_K_GRID,
    'grid_loss_weight': GRID_LOSS_WEIGHT,
    'test_metrics': {k: float(v) for k, v in test_metrics.items()},
    'model_params': total_params,
    'num_pois': len(poi_vocab),
    'num_grids': len(grid_vocab),
    'num_intents': len(intent_vocab)
}

with open(f'results_step2e_{GUIDANCE_MODE}_k{TOP_K_GRID}.json', 'w') as f:
    json.dump(results_dict, f, indent=2)

print("\n" + "=" * 80)
print("Done! Results saved.")
print("=" * 80)
