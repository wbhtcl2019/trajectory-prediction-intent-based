"""
Step 2e: Two-Stage Grid-Guided POI Prediction

Stage 1: Pre-train Grid + Intent encoder (with intent_dist)
Stage 2: Freeze encoder, train POI prediction only

Key Innovation:
- Avoid multi-task learning conflicts
- Better Grid/Intent representations
- POI prediction can focus on fine-grained details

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
parser = argparse.ArgumentParser(description='Two-Stage Grid-Guided POI Prediction')
parser.add_argument('--stage', type=int, default=1, choices=[1, 2],
                   help='Training stage: 1 (Grid+Intent) or 2 (POI)')
parser.add_argument('--stage1_model', type=str, default='stage1_best_model.pt',
                   help='Path to stage 1 model (for stage 2)')
parser.add_argument('--top_k_grid', type=int, default=10,
                   help='Number of top Grids for guidance in stage 2')
parser.add_argument('--guidance_mode', type=str, default='hard',
                   choices=['none', 'soft', 'hard'],
                   help='Guidance mode for stage 2')
parser.add_argument('--lr', type=float, default=0.0001,
                   help='Learning rate')
parser.add_argument('--epochs_stage1', type=int, default=10,
                   help='Epochs for stage 1')
parser.add_argument('--epochs_stage2', type=int, default=10,
                   help='Epochs for stage 2')
args = parser.parse_args()

print("=" * 80)
print(f"Two-Stage Grid-Guided POI Prediction - Stage {args.stage}")
print("=" * 80)
print(f"Configuration:")
if args.stage == 1:
    print(f"  Stage 1: Pre-train Grid + Intent encoder")
    print(f"  Epochs: {args.epochs_stage1}")
else:
    print(f"  Stage 2: Train POI prediction (frozen encoder)")
    print(f"  Stage 1 model: {args.stage1_model}")
    print(f"  Top-K Grids: {args.top_k_grid}")
    print(f"  Guidance mode: {args.guidance_mode}")
    print(f"  Epochs: {args.epochs_stage2}")
print(f"  Learning rate: {args.lr}")
print("=" * 80)

# Intent list
INTENT_LIST = ['commute', 'dining', 'healthcare', 'other', 'recreation', 'residence', 'shopping', 'work']

# Load Grid mapping (Level 15)
print("\nLoading Grid mapping (Level 15)...")
with open('grid_mapping_level15.json', 'r') as f:
    grid_data = json.load(f)

poi_to_grid = {int(k): v for k, v in grid_data['poi_to_grid'].items()}
grid_profiles = grid_data['grid_profiles']

# Build Grid-to-POIs mapping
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
import os
possible_paths = [
    ('foursquare_tky/foursquare_tky.geo', 'foursquare_tky/foursquare_tky.dyna'),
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

# Auto-detect column names
print(f"\nDetecting column names...")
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

# Build vocabularies
print("\nBuilding vocabularies...")

poi_vocab = {'<PAD>': 0, '<UNK>': 1}
for poi_id in geo_df['geo_id'].unique():
    if poi_id not in poi_vocab:
        poi_vocab[poi_id] = len(poi_vocab)

grid_vocab = {'<PAD>': 0, '<UNK>': 1}
for grid_id in grid_profiles.keys():
    if grid_id not in grid_vocab:
        grid_vocab[grid_id] = len(grid_vocab)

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
val_users, test_users = train_test_split(temp_users, test_size=0.714, random_state=42)

print(f"  Train users: {len(train_users)}")
print(f"  Val users: {len(val_users)}")
print(f"  Test users: {len(test_users)}")


# ===================== Dataset =====================
class TwoStageDataset(Dataset):
    """Dataset for two-stage training"""
    def __init__(self, user_ids, user_trajectories, poi_vocab, grid_vocab, intent_vocab, max_len=20):
        self.sequences = []
        self.max_len = max_len
        self.poi_vocab = poi_vocab
        self.grid_vocab = grid_vocab
        self.intent_vocab = intent_vocab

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

                # Compute intent distribution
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
train_dataset = TwoStageDataset(train_users, user_trajectories, poi_vocab, grid_vocab,
                                intent_vocab, max_len=20)
val_dataset = TwoStageDataset(val_users, user_trajectories, poi_vocab, grid_vocab,
                              intent_vocab, max_len=20)
test_dataset = TwoStageDataset(test_users, user_trajectories, poi_vocab, grid_vocab,
                               intent_vocab, max_len=20)

print(f"  Train sequences: {len(train_dataset)}")
print(f"  Val sequences: {len(val_dataset)}")
print(f"  Test sequences: {len(test_dataset)}")


# ===================== Model =====================
class TwoStageModel(nn.Module):
    """
    Two-stage model:
    Stage 1: Grid + Intent encoder (shared Transformer)
    Stage 2: POI prediction (frozen encoder)
    """
    def __init__(self, num_pois, num_grids, num_intents,
                 poi_dim=128, grid_dim=128, intent_dim=64, hidden_dim=256,
                 num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()

        # Embeddings (Stage 1 trainable, Stage 2 frozen)
        self.poi_embedding = nn.Embedding(num_pois, poi_dim, padding_idx=0)
        self.grid_embedding = nn.Embedding(num_grids, grid_dim, padding_idx=0)
        self.intent_embedding = nn.Embedding(num_intents, intent_dim, padding_idx=0)

        # Intent distribution encoder (Stage 1 trainable, Stage 2 frozen)
        self.intent_dist_encoder = nn.Sequential(
            nn.Linear(8, intent_dim),
            nn.ReLU(),
            nn.Linear(intent_dim, intent_dim)
        )

        # Fusion layer (Stage 1 trainable, Stage 2 frozen)
        fused_dim = poi_dim + grid_dim + intent_dim * 2
        self.fusion = nn.Linear(fused_dim, hidden_dim)

        # Transformer encoder (Stage 1 trainable, Stage 2 frozen)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Task heads
        self.grid_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_grids)
        )

        self.intent_head = nn.Linear(hidden_dim, num_intents)

        self.poi_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_pois)
        )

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

    def freeze_encoder(self):
        """Freeze all parameters except POI head (for Stage 2)"""
        print("  Freezing encoder (Grid + Intent)...")
        for param in self.poi_embedding.parameters():
            param.requires_grad = False
        for param in self.grid_embedding.parameters():
            param.requires_grad = False
        for param in self.intent_embedding.parameters():
            param.requires_grad = False
        for param in self.intent_dist_encoder.parameters():
            param.requires_grad = False
        for param in self.fusion.parameters():
            param.requires_grad = False
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.grid_head.parameters():
            param.requires_grad = False
        for param in self.intent_head.parameters():
            param.requires_grad = False

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"  Trainable parameters: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")


# Build model
print("\nBuilding model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device: {device}")

model = TwoStageModel(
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

# Load Stage 1 model if in Stage 2
if args.stage == 2:
    print(f"\nLoading Stage 1 model: {args.stage1_model}")
    checkpoint = torch.load(args.stage1_model)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.freeze_encoder()
    print("  Stage 1 model loaded and encoder frozen!")


# ===================== Training Functions =====================
def train_stage1(model, dataloader, optimizer, criterion, device):
    """Stage 1: Train Grid + Intent prediction"""
    model.train()
    total_grid_loss = 0
    total_intent_loss = 0

    pbar = tqdm(dataloader, desc="Stage 1 Training", ncols=100)
    for batch in pbar:
        poi_seq = batch['poi_seq'].to(device)
        grid_seq = batch['grid_seq'].to(device)
        intent_seq = batch['intent_seq'].to(device)
        intent_dist = batch['intent_dist'].to(device)
        seq_len = batch['seq_len'].squeeze().to(device)

        target_grid = batch['target_grid'].squeeze().to(device)
        target_intent = batch['target_intent'].squeeze().to(device)

        optimizer.zero_grad()

        # Forward
        _, grid_logits, intent_logits = model(poi_seq, grid_seq, intent_seq,
                                               intent_dist, seq_len)

        # Loss (Grid + Intent only)
        loss_grid = criterion(grid_logits, target_grid)
        loss_intent = criterion(intent_logits, target_intent)
        loss = loss_grid + 0.3 * loss_intent  # Grid是主要任务

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_grid_loss += loss_grid.item()
        total_intent_loss += loss_intent.item()

        pbar.set_postfix({
            'grid': f'{loss_grid.item():.4f}',
            'intent': f'{loss_intent.item():.4f}'
        })

    n = len(dataloader)
    return {
        'grid_loss': total_grid_loss / n,
        'intent_loss': total_intent_loss / n
    }


def evaluate_stage1(model, dataloader, device):
    """Stage 1 evaluation: Grid + Intent accuracy"""
    model.eval()
    grid_correct = 0
    intent_correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            poi_seq = batch['poi_seq'].to(device)
            grid_seq = batch['grid_seq'].to(device)
            intent_seq = batch['intent_seq'].to(device)
            intent_dist = batch['intent_dist'].to(device)
            seq_len = batch['seq_len'].squeeze().to(device)

            target_grid = batch['target_grid'].squeeze().to(device)
            target_intent = batch['target_intent'].squeeze().to(device)

            _, grid_logits, intent_logits = model(poi_seq, grid_seq, intent_seq,
                                                   intent_dist, seq_len)

            _, grid_pred = torch.max(grid_logits, dim=1)
            _, intent_pred = torch.max(intent_logits, dim=1)

            grid_correct += (grid_pred == target_grid).sum().item()
            intent_correct += (intent_pred == target_intent).sum().item()
            total += target_grid.size(0)

    return {
        'grid_acc': grid_correct / total if total > 0 else 0,
        'intent_acc': intent_correct / total if total > 0 else 0
    }


def train_stage2(model, dataloader, optimizer, criterion, device):
    """Stage 2: Train POI prediction only (frozen encoder)"""
    model.train()
    total_loss = 0

    pbar = tqdm(dataloader, desc="Stage 2 Training", ncols=100)
    for batch in pbar:
        poi_seq = batch['poi_seq'].to(device)
        grid_seq = batch['grid_seq'].to(device)
        intent_seq = batch['intent_seq'].to(device)
        intent_dist = batch['intent_dist'].to(device)
        seq_len = batch['seq_len'].squeeze().to(device)

        target_poi = batch['target_poi'].squeeze().to(device)

        optimizer.zero_grad()

        # Forward
        poi_logits, _, _ = model(poi_seq, grid_seq, intent_seq, intent_dist, seq_len)

        # Loss (POI only)
        loss = criterion(poi_logits, target_poi)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return {'loss': total_loss / len(dataloader)}


def evaluate_stage2_with_guidance(model, dataloader, device, grid_to_pois, grid_vocab, poi_vocab,
                                   top_k_grid=10, guidance_mode='hard', k_list=[1, 5, 10]):
    """Stage 2 evaluation with Grid guidance (vectorized)"""
    model.eval()

    grid_id_to_idx = {grid_id: idx for grid_id, idx in grid_vocab.items()}
    poi_id_to_idx = {poi_id: idx for poi_id, idx in poi_vocab.items()}

    num_grids = len(grid_vocab)
    num_pois = len(poi_vocab)

    if guidance_mode != 'none':
        grid_poi_matrix = torch.zeros(num_grids, num_pois, dtype=torch.float32, device=device)
        for grid_id, poi_list in grid_to_pois.items():
            grid_idx = grid_id_to_idx.get(grid_id)
            if grid_idx is None:
                continue
            for poi_id in poi_list:
                poi_idx = poi_id_to_idx.get(poi_id)
                if poi_idx is not None:
                    grid_poi_matrix[grid_idx, poi_idx] = 1.0

    results = {k: {'correct': 0, 'total': 0} for k in k_list}
    grid_acc = {'correct': 0, 'total': 0}

    pbar = tqdm(dataloader, desc=f"Stage 2 Eval ({guidance_mode})", ncols=100)
    with torch.no_grad():
        for batch in pbar:
            poi_seq = batch['poi_seq'].to(device)
            grid_seq = batch['grid_seq'].to(device)
            intent_seq = batch['intent_seq'].to(device)
            intent_dist = batch['intent_dist'].to(device)
            seq_len = batch['seq_len'].squeeze().to(device)

            target_poi = batch['target_poi'].squeeze().to(device)
            target_grid = batch['target_grid'].squeeze().to(device)

            poi_logits, grid_logits, _ = model(poi_seq, grid_seq, intent_seq,
                                                intent_dist, seq_len)

            batch_size = poi_logits.size(0)

            # Grid accuracy
            _, grid_pred = torch.max(grid_logits, dim=1)
            grid_acc['correct'] += (grid_pred == target_grid).sum().item()
            grid_acc['total'] += batch_size

            # Apply guidance
            if guidance_mode == 'none':
                final_logits = poi_logits

            elif guidance_mode == 'soft':
                _, top_grid_indices = torch.topk(grid_logits, k=min(top_k_grid, grid_logits.size(1)), dim=1)
                boost_mask = torch.zeros_like(poi_logits)
                for i in range(batch_size):
                    poi_mask = grid_poi_matrix[top_grid_indices[i]].sum(dim=0)
                    boost_mask[i] = (poi_mask > 0).float() * 2.0
                final_logits = poi_logits + boost_mask

            elif guidance_mode == 'hard':
                _, top_grid_indices = torch.topk(grid_logits, k=min(top_k_grid, grid_logits.size(1)), dim=1)
                final_logits = torch.full_like(poi_logits, float('-inf'))
                for i in range(batch_size):
                    poi_mask = grid_poi_matrix[top_grid_indices[i]].sum(dim=0)
                    valid_pois = poi_mask > 0
                    final_logits[i, valid_pois] = poi_logits[i, valid_pois]
                    if not valid_pois.any():
                        final_logits[i] = poi_logits[i]

            # Evaluate Recall@K
            if target_poi.dim() == 0:
                target_poi_1d = target_poi.unsqueeze(0)
            elif target_poi.dim() == 2:
                target_poi_1d = target_poi.squeeze(1)
            else:
                target_poi_1d = target_poi

            for k in k_list:
                _, top_k_preds = torch.topk(final_logits, k=min(k, final_logits.size(1)), dim=1)
                target_expanded = target_poi_1d.unsqueeze(1).expand(-1, top_k_preds.size(1))
                hits = (top_k_preds == target_expanded).any(dim=1)
                results[k]['correct'] += hits.sum().item()
                results[k]['total'] += batch_size

            if results[5]['total'] > 0:
                current_recall5 = results[5]['correct'] / results[5]['total']
                current_grid_acc = grid_acc['correct'] / grid_acc['total']
                pbar.set_postfix({
                    'R@5': f'{current_recall5*100:.1f}%',
                    'Grid': f'{current_grid_acc*100:.1f}%'
                })

    metrics = {}
    for k in k_list:
        recall = results[k]['correct'] / results[k]['total'] if results[k]['total'] > 0 else 0
        metrics[f'recall@{k}'] = recall

    metrics['grid_acc'] = grid_acc['correct'] / grid_acc['total'] if grid_acc['total'] > 0 else 0

    return metrics


# DataLoaders (num_workers=0 for Windows compatibility)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

criterion = nn.CrossEntropyLoss()


# ===================== Stage 1: Pre-train Grid + Intent =====================
if args.stage == 1:
    print("\n" + "=" * 80)
    print("Stage 1: Pre-training Grid + Intent Encoder")
    print("=" * 80)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_stage1,
                                                            eta_min=args.lr/10)

    best_grid_acc = 0.0

    for epoch in range(args.epochs_stage1):
        print(f"\nEpoch {epoch + 1}/{args.epochs_stage1}")

        # Train
        train_metrics = train_stage1(model, train_loader, optimizer, criterion, device)
        print(f"  Train - Grid Loss: {train_metrics['grid_loss']:.4f} | "
              f"Intent Loss: {train_metrics['intent_loss']:.4f}")

        # Validate
        val_metrics = evaluate_stage1(model, val_loader, device)
        print(f"  Val - Grid Acc: {val_metrics['grid_acc']*100:.2f}% | "
              f"Intent Acc: {val_metrics['intent_acc']*100:.2f}%")

        # Save best model
        if val_metrics['grid_acc'] > best_grid_acc:
            best_grid_acc = val_metrics['grid_acc']
            torch.save({
                'model_state_dict': model.state_dict(),
                'grid_acc': best_grid_acc,
                'intent_acc': val_metrics['intent_acc'],
                'epoch': epoch
            }, 'stage1_best_model.pt')
            print(f"  >> Best model saved (Grid Acc: {best_grid_acc*100:.2f}%)")

        scheduler.step()

    print("\n" + "=" * 80)
    print(f"Stage 1 Complete! Best Grid Accuracy: {best_grid_acc*100:.2f}%")
    print("=" * 80)
    print("\nNext: Run Stage 2 with:")
    print("  python step2e_twostage.py --stage 2 --guidance_mode hard")


# ===================== Stage 2: Train POI Prediction =====================
elif args.stage == 2:
    print("\n" + "=" * 80)
    print("Stage 2: Training POI Prediction (Frozen Encoder)")
    print("=" * 80)

    # Only POI head is trainable
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs_stage2,
                                                            eta_min=args.lr/10)

    best_recall = 0.0

    for epoch in range(args.epochs_stage2):
        print(f"\nEpoch {epoch + 1}/{args.epochs_stage2}")

        # Train
        train_metrics = train_stage2(model, train_loader, optimizer, criterion, device)
        print(f"  Train - POI Loss: {train_metrics['loss']:.4f}")

        # Validate
        val_metrics = evaluate_stage2_with_guidance(
            model, val_loader, device, grid_to_pois, grid_vocab, poi_vocab,
            top_k_grid=args.top_k_grid, guidance_mode=args.guidance_mode, k_list=[1, 5, 10]
        )
        print(f"  Val - Recall@1: {val_metrics['recall@1']*100:.2f}% | "
              f"Recall@5: {val_metrics['recall@5']*100:.2f}% | "
              f"Recall@10: {val_metrics['recall@10']*100:.2f}% | "
              f"Grid Acc: {val_metrics['grid_acc']*100:.2f}%")

        # Save best model
        if val_metrics['recall@5'] > best_recall:
            best_recall = val_metrics['recall@5']
            torch.save(model.state_dict(),
                      f'stage2_best_model_{args.guidance_mode}_k{args.top_k_grid}.pt')
            print(f"  >> Best model saved (Recall@5: {best_recall*100:.2f}%)")

        scheduler.step()

    # Final test evaluation
    print("\n" + "=" * 80)
    print("Final Test Evaluation")
    print("=" * 80)

    model.load_state_dict(torch.load(f'stage2_best_model_{args.guidance_mode}_k{args.top_k_grid}.pt'))

    test_metrics = evaluate_stage2_with_guidance(
        model, test_loader, device, grid_to_pois, grid_vocab, poi_vocab,
        top_k_grid=args.top_k_grid, guidance_mode=args.guidance_mode, k_list=[1, 5, 10, 20]
    )

    print(f"\nMode: {args.guidance_mode.upper()} (Top-{args.top_k_grid} Grids)")
    print(f"  Recall@1:  {test_metrics['recall@1']*100:.2f}%")
    print(f"  Recall@5:  {test_metrics['recall@5']*100:.2f}%")
    print(f"  Recall@10: {test_metrics['recall@10']*100:.2f}%")
    print(f"  Recall@20: {test_metrics['recall@20']*100:.2f}%")
    print(f"  Grid Acc:  {test_metrics['grid_acc']*100:.2f}%")

    # Save results
    results_dict = {
        'stage': 2,
        'guidance_mode': args.guidance_mode,
        'top_k_grid': args.top_k_grid,
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'stage1_model': args.stage1_model
    }

    with open(f'results_stage2_{args.guidance_mode}_k{args.top_k_grid}.json', 'w') as f:
        json.dump(results_dict, f, indent=2)

    print("\n" + "=" * 80)
    print("Done! Results saved.")
    print("=" * 80)
