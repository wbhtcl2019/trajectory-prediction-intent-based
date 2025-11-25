"""
Step 2e: Macro-Guided Hierarchical Transformer (Cross-Attention Architecture)

Stage 2 Training:
- Load pre-trained Grid+Intent encoder (Step 2c) and FREEZE
- Use Grid Context as Query to retrieve relevant POI history via Cross-Attention
- Train only: POI embeddings + Cross-Attention + POI head

Key Innovation:
- Grid Context (Macro) "queries" POI History (Micro)
- High-confidence spatial guidance improves POI prediction
- Encoder-Decoder style with inverted attention logic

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
import os

# ===================== Configuration =====================
parser = argparse.ArgumentParser(description='Grid-Guided POI Prediction via Cross-Attention')
parser.add_argument('--pretrained_model', type=str, default='best_model_step2c.pt',
                   help='Path to pre-trained Step 2c model')
parser.add_argument('--lr', type=float, default=0.0001,
                   help='Learning rate')
parser.add_argument('--epochs', type=int, default=15,
                   help='Training epochs')
parser.add_argument('--batch_size', type=int, default=256,
                   help='Batch size')
args = parser.parse_args()

print("=" * 80)
print("Step 2e: Macro-Guided Hierarchical Transformer (Cross-Attention)")
print("=" * 80)
print(f"Configuration:")
print(f"  Pre-trained model: {args.pretrained_model}")
print(f"  Learning rate: {args.lr}")
print(f"  Epochs: {args.epochs}")
print(f"  Batch size: {args.batch_size}")
print("=" * 80)

# Intent list
INTENT_LIST = ['commute', 'dining', 'healthcare', 'other', 'recreation', 'residence', 'shopping', 'work']

# ===================== Load Data =====================
print("\nLoading Grid mapping (Level 15)...")
with open('grid_mapping_level15.json', 'r') as f:
    grid_data = json.load(f)

poi_to_grid = {int(k): v for k, v in grid_data['poi_to_grid'].items()}
grid_profiles = grid_data['grid_profiles']

print("\nLoading Intent mapping...")
with open('category_to_intent.json', 'r') as f:
    category_to_intent = json.load(f)

print("\nLoading trajectory data...")
possible_paths = [
    ('foursquare_tky/foursquare_tky.geo', 'foursquare_tky/foursquare_tky.dyna'),
    ('foursquare_tky.geo', 'foursquare_tky.dyna'),
    ('/root/Bigscity-LibCity/raw_data/foursquare_tky/foursquare_tky.geo',
     '/root/Bigscity-LibCity/raw_data/foursquare_tky/foursquare_tky.dyna'),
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
class CrossAttnDataset(Dataset):
    """Dataset for Cross-Attention model"""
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
            'seq_len': torch.LongTensor([seq['seq_len']])
        }


# Build datasets
print("\nBuilding datasets...")
train_dataset = CrossAttnDataset(train_users, user_trajectories, poi_vocab, grid_vocab,
                                 intent_vocab, max_len=20)
val_dataset = CrossAttnDataset(val_users, user_trajectories, poi_vocab, grid_vocab,
                               intent_vocab, max_len=20)
test_dataset = CrossAttnDataset(test_users, user_trajectories, poi_vocab, grid_vocab,
                                intent_vocab, max_len=20)

print(f"  Train sequences: {len(train_dataset)}")
print(f"  Val sequences: {len(val_dataset)}")
print(f"  Test sequences: {len(test_dataset)}")


# ===================== Model =====================
class GridGuidedPOITransformer(nn.Module):
    """
    Macro-Guided Hierarchical Transformer with Cross-Attention

    Architecture:
    1. Top Branch (Frozen): Pre-trained Grid+Intent Encoder → Grid Context
    2. Bottom Branch (Trainable): POI Embeddings → POI History
    3. Cross-Attention: Grid Context queries POI History
    4. Prediction: POI head (main) + Grid head (auxiliary)
    """
    def __init__(self, num_pois, num_grids, num_intents,
                 poi_dim=256, grid_dim=128, intent_dim=64, hidden_dim=256,
                 num_heads=4, num_encoder_layers=2, num_cross_attn_layers=1, dropout=0.1):
        super().__init__()

        self.hidden_dim = hidden_dim

        # ==================== TOP BRANCH (Frozen Encoder) ====================
        # These will be loaded from Step 2c and frozen
        self.grid_embedding = nn.Embedding(num_grids, grid_dim, padding_idx=0)
        self.intent_embedding = nn.Embedding(num_intents, intent_dim, padding_idx=0)
        self.intent_dist_encoder = nn.Sequential(
            nn.Linear(8, intent_dim),
            nn.ReLU(),
            nn.Linear(intent_dim, intent_dim)
        )

        # Fusion layer (Grid + Intent + Intent_dist → Hidden)
        fused_dim = grid_dim + intent_dim * 2
        self.fusion = nn.Linear(fused_dim, hidden_dim)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.grid_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Grid prediction head (from Step 2c)
        # ⚠️ MUST be simple Linear to match Step 2c architecture!
        self.grid_head = nn.Linear(hidden_dim, num_grids)

        # ==================== BOTTOM BRANCH (Trainable) ====================
        self.poi_embedding = nn.Embedding(num_pois, poi_dim, padding_idx=0)
        self.poi_proj = nn.Linear(poi_dim, hidden_dim)

        # ==================== CROSS-ATTENTION (Trainable) ====================
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleDict({
                'attn': nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True),
                'norm1': nn.LayerNorm(hidden_dim),
                'ffn': nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 4),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 4, hidden_dim),
                    nn.Dropout(dropout)
                ),
                'norm2': nn.LayerNorm(hidden_dim)
            })
            for _ in range(num_cross_attn_layers)
        ])

        # ==================== POI PREDICTION HEAD (Trainable) ====================
        self.poi_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_pois)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, poi_seq, grid_seq, intent_seq, intent_dist, seq_len):
        """
        Args:
            poi_seq: [batch, seq_len]
            grid_seq: [batch, seq_len]
            intent_seq: [batch, seq_len]
            intent_dist: [batch, 8]
            seq_len: [batch] or [batch, 1]

        Returns:
            poi_logits: [batch, num_pois]
            grid_logits: [batch, num_grids]
        """
        batch_size, seq_length = poi_seq.shape

        # Normalize seq_len dimension
        if seq_len.dim() == 0:
            seq_len = seq_len.unsqueeze(0)
        elif seq_len.dim() == 2:
            seq_len = seq_len.squeeze(1)

        # ==================== TOP BRANCH: Grid Context ====================
        # Embeddings
        grid_emb = self.grid_embedding(grid_seq)  # [batch, seq_len, grid_dim]
        intent_emb = self.intent_embedding(intent_seq)  # [batch, seq_len, intent_dim]
        intent_dist_emb = self.intent_dist_encoder(intent_dist)  # [batch, intent_dim]
        intent_dist_emb = intent_dist_emb.unsqueeze(1).expand(-1, seq_length, -1)  # [batch, seq_len, intent_dim]

        # Fusion
        fused = torch.cat([grid_emb, intent_emb, intent_dist_emb], dim=-1)  # [batch, seq_len, fused_dim]
        grid_context = self.fusion(fused)  # [batch, seq_len, hidden_dim]
        grid_context = self.dropout(grid_context)

        # Padding mask for encoder
        mask = torch.arange(seq_length).expand(batch_size, seq_length).to(poi_seq.device)
        padding_mask = mask >= seq_len.unsqueeze(1)  # [batch, seq_len]

        # Transformer Encoder
        grid_context = self.grid_encoder(grid_context, src_key_padding_mask=padding_mask)  # [batch, seq_len, hidden_dim]

        # Grid prediction (auxiliary task)
        last_idx = (seq_len - 1).clamp(min=0)
        grid_output = grid_context[torch.arange(batch_size), last_idx]  # [batch, hidden_dim]
        grid_logits = self.grid_head(grid_output)  # [batch, num_grids]

        # ==================== BOTTOM BRANCH: POI History ====================
        poi_emb = self.poi_embedding(poi_seq)  # [batch, seq_len, poi_dim]
        poi_history = self.poi_proj(poi_emb)  # [batch, seq_len, hidden_dim]
        poi_history = self.dropout(poi_history)

        # ==================== CROSS-ATTENTION ====================
        # Query: Grid Context (Macro), Key/Value: POI History (Micro)
        query = grid_context  # [batch, seq_len, hidden_dim]
        key = value = poi_history  # [batch, seq_len, hidden_dim]

        # Generate causal mask (prevent attending to future)
        causal_mask = torch.triu(torch.ones(seq_length, seq_length, device=poi_seq.device), diagonal=1).bool()

        # Apply cross-attention layers
        output = query
        for layer in self.cross_attn_layers:
            # Multi-head attention
            attn_output, _ = layer['attn'](
                output, key, value,
                attn_mask=causal_mask,
                key_padding_mask=padding_mask
            )
            output = layer['norm1'](output + self.dropout(attn_output))

            # Feed-forward
            ffn_output = layer['ffn'](output)
            output = layer['norm2'](output + ffn_output)

        # Extract last valid output for prediction
        poi_output = output[torch.arange(batch_size), last_idx]  # [batch, hidden_dim]
        poi_logits = self.poi_head(poi_output)  # [batch, num_pois]

        return poi_logits, grid_logits

    def freeze_encoder(self):
        """Freeze the Top Branch (Grid+Intent Encoder)"""
        print("\n  Freezing Top Branch (Grid+Intent Encoder)...")

        frozen_modules = [
            self.grid_embedding,
            self.intent_embedding,
            self.intent_dist_encoder,
            self.fusion,
            self.grid_encoder,
            self.grid_head
        ]

        for module in frozen_modules:
            for param in module.parameters():
                param.requires_grad = False

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"  Trainable parameters: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")
        print(f"  Frozen: Grid Embeddings, Intent Embeddings, Fusion, Encoder, Grid Head")
        print(f"  Trainable: POI Embeddings, POI Projection, Cross-Attention, POI Head")


# ===================== Weight Loading Utility =====================
def load_pretrained_encoder(model, checkpoint_path, device):
    """
    Load pre-trained weights from Step 2c into the Top Branch
    """
    print(f"\nLoading pre-trained encoder from: {checkpoint_path}")

    if not os.path.exists(checkpoint_path):
        print(f"  ⚠️ Warning: {checkpoint_path} not found!")
        print(f"  Skipping weight loading. Training from scratch.")
        return

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # Map weights to Top Branch components
        # Handle key name differences between Step 2c and Cross-Attn
        model_dict = model.state_dict()
        matched_keys = []

        # Key mapping: Step 2c → Cross-Attn
        key_mapping = {
            'transformer': 'grid_encoder',  # Step 2c uses 'transformer', we use 'grid_encoder'
        }

        for src_key in state_dict.keys():
            # Try direct match first
            if src_key in model_dict:
                model_dict[src_key] = state_dict[src_key]
                matched_keys.append(src_key)
            else:
                # Try mapped match
                for old_name, new_name in key_mapping.items():
                    if src_key.startswith(old_name):
                        dst_key = src_key.replace(old_name, new_name, 1)
                        if dst_key in model_dict:
                            model_dict[dst_key] = state_dict[src_key]
                            matched_keys.append(f"{src_key} → {dst_key}")
                            break

        model.load_state_dict(model_dict, strict=False)  # Use strict=False to allow missing keys

        print(f"  ✓ Successfully loaded {len(matched_keys)} parameter groups")
        print(f"  Loaded components: {', '.join(set([k.split('.')[0] for k in matched_keys]))}")

        # ========== DEBUG: Check critical components ==========
        print("\n  [Debug Check] Layer Loading Status:")
        keys_in_ckpt = set(state_dict.keys())

        # Check grid_head
        if 'grid_head.weight' in keys_in_ckpt and 'grid_head.weight' in model.state_dict():
            print("    ✅ grid_head.weight FOUND in checkpoint and LOADED!")
            ckpt_shape = state_dict['grid_head.weight'].shape
            model_shape = model.state_dict()['grid_head.weight'].shape
            print(f"       Checkpoint shape: {ckpt_shape}, Model shape: {model_shape}")
            if ckpt_shape == model_shape:
                print("       ✅ Shape MATCH!")
            else:
                print("       ❌ Shape MISMATCH! Weights not loaded properly!")
        else:
            print("    ❌ grid_head.weight NOT FOUND or NOT LOADED!")
            print(f"       Available grid_head keys in checkpoint: {[k for k in keys_in_ckpt if 'grid_head' in k]}")

        # Check transformer/grid_encoder
        transformer_keys = [k for k in keys_in_ckpt if k.startswith('transformer.')]
        grid_encoder_keys = [k for k in model.state_dict().keys() if k.startswith('grid_encoder.')]
        if transformer_keys and grid_encoder_keys:
            print(f"    ✅ Mapped {len(transformer_keys)} transformer keys to grid_encoder")
        elif transformer_keys:
            print(f"    ⚠️ Found {len(transformer_keys)} transformer keys but failed to map!")

        print("  " + "=" * 60)

    except Exception as e:
        print(f"  ❌ Error loading weights: {e}")
        print(f"  Training from scratch instead.")


# ===================== Build Model =====================
print("\nBuilding model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  Device: {device}")

model = GridGuidedPOITransformer(
    num_pois=len(poi_vocab),
    num_grids=len(grid_vocab),
    num_intents=len(intent_vocab),
    poi_dim=256,
    grid_dim=128,
    intent_dim=64,
    hidden_dim=256,
    num_heads=4,
    num_encoder_layers=2,
    num_cross_attn_layers=1,
    dropout=0.1
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"  Total parameters: {total_params:,}")

# Load pre-trained weights and freeze Top Branch
load_pretrained_encoder(model, args.pretrained_model, device)
model.freeze_encoder()


# ===================== Training Functions =====================
def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_poi_loss = 0
    total_grid_loss = 0

    pbar = tqdm(dataloader, desc="Training", ncols=100)
    for batch in pbar:
        poi_seq = batch['poi_seq'].to(device)
        grid_seq = batch['grid_seq'].to(device)
        intent_seq = batch['intent_seq'].to(device)
        intent_dist = batch['intent_dist'].to(device)
        seq_len = batch['seq_len'].squeeze().to(device)

        target_poi = batch['target_poi'].squeeze().to(device)
        target_grid = batch['target_grid'].squeeze().to(device)

        optimizer.zero_grad()

        # Forward
        poi_logits, grid_logits = model(poi_seq, grid_seq, intent_seq, intent_dist, seq_len)

        # Loss (POI is main task, Grid is auxiliary)
        loss_poi = criterion(poi_logits, target_poi)
        loss_grid = criterion(grid_logits, target_grid)
        loss = loss_poi + 0.1 * loss_grid  # Grid loss is auxiliary only

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_poi_loss += loss_poi.item()
        total_grid_loss += loss_grid.item()

        pbar.set_postfix({
            'poi': f'{loss_poi.item():.4f}',
            'grid': f'{loss_grid.item():.4f}'
        })

    n = len(dataloader)
    return {
        'poi_loss': total_poi_loss / n,
        'grid_loss': total_grid_loss / n
    }


def evaluate(model, dataloader, device, k_list=[1, 5, 10, 20]):
    """Evaluate model"""
    model.eval()

    results = {k: {'correct': 0, 'total': 0} for k in k_list}
    grid_acc = {'correct': 0, 'total': 0}

    pbar = tqdm(dataloader, desc="Evaluating", ncols=100)
    with torch.no_grad():
        for batch in pbar:
            poi_seq = batch['poi_seq'].to(device)
            grid_seq = batch['grid_seq'].to(device)
            intent_seq = batch['intent_seq'].to(device)
            intent_dist = batch['intent_dist'].to(device)
            seq_len = batch['seq_len'].squeeze().to(device)

            target_poi = batch['target_poi'].squeeze().to(device)
            target_grid = batch['target_grid'].squeeze().to(device)

            poi_logits, grid_logits = model(poi_seq, grid_seq, intent_seq, intent_dist, seq_len)

            batch_size = poi_logits.size(0)

            # Grid accuracy
            _, grid_pred = torch.max(grid_logits, dim=1)
            grid_acc['correct'] += (grid_pred == target_grid).sum().item()
            grid_acc['total'] += batch_size

            # POI Recall@K
            # Normalize target_poi dimension
            if target_poi.dim() == 0:
                target_poi_1d = target_poi.unsqueeze(0)
            elif target_poi.dim() == 2:
                target_poi_1d = target_poi.squeeze(1)
            else:
                target_poi_1d = target_poi

            for k in k_list:
                _, top_k_preds = torch.topk(poi_logits, k=min(k, poi_logits.size(1)), dim=1)
                target_expanded = target_poi_1d.unsqueeze(1).expand(-1, top_k_preds.size(1))
                hits = (top_k_preds == target_expanded).any(dim=1)
                results[k]['correct'] += hits.sum().item()
                results[k]['total'] += batch_size

            # Update progress bar
            if results[5]['total'] > 0:
                current_recall5 = results[5]['correct'] / results[5]['total']
                pbar.set_postfix({'R@5': f'{current_recall5*100:.1f}%'})

    metrics = {}
    for k in k_list:
        recall = results[k]['correct'] / results[k]['total'] if results[k]['total'] > 0 else 0
        metrics[f'recall@{k}'] = recall

    metrics['grid_acc'] = grid_acc['correct'] / grid_acc['total'] if grid_acc['total'] > 0 else 0

    return metrics


# ===================== Training Loop =====================
print("\n" + "=" * 80)
print("Starting Training (Stage 2: POI Prediction with Frozen Encoder)")
print("=" * 80)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

# Only optimize trainable parameters
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=args.lr,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=args.lr/10
)

criterion = nn.CrossEntropyLoss()

best_recall = 0.0

for epoch in range(args.epochs):
    print(f"\nEpoch {epoch + 1}/{args.epochs}")

    # Train
    train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
    print(f"  Train - POI Loss: {train_metrics['poi_loss']:.4f} | "
          f"Grid Loss: {train_metrics['grid_loss']:.4f}")

    # Validate
    val_metrics = evaluate(model, val_loader, device, k_list=[1, 5, 10])
    print(f"  Val - Recall@1: {val_metrics['recall@1']*100:.2f}% | "
          f"Recall@5: {val_metrics['recall@5']*100:.2f}% | "
          f"Recall@10: {val_metrics['recall@10']*100:.2f}% | "
          f"Grid Acc: {val_metrics['grid_acc']*100:.2f}%")

    # Save best model
    if val_metrics['recall@5'] > best_recall:
        best_recall = val_metrics['recall@5']
        torch.save(model.state_dict(), 'best_model_step2e_crossattn.pt')
        print(f"  >> Best model saved (Recall@5: {best_recall*100:.2f}%)")

    scheduler.step()

# ===================== Final Test Evaluation =====================
print("\n" + "=" * 80)
print("Final Test Evaluation")
print("=" * 80)

model.load_state_dict(torch.load('best_model_step2e_crossattn.pt'))
test_metrics = evaluate(model, test_loader, device, k_list=[1, 5, 10, 20])

print(f"\nTest Results:")
print(f"  Recall@1:  {test_metrics['recall@1']*100:.2f}%")
print(f"  Recall@5:  {test_metrics['recall@5']*100:.2f}%")
print(f"  Recall@10: {test_metrics['recall@10']*100:.2f}%")
print(f"  Recall@20: {test_metrics['recall@20']*100:.2f}%")
print(f"  Grid Acc:  {test_metrics['grid_acc']*100:.2f}%")

# Save results
results_dict = {
    'architecture': 'Cross-Attention (Grid-Query)',
    'pretrained_model': args.pretrained_model,
    'test_metrics': {k: float(v) for k, v in test_metrics.items()},
    'config': {
        'lr': args.lr,
        'epochs': args.epochs,
        'batch_size': args.batch_size
    }
}

with open('results_step2e_crossattn.json', 'w') as f:
    json.dump(results_dict, f, indent=2)

print("\n" + "=" * 80)
print("Training Complete!")
print("=" * 80)
print(f"Best model saved as: best_model_step2e_crossattn.pt")
print(f"Results saved as: results_step2e_crossattn.json")
