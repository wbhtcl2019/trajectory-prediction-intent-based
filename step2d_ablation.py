"""
Step 2d Ablation: Hybrid POI+Grid Architecture with Ablation Study
消融实验版本：通过开关控制使用哪些组件

Ablation配置:
- POI-only:       use_grid=False, use_intent=False  (Baseline)
- POI+Grid:       use_grid=True,  use_intent=False  (验证Grid贡献)
- POI+Intent:     use_grid=False, use_intent=True   (验证Intent贡献)
- Full (Hybrid):  use_grid=True,  use_intent=True   (完整模型，43.23%)

使用方法:
  python step2d_ablation.py --mode poi-only       # Baseline
  python step2d_ablation.py --mode poi-grid       # POI+Grid
  python step2d_ablation.py --mode poi-intent     # POI+Intent
  python step2d_ablation.py --mode full           # Full model

重要:
- 所有实验使用相同的数据划分、超参数
- 只改变模型架构中使用的组件
- 保证公平对比
"""

import pandas as pd
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import defaultdict, Counter
from tqdm import tqdm
import pygeohash as pgh
import argparse

# ==================== 命令行参数 ====================
parser = argparse.ArgumentParser(description='Ablation Study for Hybrid POI+Grid Model')
parser.add_argument('--mode', type=str, default='full',
                   choices=['poi-only', 'poi-grid', 'poi-intent', 'full'],
                   help='Ablation mode: poi-only | poi-grid | poi-intent | full')
args = parser.parse_args()

# 根据mode设置开关
MODE_CONFIG = {
    'poi-only':   {'use_grid': False, 'use_intent': False},
    'poi-grid':   {'use_grid': True,  'use_intent': False},
    'poi-intent': {'use_grid': False, 'use_intent': True},
    'full':       {'use_grid': True,  'use_intent': True}
}

USE_GRID = MODE_CONFIG[args.mode]['use_grid']
USE_INTENT = MODE_CONFIG[args.mode]['use_intent']

print("=" * 70)
print(f"Ablation Study: {args.mode.upper()}")
print("=" * 70)
print(f"Config: use_grid={USE_GRID}, use_intent={USE_INTENT}")
print("=" * 70)

# ==================== 1. 加载数据 ====================
print("\n[1/8] Loading data...")

# 云服务器路径
geo_df = pd.read_csv('/root/Bigscity-LibCity/raw_data/foursquare_tky/foursquare_tky.geo')
dyna_df = pd.read_csv('/root/Bigscity-LibCity/raw_data/foursquare_tky/foursquare_tky.dyna')

with open('grid_profiles.json', 'r', encoding='utf-8') as f:
    grid_profiles = json.load(f)

with open('category_to_intent.json', 'r', encoding='utf-8') as f:
    category_to_intent = json.load(f)

print(f"POIs: {len(geo_df)}")
print(f"Check-ins: {len(dyna_df)}")
print(f"Grids: {len(grid_profiles)}")
print(f"Users: {dyna_df['entity_id'].nunique()}")

# ==================== 2. 构建POI到Grid的映射 ====================
print("\n[2/8] Building POI-to-Grid mapping...")

poi_to_grid = {}
poi_to_category = {}
poi_to_intent = {}

import ast

def parse_coordinates(coord_str):
    """Parse coordinates from string format: [lon, lat]"""
    if isinstance(coord_str, str):
        coords = ast.literal_eval(coord_str)
        return float(coords[1]), float(coords[0])  # Return (lat, lon)
    elif isinstance(coord_str, (list, tuple)):
        return float(coord_str[1]), float(coord_str[0])  # Return (lat, lon)
    else:
        raise ValueError(f"Cannot parse: {coord_str}")

for idx, row in geo_df.iterrows():
    poi_id = row['geo_id']
    lat, lon = parse_coordinates(row['coordinates'])  # Parse [lon, lat] → (lat, lon)
    category = row['venue_category_name']

    # POI → Grid (precision=6 for proper aggregation, ~1.2km)
    quadkey = pgh.encode(lat, lon, precision=6)
    poi_to_grid[poi_id] = quadkey

    # POI → Category → Intent
    poi_to_category[poi_id] = category
    poi_to_intent[poi_id] = category_to_intent.get(category, 'other')

print(f"POI-to-Grid mapping: {len(poi_to_grid)}")

# ==================== 3. Dataset ====================
class HybridPOIGridDataset(Dataset):
    """
    同时构建POI序列和Grid序列
    """

    def __init__(self, trajectories, geo_df, poi_to_grid, poi_to_intent,
                 grid_profiles, max_len=20):
        self.trajectories = trajectories
        self.geo_df = geo_df
        self.poi_to_grid = poi_to_grid
        self.poi_to_intent = poi_to_intent
        self.grid_profiles = grid_profiles
        self.max_len = max_len

        # Build vocabularies
        self.poi_vocab = {'<PAD>': 0, '<UNK>': 1}
        self.grid_vocab = {'<PAD>': 0, '<UNK>': 1}
        self.intent_vocab = {'<PAD>': 0, '<UNK>': 1}

        # POI vocab
        for poi_id in poi_to_grid.keys():
            if poi_id not in self.poi_vocab:
                self.poi_vocab[poi_id] = len(self.poi_vocab)

        # Grid vocab
        for grid_key in grid_profiles.keys():
            if grid_key not in self.grid_vocab:
                self.grid_vocab[grid_key] = len(self.grid_vocab)

        # Intent vocab
        for intent in set(poi_to_intent.values()):
            if intent not in self.intent_vocab:
                self.intent_vocab[intent] = len(self.intent_vocab)

        print(f"  POI vocab size: {len(self.poi_vocab)}")
        print(f"  Grid vocab size: {len(self.grid_vocab)}")
        print(f"  Intent vocab size: {len(self.intent_vocab)}")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        poi_seq_raw = traj['poi_sequence'][:self.max_len]

        # 构建序列
        poi_seq = []
        grid_seq = []
        intent_seq = []

        for poi_id in poi_seq_raw:
            # POI
            poi_vocab_id = self.poi_vocab.get(poi_id, 1)
            poi_seq.append(poi_vocab_id)

            # Grid
            grid_key = self.poi_to_grid.get(poi_id, '<UNK>')
            grid_vocab_id = self.grid_vocab.get(grid_key, 1)
            grid_seq.append(grid_vocab_id)

            # Intent
            intent = self.poi_to_intent.get(poi_id, 'other')
            intent_vocab_id = self.intent_vocab.get(intent, 1)
            intent_seq.append(intent_vocab_id)

        seq_len = len(poi_seq)

        # === CRITICAL: Extract target BEFORE padding ===
        target_poi_id = poi_seq[seq_len-1] if seq_len > 0 else 0
        target_grid_id = grid_seq[seq_len-1] if seq_len > 0 else 0
        target_intent_id = intent_seq[seq_len-1] if seq_len > 0 else 0

        # Extract Intent Distribution from the last Grid
        intent_dist = [0.125] * 8  # uniform default

        if seq_len > 0 and grid_seq[seq_len-1] > 1:
            # Reverse lookup: vocab_idx → grid_key
            idx_to_grid = {v: k for k, v in self.grid_vocab.items()}
            last_grid_key = idx_to_grid.get(grid_seq[seq_len-1], None)

            if last_grid_key and last_grid_key in self.grid_profiles:
                intent_dist_dict = self.grid_profiles[last_grid_key]['intent_dist']
                intent_dist = [intent_dist_dict.get(intent, 0.0)
                              for intent in ['commute', 'dining', 'shopping', 'work',
                                           'healthcare', 'recreation', 'residence', 'other']]

                # Normalize
                total = sum(intent_dist)
                if total > 0:
                    intent_dist = [x / total for x in intent_dist]
                else:
                    intent_dist = [0.125] * 8

        # Padding AFTER target extraction
        if seq_len < self.max_len:
            poi_seq += [0] * (self.max_len - seq_len)
            grid_seq += [0] * (self.max_len - seq_len)
            intent_seq += [0] * (self.max_len - seq_len)

        return {
            'poi_seq': torch.LongTensor(poi_seq[:seq_len-1]),  # input (without target)
            'grid_seq': torch.LongTensor(grid_seq[:seq_len-1]),
            'intent_seq': torch.LongTensor(intent_seq[:seq_len-1]),
            'intent_dist': torch.FloatTensor(intent_dist),
            'target_poi': target_poi_id,
            'target_grid': target_grid_id,
            'target_intent': target_intent_id,
            'seq_len': seq_len - 1 if seq_len > 0 else 0
        }


# ==================== 4. 模型架构 ====================
class IntentDistEncoder(nn.Module):
    """Encode Grid's Intent Distribution"""

    def __init__(self, output_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, output_dim)
        )

    def forward(self, intent_dist):
        return self.encoder(intent_dist)


class HybridPOIGridPredictor(nn.Module):
    """
    Hybrid架构：POI为主干，Grid为辅助

    Architecture:
        POI Embedding (128) ─┐
        Grid Embedding (64)  ├─→ Fusion (256) → Transformer → POI Prediction
        Intent Embedding (32) ┤
        Intent Dist (32)      ┘
    """

    def __init__(self, num_pois, num_grids, num_intents,
                 poi_dim=128, grid_dim=64, intent_dim=32, hidden_dim=256,
                 num_heads=8, num_layers=3, dropout=0.1,
                 use_grid=True, use_intent=True):
        """
        Args:
            use_grid: 是否使用Grid特征 (消融实验开关)
            use_intent: 是否使用Intent特征 (消融实验开关)
        """
        super().__init__()

        self.use_grid = use_grid
        self.use_intent = use_intent

        # === Backbone: POI Embedding ===
        self.poi_embedding = nn.Embedding(num_pois, poi_dim, padding_idx=0)

        # === Auxiliary: Grid + Intent (条件创建) ===
        if use_grid:
            self.grid_embedding = nn.Embedding(num_grids, grid_dim, padding_idx=0)
        else:
            self.grid_embedding = None

        if use_intent:
            self.intent_embedding = nn.Embedding(num_intents, intent_dim, padding_idx=0)
            self.intent_dist_encoder = IntentDistEncoder(output_dim=intent_dim)
        else:
            self.intent_embedding = None
            self.intent_dist_encoder = None

        # === Fusion Layer (动态计算输入维度) ===
        fusion_input_dim = poi_dim  # POI always included
        if use_grid:
            fusion_input_dim += grid_dim
        if use_intent:
            fusion_input_dim += intent_dim * 2  # intent_emb + intent_dist

        self.fusion = nn.Linear(fusion_input_dim, hidden_dim)

        # === Transformer Encoder ===
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-LN for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # === Output: POI Prediction ===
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
            poi_seq: [batch, seq_len] - POI sequence
            grid_seq: [batch, seq_len] - Grid sequence
            intent_seq: [batch, seq_len] - Intent sequence
            intent_dist: [batch, 8] - Grid's intent distribution
            seq_len: [batch] - Valid sequence lengths

        Returns:
            poi_logits: [batch, num_pois] - POI predictions
        """
        batch_size, seq_length = poi_seq.shape

        # === Embeddings (条件计算) ===
        poi_emb = self.poi_embedding(poi_seq)  # [batch, seq, poi_dim]

        # 动态构建embedding列表
        emb_list = [poi_emb]  # POI always included

        if self.use_grid:
            grid_emb = self.grid_embedding(grid_seq)  # [batch, seq, grid_dim]
            emb_list.append(grid_emb)

        if self.use_intent:
            intent_emb = self.intent_embedding(intent_seq)  # [batch, seq, intent_dim]
            emb_list.append(intent_emb)

            # Intent distribution (broadcast to sequence)
            intent_dist_emb = self.intent_dist_encoder(intent_dist)  # [batch, intent_dim]
            intent_dist_emb = intent_dist_emb.unsqueeze(1).expand(-1, seq_length, -1)
            emb_list.append(intent_dist_emb)

        # === Hierarchical Fusion ===
        fused_emb = torch.cat(emb_list, dim=-1)  # [batch, seq, fusion_input_dim]

        fused_emb = self.fusion(fused_emb)
        fused_emb = F.relu(fused_emb)
        fused_emb = self.dropout(fused_emb)

        # === Attention Mask ===
        mask = torch.arange(seq_length).expand(batch_size, seq_length).to(poi_seq.device)
        mask = mask >= seq_len.unsqueeze(1)

        # === Transformer Encoding ===
        encoded = self.transformer(fused_emb, src_key_padding_mask=mask)

        # === Last Valid Output ===
        last_idx = (seq_len - 1).clamp(min=0)
        last_output = encoded[torch.arange(batch_size), last_idx]  # [batch, hidden_dim]

        # === POI Prediction ===
        poi_logits = self.poi_head(last_output)  # [batch, num_pois]

        return poi_logits


# ==================== 5. 训练函数 ====================
def train_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    total_correct = 0
    total_samples = 0

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        poi_seq = batch['poi_seq'].to(device)
        grid_seq = batch['grid_seq'].to(device)
        intent_seq = batch['intent_seq'].to(device)
        intent_dist = batch['intent_dist'].to(device)
        target_poi = batch['target_poi'].to(device)
        seq_len = batch['seq_len'].to(device)

        optimizer.zero_grad()

        # Forward
        poi_logits = model(poi_seq, grid_seq, intent_seq, intent_dist, seq_len)

        # Loss
        loss = criterion(poi_logits, target_poi)

        # NaN detection
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\nWARNING: NaN/Inf loss at batch {batch_idx}")
            print(f"  Loss value: {loss.item()}")
            print(f"  Skipping this batch...")
            continue

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Metrics
        total_loss += loss.item()
        pred_poi = poi_logits.argmax(dim=-1)
        total_correct += (pred_poi == target_poi).sum().item()
        total_samples += target_poi.size(0)

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{total_correct/total_samples:.4f}'
        })

    avg_loss = total_loss / len(dataloader)
    avg_acc = total_correct / total_samples

    return avg_loss, avg_acc


def evaluate(model, dataloader, device, top_k=10):
    """
    Comprehensive evaluation with multiple metrics
    """
    model.eval()

    metrics = {
        'recall_at_1': 0,
        'recall_at_5': 0,
        'recall_at_10': 0,
        'ndcg_at_5': 0,
        'mrr': 0
    }

    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            poi_seq = batch['poi_seq'].to(device)
            grid_seq = batch['grid_seq'].to(device)
            intent_seq = batch['intent_seq'].to(device)
            intent_dist = batch['intent_dist'].to(device)
            target_poi = batch['target_poi'].to(device)
            seq_len = batch['seq_len'].to(device)

            # Forward
            poi_logits = model(poi_seq, grid_seq, intent_seq, intent_dist, seq_len)

            # Top-k predictions
            _, top_k_preds = torch.topk(poi_logits, k=min(top_k, poi_logits.size(-1)), dim=-1)

            # Move to CPU
            target_poi_cpu = target_poi.cpu().numpy()
            top_k_preds_cpu = top_k_preds.cpu().numpy()

            batch_size = len(target_poi_cpu)

            for i in range(batch_size):
                target = target_poi_cpu[i]
                preds = top_k_preds_cpu[i]

                # Recall@1
                if preds[0] == target:
                    metrics['recall_at_1'] += 1

                # Recall@5
                if target in preds[:5]:
                    metrics['recall_at_5'] += 1

                # Recall@10
                if target in preds[:10]:
                    metrics['recall_at_10'] += 1

                    # MRR
                    rank = np.where(preds[:10] == target)[0][0] + 1
                    metrics['mrr'] += 1.0 / rank

                # NDCG@5
                if target in preds[:5]:
                    rank = np.where(preds[:5] == target)[0][0] + 1
                    dcg = 1.0 / np.log2(rank + 1)
                    idcg = 1.0 / np.log2(2)
                    metrics['ndcg_at_5'] += dcg / idcg

                total_samples += 1

    # Average
    for key in metrics:
        metrics[key] /= total_samples

    return metrics


# ==================== 6. 主函数 ====================
def main():
    print("\n[3/8] Building trajectories with user-level split...")

    # Sort by user and time
    dyna_df_sorted = dyna_df.sort_values(['entity_id', 'time'])

    # === User-Level Split (避免数据泄漏) ===
    users = dyna_df_sorted['entity_id'].unique()
    print(f"Total users: {len(users)}")

    train_users, test_users = train_test_split(users, test_size=0.2, random_state=42)
    train_users, val_users = train_test_split(train_users, test_size=0.1, random_state=42)

    print(f"Train users: {len(train_users)}")
    print(f"Val users: {len(val_users)}")
    print(f"Test users: {len(test_users)}")

    # Build trajectories for each user set
    def build_trajectories_for_users(user_list):
        trajectories = []
        for user_id in user_list:
            user_group = dyna_df_sorted[dyna_df_sorted['entity_id'] == user_id]
            poi_seq = user_group['location'].tolist()
            timestamps = user_group['time'].tolist()

            session_len = 10
            for i in range(len(poi_seq) - session_len):
                trajectories.append({
                    'user_id': user_id,
                    'poi_sequence': poi_seq[i:i+session_len+1],
                    'timestamps': timestamps[i:i+session_len+1]
                })
        return trajectories

    train_trajs = build_trajectories_for_users(train_users)
    val_trajs = build_trajectories_for_users(val_users)
    test_trajs = build_trajectories_for_users(test_users)

    print(f"Train trajectories: {len(train_trajs)}")
    print(f"Val trajectories: {len(val_trajs)}")
    print(f"Test trajectories: {len(test_trajs)}")

    # Verify no user overlap
    train_user_set = set(train_users)
    val_user_set = set(val_users)
    test_user_set = set(test_users)

    assert len(train_user_set & test_user_set) == 0, "Train-Test user overlap!"
    assert len(train_user_set & val_user_set) == 0, "Train-Val user overlap!"
    assert len(val_user_set & test_user_set) == 0, "Val-Test user overlap!"
    print("✓ No user overlap - User-level split is correct!")

    # ==================== 7. Create Datasets ====================
    print("\n[4/8] Creating datasets...")

    train_dataset = HybridPOIGridDataset(
        train_trajs, geo_df, poi_to_grid, poi_to_intent, grid_profiles
    )
    val_dataset = HybridPOIGridDataset(
        val_trajs, geo_df, poi_to_grid, poi_to_intent, grid_profiles
    )
    test_dataset = HybridPOIGridDataset(
        test_trajs, geo_df, poi_to_grid, poi_to_intent, grid_profiles
    )

    # Share vocabularies
    val_dataset.poi_vocab = train_dataset.poi_vocab
    val_dataset.grid_vocab = train_dataset.grid_vocab
    val_dataset.intent_vocab = train_dataset.intent_vocab

    test_dataset.poi_vocab = train_dataset.poi_vocab
    test_dataset.grid_vocab = train_dataset.grid_vocab
    test_dataset.intent_vocab = train_dataset.intent_vocab

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=4)  # 128 → 256
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=4)

    # ==================== 8. Initialize Model ====================
    print("\n[5/8] Initializing model...")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = HybridPOIGridPredictor(
        num_pois=len(train_dataset.poi_vocab),
        num_grids=len(train_dataset.grid_vocab),
        num_intents=len(train_dataset.intent_vocab),
        poi_dim=256,      # 使用256-dim配置(最优)
        grid_dim=128,
        intent_dim=64,
        hidden_dim=512,
        num_heads=8,
        num_layers=4,
        dropout=0.2,
        use_grid=USE_GRID,      # 消融开关
        use_intent=USE_INTENT   # 消融开关
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Optimizer (增大学习率)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)  # 0.0001 → 0.001

    # Scheduler (使用Cosine Annealing with Warm Restarts)
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-5)

    # ==================== 9. Training Loop ====================
    print("\n[6/8] Training...")
    print("=" * 60)

    best_val_acc = 0
    patience = 5
    patience_counter = 0

    for epoch in range(1, 16):  # 15 epochs
        print(f"\nEpoch {epoch}/15:")

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, epoch)

        # Validate
        val_metrics = evaluate(model, val_loader, device)

        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Recall@1: {val_metrics['recall_at_1']:.4f} ({val_metrics['recall_at_1']*100:.2f}%)")
        print(f"  Val Recall@5: {val_metrics['recall_at_5']:.4f} ({val_metrics['recall_at_5']*100:.2f}%)")
        print(f"  Val NDCG@5:   {val_metrics['ndcg_at_5']:.4f}")
        print(f"  Val MRR:      {val_metrics['mrr']:.4f}")

        scheduler.step()

        # Save best model
        if val_metrics['recall_at_5'] > best_val_acc:
            best_val_acc = val_metrics['recall_at_5']
            model_path = f'best_model_{args.mode}.pt'
            torch.save(model.state_dict(), model_path)
            print(f"  ✓ Best model saved to {model_path} (Val Recall@5: {best_val_acc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"\n✓ Early stopping at epoch {epoch}")
            break

    # ==================== 10. Final Test ====================
    print("\n[7/8] Final Test Evaluation...")
    print("=" * 60)

    model_path = f'best_model_{args.mode}.pt'
    model.load_state_dict(torch.load(model_path))
    test_metrics = evaluate(model, test_loader, device)

    print(f"\n{'='*70}")
    print("FINAL TEST RESULTS:")
    print(f"{'='*70}")
    print(f"\n[Core Metrics]")
    print(f"  Recall@1:  {test_metrics['recall_at_1']:.4f} ({test_metrics['recall_at_1']*100:.2f}%)")
    print(f"  Recall@5:  {test_metrics['recall_at_5']:.4f} ({test_metrics['recall_at_5']*100:.2f}%)")
    print(f"  Recall@10: {test_metrics['recall_at_10']:.4f} ({test_metrics['recall_at_10']*100:.2f}%)")

    print(f"\n[Ranking Metrics]")
    print(f"  NDCG@5:    {test_metrics['ndcg_at_5']:.4f}")
    print(f"  MRR:       {test_metrics['mrr']:.4f}")

    # Comparison with baselines
    print(f"\n{'='*70}")
    print("Comparison with Baselines:")
    print(f"{'='*70}")

    baseline_recall5 = 0.4029  # DeepMove

    print(f"\n  DeepMove:")
    print(f"    Recall@5: 40.29%")
    print(f"  Ours (Hybrid):")
    print(f"    Recall@5: {test_metrics['recall_at_5']*100:.2f}%")

    if test_metrics['recall_at_5'] > baseline_recall5:
        improvement = (test_metrics['recall_at_5'] - baseline_recall5) / baseline_recall5 * 100
        print(f"    Improvement: +{improvement:.1f}%")

    print(f"\n{'='*70}")

    # ==================== 11. Save Results ====================
    print("\n[8/8] Saving results...")

    results = {
        'model': f'Ablation_{args.mode}',
        'architecture': {
            'mode': args.mode,
            'use_grid': USE_GRID,
            'use_intent': USE_INTENT,
            'backbone': 'POI Embedding',
            'fusion': 'Hierarchical Concatenation',
            'encoder': 'Transformer (4 layers, 8 heads)'
        },
        'test_metrics': {
            'recall_at_1': float(test_metrics['recall_at_1']),
            'recall_at_5': float(test_metrics['recall_at_5']),
            'recall_at_10': float(test_metrics['recall_at_10']),
            'ndcg_at_5': float(test_metrics['ndcg_at_5']),
            'mrr': float(test_metrics['mrr'])
        },
        'model_size': {
            'total_params': total_params,
            'trainable_params': trainable_params
        },
        'vocab_sizes': {
            'num_pois': len(train_dataset.poi_vocab),
            'num_grids': len(train_dataset.grid_vocab),
            'num_intents': len(train_dataset.intent_vocab)
        },
        'baseline_comparison': {
            'deepmove_recall_at_5': 0.4029,
            'improvement': float((test_metrics['recall_at_5'] - 0.4029) / 0.4029 * 100) if test_metrics['recall_at_5'] > 0.4029 else None
        }
    }

    results_file = f'ablation_results_{args.mode}.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"✓ Results saved to {results_file}")
    print(f"✓ Model saved to {model_path}")
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
