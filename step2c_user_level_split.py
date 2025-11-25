"""
Step 2c: Grid-based Intent轨迹预测模型 (User-Level Split版本)
支持不同 Quadkey Level 和 w/ or w/o Intent
"""

import pandas as pd
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from collections import defaultdict, Counter
from tqdm import tqdm
import argparse

# ==================== 命令行参数 ====================
parser = argparse.ArgumentParser(description='Grid Granularity Experiment with optional Intent')
parser.add_argument('--level', type=int, default=15, choices=[13, 14, 15, 16],
                   help='Quadkey level (13=~2-5km, 14=~1-2km, 15=~500m-1km, 16=~250-500m)')
parser.add_argument('--use_intent', action='store_true',
                   help='Use Intent features (default: Grid-only)')
args = parser.parse_args()

LEVEL = args.level
USE_INTENT = args.use_intent

print("=" * 70)
print(f"Grid Granularity Experiment: Level {LEVEL} ({'w/ Intent' if USE_INTENT else 'w/o Intent'})")
print("=" * 70)

# ==================== 1. 加载Grid映射 ====================
print(f"\nLoading Grid mapping (Level {LEVEL})...")
grid_mapping_file = f'grid_mapping_level{LEVEL}.json'
with open(grid_mapping_file, 'r', encoding='utf-8') as f:
    grid_data = json.load(f)

poi_to_grid = {int(k): v for k, v in grid_data['poi_to_grid'].items()}
grid_profiles = grid_data['grid_profiles']

print(f"Loaded {len(grid_profiles)} grids for {len(poi_to_grid)} POIs")

with open('category_to_intent.json', 'r', encoding='utf-8') as f:
    category_to_intent = json.load(f)


# ==================== Intent List ====================
INTENT_LIST = ['commute', 'dining', 'healthcare', 'other', 'recreation', 'residence', 'shopping', 'work']

# ==================== 2. Grid数据集 (支持 w/ 或 w/o Intent) ====================
class GridIntentTrajectoryDataset(Dataset):
    """Grid-based 轨迹数据集，支持可选的Intent特征"""

    def __init__(self, trajectories, poi_to_grid, grid_profiles, use_intent=True, max_len=20):
        self.trajectories = trajectories
        self.poi_to_grid = poi_to_grid
        self.grid_profiles = grid_profiles
        self.use_intent = use_intent
        self.max_len = max_len

        # 构建Grid vocab
        self.grid_vocab = {'<PAD>': 0, '<UNK>': 1}
        for grid_id in grid_profiles.keys():
            if grid_id not in self.grid_vocab:
                self.grid_vocab[grid_id] = len(self.grid_vocab)

        # 构建Intent vocab (如果使用Intent)
        self.intent_vocab = {'<PAD>': 0, '<UNK>': 1}
        if use_intent:
            for intent in INTENT_LIST:
                if intent not in self.intent_vocab:
                    self.intent_vocab[intent] = len(self.intent_vocab)

        print(f"Grid vocab size: {len(self.grid_vocab)}")
        if use_intent:
            print(f"Intent vocab size: {len(self.intent_vocab)}")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        traj = self.trajectories[idx]

        # 提取POI序列
        poi_seq = traj['poi_sequence'][:self.max_len]

        # 转换为Grid序列
        grid_seq = []
        intent_seq = []

        for poi_id in poi_seq:
            # POI → Grid
            grid_id = self.poi_to_grid.get(poi_id, None)

            if grid_id and grid_id in self.grid_profiles:
                # 获取Grid的dominant intent
                profile = self.grid_profiles[grid_id]
                dominant_intent = profile.get('dominant_intent', 'other')

                grid_seq.append(self.grid_vocab.get(grid_id, 1))
                intent_seq.append(self.intent_vocab.get(dominant_intent, 1))
            else:
                grid_seq.append(1)  # <UNK>
                intent_seq.append(1)

        # Padding
        seq_len = len(grid_seq)
        if seq_len < self.max_len:
            grid_seq += [0] * (self.max_len - seq_len)
            intent_seq += [0] * (self.max_len - seq_len)

        # Extract target BEFORE padding
        target_grid_id = grid_seq[seq_len-1] if seq_len > 0 else 0
        target_intent_id = intent_seq[seq_len-1] if seq_len > 0 else 0

        # Intent分布特征 (仅在 use_intent=True 时)
        if self.use_intent:
            last_valid_idx = seq_len - 1 if seq_len > 0 else 0
            intent_dist = [0.125] * 8

            if last_valid_idx > 0 and grid_seq[last_valid_idx] > 1:
                grid_vocab_idx = grid_seq[last_valid_idx]
                idx_to_grid = {v: k for k, v in self.grid_vocab.items()}
                last_grid_id = idx_to_grid.get(grid_vocab_idx, None)

                if last_grid_id and last_grid_id in self.grid_profiles:
                    intent_dist_dict = self.grid_profiles[last_grid_id]['intent_dist']
                    intent_dist = [intent_dist_dict.get(intent, 0.0) for intent in INTENT_LIST]

                    total = sum(intent_dist)
                    if total > 0:
                        intent_dist = [x / total for x in intent_dist]
                    else:
                        intent_dist = [0.125] * 8

            return {
                'grid_seq': torch.LongTensor(grid_seq[:seq_len-1]),
                'intent_seq': torch.LongTensor(intent_seq[:seq_len-1]),
                'intent_dist': torch.FloatTensor(intent_dist),
                'target_grid': target_grid_id,
                'target_intent': target_intent_id,
                'seq_len': seq_len - 1 if seq_len > 0 else 0
            }
        else:
            # Grid-only mode (no Intent)
            return {
                'grid_seq': torch.LongTensor(grid_seq[:seq_len-1]),
                'target_grid': target_grid_id,
                'seq_len': seq_len - 1 if seq_len > 0 else 0
            }


# ==================== 3. 模型 ====================
class GridOnlyPredictor(nn.Module):
    """Grid-only Predictor (no Intent)"""
    def __init__(self, num_grids, grid_dim=128, hidden_dim=256,
                 num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()

        self.grid_embedding = nn.Embedding(num_grids, grid_dim, padding_idx=0)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=grid_dim,
            nhead=num_heads,
            dim_feedforward=grid_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.grid_head = nn.Linear(grid_dim, num_grids)
        self.dropout = nn.Dropout(dropout)

    def forward(self, grid_seq, seq_len):
        batch_size, seq_length = grid_seq.shape

        grid_emb = self.grid_embedding(grid_seq)
        grid_emb = self.dropout(grid_emb)

        mask = torch.arange(seq_length).expand(batch_size, seq_length).to(grid_seq.device)
        mask = mask >= seq_len.unsqueeze(1)

        encoded = self.transformer(grid_emb, src_key_padding_mask=mask)

        last_idx = (seq_len - 1).clamp(min=0)
        last_output = encoded[torch.arange(batch_size), last_idx]

        grid_logits = self.grid_head(last_output)

        return grid_logits


class GridIntentPredictor(nn.Module):
    """Grid + Intent Predictor"""
    def __init__(self, num_grids, num_intents, grid_dim=128, intent_dim=64,
                 hidden_dim=256, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()

        self.grid_embedding = nn.Embedding(num_grids, grid_dim, padding_idx=0)
        self.intent_embedding = nn.Embedding(num_intents, intent_dim, padding_idx=0)

        self.intent_dist_encoder = nn.Sequential(
            nn.Linear(8, intent_dim),
            nn.ReLU(),
            nn.Linear(intent_dim, intent_dim)
        )

        self.fusion = nn.Linear(grid_dim + intent_dim * 2, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.grid_head = nn.Linear(hidden_dim, num_grids)
        self.intent_head = nn.Linear(hidden_dim, num_intents)

        self.dropout = nn.Dropout(dropout)

    def forward(self, grid_seq, intent_seq, intent_dist, seq_len):
        batch_size, seq_length = grid_seq.shape

        grid_emb = self.grid_embedding(grid_seq)
        intent_emb = self.intent_embedding(intent_seq)

        intent_dist_emb = self.intent_dist_encoder(intent_dist)
        intent_dist_emb = intent_dist_emb.unsqueeze(1).expand(-1, seq_length, -1)

        fused_emb = torch.cat([grid_emb, intent_emb, intent_dist_emb], dim=-1)
        fused_emb = self.fusion(fused_emb)
        fused_emb = self.dropout(fused_emb)

        mask = torch.arange(seq_length).expand(batch_size, seq_length).to(grid_seq.device)
        mask = mask >= seq_len.unsqueeze(1)

        encoded = self.transformer(fused_emb, src_key_padding_mask=mask)

        last_idx = (seq_len - 1).clamp(min=0)
        last_output = encoded[torch.arange(batch_size), last_idx]

        grid_logits = self.grid_head(last_output)
        intent_logits = self.intent_head(last_output)

        return grid_logits, intent_logits


# ==================== 4. 训练和评估 ====================
def train_epoch(model, dataloader, optimizer, device, use_intent=True):
    model.train()
    total_loss = 0
    total_correct = 0
    total_samples = 0

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for batch in tqdm(dataloader, desc="Training"):
        grid_seq = batch['grid_seq'].to(device)
        target_grid = batch['target_grid'].to(device)
        seq_len = batch['seq_len'].to(device)

        optimizer.zero_grad()

        if use_intent:
            intent_seq = batch['intent_seq'].to(device)
            intent_dist = batch['intent_dist'].to(device)
            target_intent = batch['target_intent'].to(device)

            grid_logits, intent_logits = model(grid_seq, intent_seq, intent_dist, seq_len)

            grid_loss = criterion(grid_logits, target_grid)
            intent_loss = criterion(intent_logits, target_intent)
            loss = grid_loss + 0.5 * intent_loss
        else:
            grid_logits = model(grid_seq, seq_len)
            loss = criterion(grid_logits, target_grid)

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\nWARNING: NaN/Inf loss detected! Skipping batch...")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        pred_grid = grid_logits.argmax(dim=-1)
        total_correct += (pred_grid == target_grid).sum().item()
        total_samples += target_grid.size(0)

    return total_loss / len(dataloader), total_correct / total_samples


def evaluate(model, dataloader, device, use_intent=True, top_k=5):
    model.eval()
    total_correct_at_1 = 0
    total_correct_at_5 = 0
    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            grid_seq = batch['grid_seq'].to(device)
            target_grid = batch['target_grid'].to(device)
            seq_len = batch['seq_len'].to(device)

            if use_intent:
                intent_seq = batch['intent_seq'].to(device)
                intent_dist = batch['intent_dist'].to(device)
                grid_logits, _ = model(grid_seq, intent_seq, intent_dist, seq_len)
            else:
                grid_logits = model(grid_seq, seq_len)

            _, top_k_preds = torch.topk(grid_logits, k=top_k, dim=-1)

            correct_at_1 = (top_k_preds[:, 0] == target_grid).sum().item()
            correct_at_5 = sum([(target in preds) for target, preds in zip(target_grid, top_k_preds)])

            total_correct_at_1 += correct_at_1
            total_correct_at_5 += correct_at_5
            total_samples += target_grid.size(0)

    acc_at_1 = total_correct_at_1 / total_samples
    acc_at_5 = total_correct_at_5 / total_samples

    return acc_at_1, acc_at_5


# ==================== 5. 主函数 (USER-LEVEL SPLIT!) ====================
def main():
    print("="*60)
    print("Grid-based Intent Trajectory Prediction")
    print("(User-Level Split - No Data Leakage)")
    print("="*60)

    # 加载数据
    print("\nLoading data...")
    dyna_df = pd.read_csv('foursquare_tky/foursquare_tky.dyna')
    dyna_df = dyna_df.sort_values(['entity_id', 'time'])

    # ========== KEY FIX: User-Level Split ==========
    print("\n[User-Level Split] Splitting users first...")

    # 1. 获取所有用户
    users = dyna_df['entity_id'].unique()
    print(f"Total users: {len(users)}")

    # 2. 用户级别划分
    train_users, test_users = train_test_split(users, test_size=0.2, random_state=42)
    train_users, val_users = train_test_split(train_users, test_size=0.1, random_state=42)

    print(f"Train users: {len(train_users)}")
    print(f"Val users: {len(val_users)}")
    print(f"Test users: {len(test_users)}")

    # 3. 为每个用户集构建轨迹
    def build_trajectories_for_users(user_list):
        trajectories = []
        for user_id in user_list:
            user_group = dyna_df[dyna_df['entity_id'] == user_id]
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

    print("\nBuilding trajectories for each split...")
    train_trajs = build_trajectories_for_users(train_users)
    val_trajs = build_trajectories_for_users(val_users)
    test_trajs = build_trajectories_for_users(test_users)

    print(f"Train trajectories: {len(train_trajs)}")
    print(f"Val trajectories: {len(val_trajs)}")
    print(f"Test trajectories: {len(test_trajs)}")

    # 验证无用户重叠
    train_user_set = set(train_users)
    val_user_set = set(val_users)
    test_user_set = set(test_users)

    assert len(train_user_set & test_user_set) == 0, "Train-Test user overlap!"
    assert len(train_user_set & val_user_set) == 0, "Train-Val user overlap!"
    assert len(val_user_set & test_user_set) == 0, "Val-Test user overlap!"
    print("\nNo user overlap detected! User-level split is correct.")
    # ==============================================

    # 创建数据集 (根据 USE_INTENT 标志)
    train_dataset = GridIntentTrajectoryDataset(train_trajs, poi_to_grid, grid_profiles, use_intent=USE_INTENT)
    val_dataset = GridIntentTrajectoryDataset(val_trajs, poi_to_grid, grid_profiles, use_intent=USE_INTENT)
    test_dataset = GridIntentTrajectoryDataset(test_trajs, poi_to_grid, grid_profiles, use_intent=USE_INTENT)

    # Share vocab
    val_dataset.grid_vocab = train_dataset.grid_vocab
    test_dataset.grid_vocab = train_dataset.grid_vocab
    if USE_INTENT:
        val_dataset.intent_vocab = train_dataset.intent_vocab
        test_dataset.intent_vocab = train_dataset.intent_vocab

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=0)

    # 初始化模型 (根据 USE_INTENT 选择模型)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    if USE_INTENT:
        model = GridIntentPredictor(
            num_grids=len(train_dataset.grid_vocab),
            num_intents=len(train_dataset.intent_vocab),
            grid_dim=128,
            intent_dim=64,
            hidden_dim=256,
            num_heads=4,
            num_layers=2
        ).to(device)
    else:
        model = GridOnlyPredictor(
            num_grids=len(train_dataset.grid_vocab),
            grid_dim=128,
            hidden_dim=256,
            num_heads=4,
            num_layers=2
        ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel Parameters: {num_params:,} (~{num_params/1e6:.2f}M)")

    # Learning rate: scaled with batch_size (Linear Scaling Rule)
    # batch=64 → lr=0.0001, so batch=256 (4x) → lr=0.0004 (4x)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=1e-4)

    # Optional: Warmup + Cosine Decay for better convergence
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5)

    # 训练
    print("\n" + "="*60)
    print("Training (User-Level Split)")
    print("="*60)

    best_acc = 0
    model_save_name = f'best_model_level{LEVEL}_{"intent" if USE_INTENT else "noIntent"}.pt'

    for epoch in range(10):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, use_intent=USE_INTENT)
        val_acc_at_1, val_acc_at_5 = evaluate(model, val_loader, device, use_intent=USE_INTENT)

        print(f"\nEpoch {epoch+1}/10:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Acc@1: {val_acc_at_1:.4f}, Val Acc@5: {val_acc_at_5:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

        scheduler.step()

        if val_acc_at_5 > best_acc:
            best_acc = val_acc_at_5
            torch.save(model.state_dict(), model_save_name)
            print(f"  >> Best model saved (Acc@5: {best_acc:.4f})")

    # 测试
    print("\n" + "="*60)
    print(f"Final Test Results: Level {LEVEL} ({'w/ Intent' if USE_INTENT else 'w/o Intent'})")
    print("="*60)
    model.load_state_dict(torch.load(model_save_name))
    test_acc_at_1, test_acc_at_5 = evaluate(model, test_loader, device, use_intent=USE_INTENT)

    print(f"\nTest Acc@1: {test_acc_at_1:.4f}")
    print(f"Test Acc@5: {test_acc_at_5:.4f}")

    # 保存结果
    results = {
        'level': LEVEL,
        'use_intent': USE_INTENT,
        'test_acc_at_1': float(test_acc_at_1),
        'test_acc_at_5': float(test_acc_at_5),
        'num_grids': len(train_dataset.grid_vocab),
        'num_intents': len(train_dataset.intent_vocab) if USE_INTENT else 0,
        'model_params': num_params,
        'split_method': 'user_level',
        'num_train_users': len(train_users),
        'num_val_users': len(val_users),
        'num_test_users': len(test_users),
        'architecture': f'Grid {"+ Intent" if USE_INTENT else "Only"} Hierarchical Transformer'
    }

    result_file = f'results_level{LEVEL}_{"intent" if USE_INTENT else "noIntent"}.json'
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {result_file}")
    print("="*60)


if __name__ == '__main__':
    main()
