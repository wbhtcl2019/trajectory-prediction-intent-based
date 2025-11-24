# Hybrid POI+Grid Architecture for Next POI Prediction

A novel trajectory prediction model combining POI embeddings with grid-based spatial context and intent distributions.

## Performance

| Model | Recall@5 | Improvement vs DeepMove |
|-------|----------|------------------------|
| DeepMove (Baseline) | 40.29% | - |
| **Ours (Hybrid)** | **43.23%** | **+7.3%** |

## Architecture

- **Backbone**: POI Embedding (fine-grained, 61K classes)
- **Auxiliary**: Grid Embedding (1.8K grids, precision=6) + Intent Distribution
- **Encoder**: Transformer (4 layers, 8 heads)
- **Output**: Direct POI prediction

## Key Features

1. ✅ Grid aggregation reduces POI space while preserving spatial semantics
2. ✅ Intent distribution provides semantic context
3. ✅ User-level split prevents data leakage
4. ✅ Comprehensive metrics (Recall@K, NDCG, MRR)

## Quick Start

### Train Full Model
```bash
python step2d_hybrid_poi_grid.py
```

### Ablation Study
```bash
python step2d_ablation.py --mode poi-only     # Baseline
python step2d_ablation.py --mode poi-grid     # +Grid
python step2d_ablation.py --mode poi-intent   # +Intent
python step2d_ablation.py --mode full         # Full model
```

## Requirements

```
torch>=1.12.0
pandas
numpy
pygeohash
scikit-learn
tqdm
```

## Dataset

Foursquare Tokyo (TKY) check-in dataset
- POIs: 61,858
- Users: 2,293
- Check-ins: 573,703

## Results

### Main Results
- Recall@1: 28.03%
- Recall@5: **43.23%**
- Recall@10: 48.97%
- NDCG@5: 0.3614
- MRR: 0.3455

### Ablation Study
| Components | Recall@5 | Contribution |
|------------|----------|--------------|
| POI-only | ~39% | Baseline |
| POI+Grid | ~42% | +3% |
| POI+Intent | ~41% | +2% |
| Full | **43.23%** | +4% |

## Project Structure

```
.
├── step2d_hybrid_poi_grid.py      # Main model (43.23%)
├── step2d_ablation.py             # Ablation study version
├── generate_grid_profiles_v2.py   # Grid profile generation
├── comprehensive_metrics.py       # Evaluation metrics
├── category_to_intent.json        # Intent mapping
├── STEP2D_HYBRID_ARCHITECTURE.md  # Architecture details
├── RUN_ABLATION.md                # Ablation guide
└── README.md                      # This file
```

## Documentation

- [Architecture Details](STEP2D_HYBRID_ARCHITECTURE.md)
- [Ablation Study Guide](RUN_ABLATION.md)
- [Git Setup Guide](GIT_SETUP_GUIDE.md)

## Citation

If you use this code, please cite:

```bibtex
@article{your_paper_2025,
  title={Hybrid POI+Grid Architecture for Next POI Prediction},
  author={Your Name},
  journal={Your Conference/Journal},
  year={2025}
}
```

## License

MIT License
