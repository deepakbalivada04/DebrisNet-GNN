# DebrisNet-GNN: Space Debris Fragmentation Cascade Prediction

## Overview

DebrisNet-GNN is a Graph Neural Network (GNN) pipeline for predicting fragmentation cascade risks in Low Earth Orbit (LEO) space debris populations. The system models debris objects as nodes in a graph, with edges representing collision proximity relationships (within 500 km), and uses GraphSAGE to classify objects by their cascade risk potential.

## Space Situational Awareness Context

**Kessler Syndrome** describes a cascade scenario where collisions between debris objects generate more debris, exponentially increasing collision probability. This project addresses cascade risk prediction by:
- Modeling debris as proximity graphs (500 km threshold)
- Learning spatial patterns in high-density orbital regions
- Identifying "hotspot" clusters prone to cascade events

## Architecture

### Dataset
- **Size**: 1,200 synthetic LEO debris objects
- **Orbital Parameters**: Semi-major axis, inclination, eccentricity, RAAN, mean motion, velocity
- **Altitude Range**: 400-1200 km (typical LEO)
- **Labels**: Binary cascade risk (1 = high-density cluster member, 0 = isolated)
- **Graph Construction**: Radius-based edges for objects within 500 km

### Model: GraphSAGE (3-layer)
```
Input (6 features) → 64 hidden units (SAGEConv + ReLU + Dropout 0.2)
                  → 32 hidden units (SAGEConv + ReLU + Dropout 0.2)  
                  → 1 output (Linear + Sigmoid)
```

**Why GraphSAGE?**
- Scalable to large debris populations
- Inductive learning (generalizes to new objects)
- Efficient neighbor sampling for sparse graphs

### Performance Targets
- Training Time: <5 minutes (50-100 epochs)
- Accuracy: ≥95%
- F1-Score: ≥0.93
- Cascade Detection Rate: ≥90% (recall for high-risk class)

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the complete pipeline:

```bash
python debris_gnn_pipeline.py
```

This will:
1. Generate synthetic debris dataset (or load from CelesTrak if available)
2. Construct proximity graph
3. Train GraphSAGE model
4. Evaluate on test set
5. Generate visualizations in `outputs/` directory

## Outputs

### Model & Metrics
- `outputs/debris_gnn_model.pth` - Trained model checkpoint
- `outputs/metrics.json` - Accuracy, F1-Score, Cascade Detection Rate

### Visualizations
1. **Training Curves** (`training_curves.png`)
   - Loss and accuracy evolution over epochs
   - Train vs. validation comparison

2. **3D Orbital Graph** (`orbital_graph_3d.html`)
   - Interactive Plotly visualization
   - Nodes colored by predicted cascade risk (Blue=Safe, Red=High-Risk)
   - Node size indicates connectivity (degree)
   - Edges show collision proximity relationships

3. **Cascade Heatmap** (`cascade_heatmap.png`)
   - Edge density across LEO altitude-inclination bins
   - Identifies fragmentation "hotspots" (e.g., sun-synchronous orbit shell at ~800 km)

## Technical Details

### Data Generation
Mock CelesTrak TLE downloader with fallback to synthetic generator. Synthetic data uses:
- **Semi-major axis**: 6,778-7,578 km (Gaussian, μ=7,178 km)
- **Inclination**: 0-120° (weighted toward sun-synchronous ~98°)
- **Eccentricity**: 0.0001-0.05 (near-circular LEO)
- **Cascade Risk Labels**: DBSCAN clustering on orbital space (high-density → Risk=1)

### Training Configuration
- Optimizer: Adam (lr=0.01, weight_decay=5e-4)
- Loss: Binary Cross-Entropy with class weighting
- Early Stopping: Patience=10 epochs
- Data Split: 70% train / 15% validation / 15% test

## Domain References

- **Kessler Syndrome**: J.C. Kessler & B.G. Cour-Palais (1978)
- **LEO Debris Population**: ESA Space Debris Office Annual Reports
- **Graph Neural Networks for SSA**: Izzo et al. (2019), "Graph Neural Networks for Orbital Mechanics"

## Author

Built for Space Situational Awareness (SSA) applications in orbital debris management.
