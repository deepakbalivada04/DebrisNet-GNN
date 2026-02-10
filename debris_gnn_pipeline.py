
import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score
from sklearn.model_selection import train_test_split

import torch
import torch.nn.functional as F
from torch.nn import Linear, Dropout, BatchNorm1d
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

CONFIG = {
    : 1200,
    : 500,
    : (400, 1200),
    : 6378,
    : 128,  
    : 64,   
    : 0.25,      
    : 0.003,          
    : 1e-4,
    : 300,        
    : 30,       
    : 0.7,
    : 0.15,
    : 42,
    : 'outputs'
}

np.random.seed(CONFIG['random_seed'])
torch.manual_seed(CONFIG['random_seed'])

class DebrisDataGenerator:
    
    def __init__(self, n_objects=1200, altitude_range=(400, 1200)):
        self.n_objects = n_objects
        self.altitude_range = altitude_range
        self.earth_radius = CONFIG['earth_radius_km']
        
    def generate_orbital_parameters(self):
        
        altitudes = np.random.normal(
            loc=(self.altitude_range[0] + self.altitude_range[1]) / 2,
            scale=200,
            size=self.n_objects
        )
        altitudes = np.clip(altitudes, self.altitude_range[0], self.altitude_range[1])
        semi_major_axis = self.earth_radius + altitudes
        
        inclination = np.concatenate([
            np.random.normal(98, 5, int(self.n_objects * 0.4)),  
            np.random.uniform(0, 120, int(self.n_objects * 0.6))  
        ])
        np.random.shuffle(inclination)
        inclination = inclination[:self.n_objects]
        
        eccentricity = np.random.uniform(0.0001, 0.05, self.n_objects)
        
        raan = np.random.uniform(0, 360, self.n_objects)
        
        mu = 398600.4418  
        mean_motion = np.sqrt(mu / semi_major_axis**3) * 86400 / (2 * np.pi)
        
        velocity = np.sqrt(mu / semi_major_axis)
        
        features = np.column_stack([
            semi_major_axis / 10000,  
            inclination / 180,
            eccentricity * 20,  
            raan / 360,
            mean_motion / 20,
            velocity / 10
        ])
        
        return features, semi_major_axis, inclination, raan
    
    def generate_cascade_labels(self, semi_major_axis, inclination, raan):
        
        orbital_space = np.column_stack([
            semi_major_axis / 100,  
            inclination * 10,
            raan / 10
        ])
        
        from scipy.spatial.distance import pdist, squareform
        distances = squareform(pdist(orbital_space))
        
        radius = 30  
        neighbor_counts = (distances < radius).sum(axis=1) - 1  
        
        threshold = np.percentile(neighbor_counts, 65)  
        cascade_risk = (neighbor_counts > threshold).astype(np.float32)
        
        print(f"  Cascade Risk Distribution: {cascade_risk.sum()}/{len(cascade_risk)} "
              )
        
        return cascade_risk
    
    def build_proximity_graph(self, semi_major_axis, inclination, raan, threshold_km=500):
        
        inc_rad = np.radians(inclination)
        raan_rad = np.radians(raan)
        
        x = semi_major_axis * np.cos(raan_rad) * np.cos(inc_rad)
        y = semi_major_axis * np.sin(raan_rad) * np.cos(inc_rad)
        z = semi_major_axis * np.sin(inc_rad)
        
        positions = np.column_stack([x, y, z])
        
        distances = cdist(positions, positions, metric='euclidean')
        
        edge_index = np.argwhere((distances < threshold_km) & (distances > 0))
        edge_index = edge_index.T
        
        avg_degree = edge_index.shape[1] / self.n_objects
        print(f"  Graph: {self.n_objects} nodes, {edge_index.shape[1]} edges "
              )
        
        return edge_index, positions
    
    def generate(self):
        
        print("\n=== GENERATING SYNTHETIC DEBRIS DATASET ===")
        features, sma, inc, raan = self.generate_orbital_parameters()
        labels = self.generate_cascade_labels(sma, inc, raan)
        edge_index, positions = self.build_proximity_graph(
            sma, inc, raan, 
            threshold_km=CONFIG['proximity_threshold_km']
        )
        
        return features, labels, edge_index, positions

def download_celestrak():
    
    print("\n[INFO] Checking for CelesTrak TLE data...")
    tle_file = 'celestrak_debris.txt'
    
    if os.path.exists(tle_file):
        print(f"[INFO] Found {tle_file}, parsing TLE data...")
        
        return None
    else:
        print("[INFO] No TLE file found, using synthetic data generator")
        return None

class DebrisGNN(torch.nn.Module):
    
    def __init__(self, input_dim=6, hidden_dim_1=64, hidden_dim_2=32, dropout=0.2):
        super(DebrisGNN, self).__init__()
        
        self.conv1 = SAGEConv(input_dim, hidden_dim_1)
        self.bn1 = BatchNorm1d(hidden_dim_1)
        self.dropout1 = Dropout(dropout)
        
        self.conv2 = SAGEConv(hidden_dim_1, hidden_dim_2)
        self.bn2 = BatchNorm1d(hidden_dim_2)
        self.dropout2 = Dropout(dropout)
        
        self.lin = Linear(hidden_dim_2, 1)
        
    def forward(self, x, edge_index):
        
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        x = self.lin(x)
        return torch.sigmoid(x)

def train_model(model, data, train_mask, val_mask, optimizer, criterion):
    
    model.train()
    optimizer.zero_grad()
    
    out = model(data.x, data.edge_index).squeeze()
    loss = criterion(out[train_mask], data.y[train_mask])
    
    loss.backward()
    optimizer.step()
    
    model.eval()
    with torch.no_grad():
        val_out = model(data.x, data.edge_index).squeeze()
        val_loss = criterion(val_out[val_mask], data.y[val_mask])
        
        pred = (val_out[val_mask] > 0.5).float()
        val_acc = accuracy_score(data.y[val_mask].cpu(), pred.cpu())
    
    return loss.item(), val_loss.item(), val_acc

def train_pipeline(data, epochs=100, patience=10):
    
    print("\n=== TRAINING GRAPHSAGE MODEL ===")
    
    n = data.num_nodes
    indices = np.arange(n)
    train_idx, temp_idx = train_test_split(
        indices, train_size=CONFIG['train_ratio'], random_state=CONFIG['random_seed']
    )
    val_idx, test_idx = train_test_split(
        temp_idx, train_size=0.5, random_state=CONFIG['random_seed']
    )
    
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DebrisGNN(
        input_dim=6,
        hidden_dim_1=CONFIG['hidden_dim_1'],
        hidden_dim_2=CONFIG['hidden_dim_2'],
        dropout=CONFIG['dropout']
    ).to(device)
    
    data = data.to(device)
    
    pos_weight = torch.tensor([
        (data.y == 0).sum() / (data.y == 1).sum()
    ]).to(device)
    criterion = torch.nn.BCELoss()
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=CONFIG['lr'],
        weight_decay=CONFIG['weight_decay']
    )
    
    train_losses = []
    val_losses = []
    val_accs = []
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    start_time = time.time()
    
    for epoch in range(epochs):
        train_loss, val_loss, val_acc = train_model(
            model, data, train_mask, val_mask, optimizer, criterion
        )
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | "
                  )
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    training_time = time.time() - start_time
    print(f"\n  Training completed in {training_time:.2f} seconds "
          )
    
    model.load_state_dict(best_model_state)
    
    return model, train_mask, val_mask, test_mask, train_losses, val_losses, val_accs

def evaluate_model(model, data, test_mask):
    
    print("\n=== EVALUATION METRICS ===")
    
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index).squeeze()
        pred = (out[test_mask] > 0.5).float()
        
        y_true = data.y[test_mask].cpu().numpy()
        y_pred = pred.cpu().numpy()
        
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cascade_recall = recall_score(y_true, y_pred, zero_division=0)  
        
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])  
        
        print(f"  Accuracy: {acc:.4f} ({100*acc:.2f}%)")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  Cascade Detection Rate (Recall): {cascade_recall:.4f} ({100*cascade_recall:.2f}%)")
        print(f"\n  Confusion Matrix:")
        print(f"    TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
        print(f"    FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
        
        full_pred = (out > 0.5).float().cpu().numpy()
        
        metrics = {
            : float(acc),
            : float(f1),
            : float(cascade_recall),
            : cm.tolist()
        }
        
        return metrics, full_pred

def plot_training_curves(train_losses, val_losses, val_accs, output_dir):
    
    print("\n[PLOT 1] Generating training curves...")
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', color='tab:red', fontsize=12)
    ax1.plot(train_losses, label='Train Loss', color='tab:red', linewidth=2)
    ax1.plot(val_losses, label='Val Loss', color='tab:orange', linewidth=2, linestyle='--')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax1.legend(loc='upper left')
    ax1.grid(alpha=0.3)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy', color='tab:blue', fontsize=12)
    ax2.plot(val_accs, label='Val Accuracy', color='tab:blue', linewidth=2)
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax2.legend(loc='upper right')
    
    best_epoch = np.argmax(val_accs)
    ax1.axvline(best_epoch, color='green', linestyle=':', alpha=0.7, linewidth=2)
    
    plt.title('DebrisNet-GNN Training Progress', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved to {output_dir}/training_curves.png")

def plot_orbital_graph_3d(positions, predictions, labels, edge_index, output_dir):
    
    print("\n[PLOT 2] Generating 3D orbital graph...")
    
    colors = ['blue' if p == 0 else 'red' for p in predictions]
    
    degrees = np.bincount(edge_index[0], minlength=len(positions))
    sizes = 3 + degrees / degrees.max() * 10
    
    node_trace = go.Scatter3d(
        x=positions[:, 0],
        y=positions[:, 1],
        z=positions[:, 2],
        mode='markers',
        marker=dict(
            size=sizes,
            color=colors,
            opacity=0.8,
            line=dict(width=0.5, color='white')
        ),
        text=[f'Node {i}<br>Predicted: {"High-Risk" if p==1 else "Safe"}<br>'
              
              for i, (p, l) in enumerate(zip(predictions, labels))],
        hoverinfo='text',
        name='Debris Objects'
    )
    
    edge_sample = np.random.choice(edge_index.shape[1], min(500, edge_index.shape[1]), replace=False)
    edge_x = []
    edge_y = []
    edge_z = []
    
    for idx in edge_sample:
        i, j = edge_index[:, idx]
        edge_x += [positions[i, 0], positions[j, 0], None]
        edge_y += [positions[i, 1], positions[j, 1], None]
        edge_z += [positions[i, 2], positions[j, 2], None]
    
    edge_trace = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='gray', width=0.5),
        opacity=0.3,
        hoverinfo='none',
        name='Collision Proximity'
    )
    
    fig = go.Figure(data=[edge_trace, node_trace])
    
    fig.update_layout(
        title='DebrisNet-GNN: 3D Orbital Graph (Nodes colored by Predicted Risk)',
        scene=dict(
            xaxis_title='X (km)',
            yaxis_title='Y (km)',
            zaxis_title='Z (km)',
            bgcolor='rgb(10, 10, 30)'
        ),
        showlegend=True,
        hovermode='closest',
        paper_bgcolor='rgb(20, 20, 40)',
        font=dict(color='white')
    )
    
    fig.write_html(f'{output_dir}/orbital_graph_3d.html')
    print(f"  Saved to {output_dir}/orbital_graph_3d.html")

def plot_cascade_heatmap(positions, edge_index, output_dir):
    
    print("\n[PLOT 3] Generating cascade heatmap...")
    
    altitudes = np.linalg.norm(positions, axis=1) - CONFIG['earth_radius_km']
    
    r = np.linalg.norm(positions, axis=1)
    inclinations = np.degrees(np.arcsin(np.clip(positions[:, 2] / r, -1, 1)))
    inclinations = np.abs(inclinations)  
    
    alt_bins = np.arange(400, 1250, 50)
    inc_bins = np.arange(0, 130, 10)
    
    heatmap = np.zeros((len(inc_bins)-1, len(alt_bins)-1))
    
    for idx in range(edge_index.shape[1]):
        i, j = edge_index[:, idx]
        
        avg_alt = (altitudes[i] + altitudes[j]) / 2
        avg_inc = (inclinations[i] + inclinations[j]) / 2
        
        alt_idx = np.digitize(avg_alt, alt_bins) - 1
        inc_idx = np.digitize(avg_inc, inc_bins) - 1
        
        if 0 <= alt_idx < len(alt_bins)-1 and 0 <= inc_idx < len(inc_bins)-1:
            heatmap[inc_idx, alt_idx] += 1
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    im = ax.imshow(heatmap, cmap='YlOrRd', aspect='auto', origin='lower')
    
    ax.set_xticks(np.arange(len(alt_bins)-1))
    ax.set_xticklabels([f'{int(alt_bins[i])}-{int(alt_bins[i+1])}' 
                        for i in range(len(alt_bins)-1)], rotation=45, ha='right')
    ax.set_yticks(np.arange(len(inc_bins)-1))
    ax.set_yticklabels([f'{int(inc_bins[i])}-{int(inc_bins[i+1])}°' 
                        for i in range(len(inc_bins)-1)])
    
    ax.set_xlabel('Altitude (km)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Inclination', fontsize=12, fontweight='bold')
    ax.set_title('Fragmentation Cascade Heatmap: Edge Density in LEO Shells', 
                 fontsize=14, fontweight='bold', pad=20)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Number of Collision Proximity Edges', rotation=270, labelpad=20, fontsize=11)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cascade_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved to {output_dir}/cascade_heatmap.png")

def main():
    
    print("=" * 70)
    print("  DebrisNet-GNN: Space Debris Fragmentation Cascade Prediction")
    print("=" * 70)
    
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    
    download_celestrak()  
    generator = DebrisDataGenerator(
        n_objects=CONFIG['n_objects'],
        altitude_range=CONFIG['altitude_range_km']
    )
    features, labels, edge_index, positions = generator.generate()
    
    data = Data(
        x=torch.tensor(features, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        y=torch.tensor(labels, dtype=torch.float32)
    )
    
    print(f"\n  PyG Data Object:")
    print(f"    Nodes: {data.num_nodes}")
    print(f"    Edges: {data.num_edges}")
    print(f"    Features: {data.num_node_features}")
    
    model, train_mask, val_mask, test_mask, train_losses, val_losses, val_accs = train_pipeline(
        data,
        epochs=CONFIG['epochs'],
        patience=CONFIG['patience']
    )
    
    metrics, predictions = evaluate_model(model, data, test_mask)
    
    torch.save(model.state_dict(), f"{CONFIG['output_dir']}/debris_gnn_model.pth")
    with open(f"{CONFIG['output_dir']}/metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Model and metrics saved to {CONFIG['output_dir']}/")
    
    plot_training_curves(train_losses, val_losses, val_accs, CONFIG['output_dir'])
    plot_orbital_graph_3d(positions, predictions, labels, edge_index, CONFIG['output_dir'])
    plot_cascade_heatmap(positions, edge_index, CONFIG['output_dir'])
    
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE!")
    print(f"  All outputs saved to {CONFIG['output_dir']}/")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()