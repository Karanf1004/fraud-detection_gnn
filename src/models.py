import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv


class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim=2):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)


class SAGE(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim=2):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden)
        self.conv2 = SAGEConv(hidden, out_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)


class GAT(torch.nn.Module):
    def __init__(self, in_dim, hidden, heads=4, out_dim=2):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden // heads, heads=heads)   # heads * (hidden // heads) = hidden dims
        self.conv2 = GATConv(hidden, out_dim, heads=1)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)


def build_model(name, in_dim, hidden=64):
    """Create a model by name: 'gcn', 'sage' or 'gat'."""
    models = {"gcn": GCN, "sage": SAGE, "gat": GAT}
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(models)}")
    return models[name](in_dim, hidden)
