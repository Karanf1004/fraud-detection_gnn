import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected
from src.models import build_model


def train_gnn(name, graph, y, train_mask, epochs=200, lr=0.01, hidden=64,
              seed=42, log_every=50):
    """Train a GNN on the nodes in train_mask (a numpy bool array).
    Returns the model and the undirected edge_index needed for prediction."""
    torch.manual_seed(seed)
    edge_index = to_undirected(graph.edge_index)
    y_t = torch.from_numpy(y).long()
    tr = torch.from_numpy(train_mask)

    n_pos = int(y[train_mask].sum())
    n_neg = int(train_mask.sum()) - n_pos
    class_weights = torch.tensor([1.0, n_neg / n_pos])   # illicit mistakes count more

    model = build_model(name, graph.num_node_features, hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(graph.x, edge_index)
        loss = F.cross_entropy(out[tr], y_t[tr], weight=class_weights)
        loss.backward()
        optimizer.step()
        if log_every and epoch % log_every == 0:
            print(f"epoch {epoch:3d} | loss {loss.item():.4f}")
    return model, edge_index


def predict_proba(model, graph, edge_index):
    """Fraud probability for every node in the graph (numpy array)."""
    model.eval()
    with torch.no_grad():
        return F.softmax(model(graph.x, edge_index), dim=1)[:, 1].numpy()
