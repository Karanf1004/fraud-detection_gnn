import numpy as np
import pandas as pd
from torch_geometric.datasets import EllipticBitcoinDataset


def load_elliptic(root="data/EllipticBitcoin"):
    """Return the PyG graph, the time step of each node, and binary illicit labels."""
    dataset = EllipticBitcoinDataset(root=root)
    graph = dataset[0]
    time_step = pd.read_csv(dataset.raw_paths[0], header=None).iloc[:, 1].values
    y = (graph.y.numpy() == 1).astype(int)          # 1 = illicit, 0 = licit
    return graph, time_step, y


def labeled_mask(graph):
    return (graph.train_mask | graph.test_mask).numpy()


def period_mask(graph, time_step, start, end):
    """Labeled nodes whose time step is in [start, end]."""
    return labeled_mask(graph) & (time_step >= start) & (time_step <= end)
