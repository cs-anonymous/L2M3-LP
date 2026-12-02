"""Relation-specific mean aggregation with a shared ComplEx decoder."""

import torch
from torch import nn

from train_compgcn_pytorch import GraphComplEx


class RGCNLayer(nn.Module):
    def __init__(self, width, relation_count, dropout):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(relation_count, width, width))
        for weight in self.weights:
            nn.init.xavier_uniform_(weight)
        self.self_projection = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, neighborhoods):
        output = self.self_projection(features)
        for relation, sources, targets, inverse, counts in neighborhoods:
            totals = features.new_zeros((len(targets), features.shape[1]))
            totals.index_add_(0, inverse, features[sources])
            messages = (totals / counts.unsqueeze(1)) @ self.weights[relation]
            output.index_add_(0, targets, messages)
        return self.dropout(torch.tanh(self.norm(output)))


class RGCN(GraphComplEx):
    def __init__(self, node_count, type_count, relation_count, identity_mask,
                 width=128, dropout=0.2, layer_count=3):
        super().__init__(node_count, type_count, identity_mask, width)
        self.relation_count = relation_count
        self.layers = nn.ModuleList([
            RGCNLayer(width, relation_count, dropout) for _ in range(layer_count)
        ])
        self.init_decoder(node_count, width)

    def encode(self, node_types, src, dst, relation, norm, forward_relation):
        neighborhoods = []
        for index in range(self.relation_count):
            edges = relation == index
            targets, inverse, counts = torch.unique(
                dst[edges], return_inverse=True, return_counts=True,
            )
            if len(targets):
                neighborhoods.append((index, src[edges], targets, inverse, counts))
        features = self.initial_features(node_types)
        for layer in self.layers:
            features = layer(features, neighborhoods)
        return self.head_projection(features)
