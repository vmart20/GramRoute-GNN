import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GramRouteConv(nn.Module):
    def __init__(self, in_channels, out_channels, power, nclass, G,
                 num_filters=1, router_dropout=0.5, mode='full'):
        super().__init__()
        self.mode = mode  # 'full' | 'structural' | 'semantic' | 'bias_only'
        self.power = power
        self.num_filters = num_filters
        # Structural Gram matrices and the structural signature
        self.register_buffer('G', G)
        self.register_buffer('structural', self.tril_flatten(self.G))

        # Learned coefficients of the feature-dependent signature
        self.alphas = nn.Parameter(torch.tensor([1.0, 1.0, 0.0]))

        self.linear = nn.Linear(in_channels * num_filters, out_channels)

        # Projection to the low-dimensional routing signal
        self.linear_small = nn.Sequential(
            nn.Linear(in_channels, max(nclass, 2)),
            nn.Softmax(dim=-1),
        )

        # Router mapping the signatures to node-specific mixing weights
        sig_dim = self.structural.shape[-1]
        router_dim = min(sig_dim * 8, out_channels)
        self.router = nn.Sequential(
            nn.Linear(2 * sig_dim, router_dim, bias=False),
            nn.ReLU(),
            nn.Dropout(router_dropout),
            nn.Linear(router_dim, num_filters * power),
        )
        nn.init.zeros_(self.router[-1].weight)

    @staticmethod
    def tril_flatten(M):
        n = M.size(-1)
        idx = torch.tril_indices(n, n)
        return M.flatten(-2)[..., n * idx[0] + idx[1]]

    def _hops(self, norm_adj, x):
        # Chebyshev polynomials of the random walk operator applied to x
        hops = [x]
        if self.power > 1:
            hops.append(norm_adj @ x)
        for _ in range(2, self.power):
            hops.append(2 * (norm_adj @ hops[-1]) - hops[-2])
        return torch.stack(hops, dim=1)

    def forward(self, norm_adj, x):
        Z = self._hops(norm_adj, x)
        N, K, _ = Z.shape

        # Empirical Gram matrix of the routing signal
        F_small = F.normalize(self.linear_small(x), p=2, dim=-1)
        Z_small = self._hops(norm_adj, F_small)
        G_emp = Z_small @ Z_small.transpose(-1, -2)

        semantic = self.tril_flatten(self.alphas[0] * G_emp - self.alphas[1] * self.G - self.alphas[2])
        structural = self.structural

        # Router ablations
        if self.mode in ('structural', 'bias_only'):
            semantic = torch.zeros_like(semantic)
        if self.mode in ('semantic', 'bias_only'):
            structural = torch.zeros_like(structural)

        mixing = self.router(torch.cat([structural, semantic], dim=-1)).view(N, self.num_filters, K)
        return self.linear(torch.bmm(mixing, Z).view(N, -1))


class GramRoute(nn.Module):
    def __init__(
        self,
        nfeat,
        nclass,
        hidden_dim=128,
        num_layers=3,
        power=5,
        dropout=0.5,
        G=None,
        in_dropout=0.15,
        use_bn=1,  # 0: no norm, 1: BatchNorm, 2: LayerNorm
        pre_mlp=True,
        num_filters=3,
        router_dropout=0.5,
        mode='full',
    ):
        super().__init__()
        if use_bn not in (0, 1, 2):
            raise ValueError("use_bn must be 0 (no norm), 1 (BatchNorm) or 2 (LayerNorm).")
        if mode not in ('full', 'structural', 'semantic', 'bias_only'):
            raise ValueError("mode must be one of 'full', 'structural', 'semantic', 'bias_only'.")
        self.in_dropout = in_dropout
        self.use_bn = use_bn

        if pre_mlp:
            self.emb = nn.Sequential(nn.Linear(nfeat, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        else:
            self.emb = nn.Identity()
        first_in = hidden_dim if pre_mlp else nfeat
        self.first_skip = first_in != hidden_dim

        self.convs = nn.ModuleList()
        self.drops = nn.ModuleList()
        self.bns = nn.ModuleList() if use_bn else None
        for layer_i in range(num_layers):
            in_dim = first_in if layer_i == 0 else hidden_dim
            self.convs.append(GramRouteConv(in_dim, hidden_dim, power, nclass, G,
                                            num_filters=num_filters, router_dropout=router_dropout,
                                            mode=mode))
            self.drops.append(nn.Dropout(dropout))
            if use_bn == 1:
                self.bns.append(nn.BatchNorm1d(hidden_dim))
            elif use_bn == 2:
                self.bns.append(nn.LayerNorm(hidden_dim))

        self.final_layer = nn.Linear(hidden_dim, nclass)

    def forward(self, norm_adj, x):
        x = F.dropout(x, p=self.in_dropout, training=self.training)
        h = self.emb(x)

        for i, conv in enumerate(self.convs):
            h_input = h
            h = conv(norm_adj, h)
            if self.use_bn:
                h = self.bns[i](h)
            h = self.drops[i](F.relu(h))
            # Scaled residual connection (skipped when the dimensions differ)
            if not (self.first_skip and i == 0):
                h = (h + h_input) / math.sqrt(2.0)

        return self.final_layer(h)
