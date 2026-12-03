import os
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch_sparse import SparseTensor


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def normalize_adjacency_sparse(edge_index, num_nodes):
    """Random walk operator D^{-1} A as a SparseTensor (no dense N x N matrix)."""
    # Make symmetric by adding both directions
    row, col = torch.cat([edge_index, edge_index.flip(0)], dim=1)

    # Build SparseTensor (duplicates are summed automatically)
    adj = SparseTensor(row=row, col=col,
                       value=torch.ones(row.size(0), dtype=torch.float32),
                       sparse_sizes=(num_nodes, num_nodes))

    # Extract coalesced structure and make binary
    r, c, _ = adj.coo()
    v = torch.ones(r.size(0), dtype=torch.float32)

    # Compute degree from binary adjacency
    deg = torch.zeros(num_nodes, dtype=torch.float32)
    deg.scatter_add_(0, r, v)

    # --- ADD SELF-LOOPS FOR DEGREE-0 NODES ---
    zero_deg = torch.where(deg == 0)[0]
    r = torch.cat([r, zero_deg])
    c = torch.cat([c, zero_deg])

    deg = deg.clamp(min=1.0).pow(-0.5)
    v_norm = deg[r] * deg[r]
    norm_adj = SparseTensor(row=r, col=c, value=v_norm, sparse_sizes=(num_nodes, num_nodes))
    return norm_adj


def _compute_loss(loss_type, logits, targets):
    if loss_type == 'bce':
        preds = logits.squeeze(-1) if targets.dim() == 1 else logits
        return F.binary_cross_entropy_with_logits(preds, targets.float())
    return F.cross_entropy(logits, targets)


def index_to_mask(index, size):
    mask = torch.zeros(size, dtype=torch.bool, device=index.device)
    mask[index] = 1
    return mask


def train_model(net, optimizer, evaluation, epoch, train, valid, test, y, net_args, loss_type="cross_entropy"):
    """Full-batch training; returns the test metric at the epoch with the best validation metric."""
    epoch_times = []
    best_val_acc = -1
    best_test_acc = None

    for idx in range(epoch):
        time1 = time.time()

        net.train()
        optimizer.zero_grad(set_to_none=True)
        logits = net(*net_args)
        loss = _compute_loss(loss_type, logits[train], y[train])
        loss.backward()
        optimizer.step()

        net.eval()
        with torch.no_grad():
            eval_logits = net(*net_args)
            val_loss = _compute_loss(loss_type, eval_logits[valid], y[valid])
            train_acc = evaluation(eval_logits[train], y[train])
            val_acc = evaluation(eval_logits[valid], y[valid])
            test_acc = evaluation(eval_logits[test], y[test])

        val_acc_scalar = val_acc.item()
        if idx % 10 == 0:
            print(idx, loss.item(), train_acc.item(), val_loss.item(), val_acc_scalar, test_acc.item())

        if val_acc_scalar > best_val_acc:
            best_val_acc = val_acc_scalar
            best_test_acc = test_acc.item()

        epoch_times.append(time.time() - time1)

    return best_val_acc, best_test_acc, float(np.mean(epoch_times))