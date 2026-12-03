import math
import torch


def get_hadamard_slice(row_indices, col_indices_slice, row_signs, dtype=torch.float64):
    """Columns of a sign-randomized Hadamard matrix, used as probes."""
    num_nodes = row_indices.shape[0]
    num_samples = col_indices_slice.shape[0]
    device = row_indices.device

    i = row_indices.unsqueeze(1)
    j = col_indices_slice.unsqueeze(0)

    intersect = torch.bitwise_and(i, j)
    parity = torch.zeros((num_nodes, num_samples), device=device, dtype=torch.int32)

    # Walsh-Hadamard entry = parity of popcount(i & j)
    for _ in range(32):
        parity ^= (intersect & 1)
        intersect >>= 1
        if intersect.max() == 0: break

    probes = torch.where(parity == 0, 1.0, -1.0).to(dtype)

    return probes * row_signs


def compute_structural_gram(norm_adj, k, total_samples=128, batch_size=32):
    """Stochastic estimate of the structural Gram matrices, shape (N, k, k)."""
    num_nodes = norm_adj.size(0)
    device = "cuda"
    dtype = torch.float64

    next_pow2 = 2**int(math.ceil(math.log2(num_nodes)))
    # Using all next_pow2 probes gives the exact Gram matrices
    total_samples = min(total_samples, next_pow2)
    global_col_indices = torch.randperm(next_pow2, device=device)[:total_samples]
    global_row_signs = torch.where(torch.rand(num_nodes, 1, device=device) > 0.5, 1.0, -1.0).to(dtype)
    row_indices = torch.arange(num_nodes, device=device)

    G = torch.zeros((num_nodes, k, k), dtype=dtype, device=device)

    print(f"Generating Gram Matrix in batches of {batch_size}...")
    for batch_start in range(0, total_samples, batch_size):
        batch_cols = global_col_indices[batch_start : batch_start + batch_size]
        Z0_batch = get_hadamard_slice(row_indices, batch_cols, global_row_signs, dtype=dtype)
        Z0_batch = Z0_batch / math.sqrt(total_samples)

        Z_list = [Z0_batch]
        if k > 1:
            Z_list.append(norm_adj @ Z0_batch)
            for i in range(2, k):
                Z_list.append(2.0 * (norm_adj @ Z_list[-1]) - Z_list[-2])

        Z = torch.stack(Z_list, dim=-1)  # (N, B, k)
        G += torch.bmm(Z.transpose(1, 2), Z)
        del Z_list, Z, Z0_batch

    return G.to(torch.float32)
