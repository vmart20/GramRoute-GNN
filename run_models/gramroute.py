import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import yaml
import argparse
import torch
import torchmetrics
from models.GramRoute import GramRoute
from utils import count_parameters, normalize_adjacency_sparse, seed_everything, train_model
from datasets import load_dataset
from structural_gram import compute_structural_gram


def main_worker(config):
    print(config)
    seed_everything(config['seed'])
    device = "cuda"

    power = config["power"]
    mode = config.get('mode', 'full')
    loss_type = config.get('loss', 'cross_entropy')
    eval_metric = config.get('evaluation_metric', 'accuracy')

    # Load dataset
    dataset_name = config['dataset']
    data, nclass = load_dataset(dataset_name)

    # Binary datasets use a single output logit
    if loss_type == 'bce' and nclass == 2:
        nclass = 1

    x = data.x.to(device)
    feature_norm = config.get('feature_norm', 'z_norm')  # 'raw' | 'z_norm'
    if feature_norm == 'z_norm':
        if x.size(1) > 1:
            x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)  # per-node Z-normalization
    elif feature_norm != 'raw':
        raise ValueError(f"Unknown feature_norm '{feature_norm}'. Choose from raw, z_norm.")
    y = data.y.to(device)

    # Random walk operator D^{-1} A
    num_nodes = data.num_nodes
    norm_adj = normalize_adjacency_sparse(data.edge_index, num_nodes).to(device)

    # Structural Gram matrices: 4096 probes, or exact with 'precise_full'
    if mode == 'precise_full':
        num_samples = 2**int(math.ceil(math.log2(num_nodes)))
        mode = 'full'
    else:
        num_samples = 4096
    print("Computing structural Gram matrices...")
    G = compute_structural_gram(norm_adj, power, total_samples=num_samples, batch_size=512)

    # Heterophilous datasets have 10 splits; homophilous ones have a single split
    # and `split` only changes the seed.
    split = config['split']
    seed_everything(config['seed'] + split)
    def get_mask(mask):
        return mask[:, split % mask.size(1)] if mask.dim() == 2 else mask

    train = get_mask(data.train_mask).nonzero(as_tuple=False).view(-1).to(device)
    valid = get_mask(data.val_mask).nonzero(as_tuple=False).view(-1).to(device)
    test = get_mask(data.test_mask).nonzero(as_tuple=False).view(-1).to(device)

    nfeat = x.size(1)
    print(f"nfeat: {nfeat}, num_nodes: {num_nodes}, nclass: {nclass}")
    net = GramRoute(
        nfeat, nclass, config['hidden_dim'],
        power=power, dropout=config['dropout'], num_layers=config['num_layers'], G=G,
        in_dropout=config.get('in_dropout', 0.15), use_bn=int(config.get('use_bn', 1)),
        pre_mlp=bool(config.get('pre_mlp', 1)), num_filters=config.get('num_filters', 2),
        router_dropout=config.get('router_dropout', 0.5), mode=mode,
    ).to(device)

    decay, no_decay = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith('.bias') else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': config['weight_decay']},
         {'params': no_decay, 'weight_decay': 0.0}],
        lr=config['lr'],
    )
    print(f"Parameters: {count_parameters(net)}")

    if eval_metric == 'roc_auc':
        from torchmetrics.functional import auroc
        if nclass == 1:
            evaluation = lambda l, t: auroc(torch.sigmoid(l.view(-1)), t.long(), task='binary')
        else:
            evaluation = lambda l, t: auroc(torch.sigmoid(l), t.long(), task='multilabel', num_labels=nclass)
    else:
        evaluation = torchmetrics.Accuracy(task='multiclass', num_classes=nclass).to(device)

    best_val_acc, best_test_acc, average_epoch_time = train_model(
        net, optimizer, evaluation, config['epoch'], train, valid, test, y, [norm_adj, x],
        loss_type=loss_type)

    print(f"Average epoch time: {average_epoch_time:.4f}s")
    print(f"[{dataset_name} | split {split} | mode {config.get('mode', 'full')}] "
          f"best val: {best_val_acc:.4f}  test: {best_test_acc:.4f}")
    return best_val_acc, best_test_acc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True,
                        choices=['amazon_ratings', 'roman_empire', 'minesweeper', 'questions',
                                 'computers', 'photo', 'cs', 'physics'])
    parser.add_argument('--split', type=int, default=0,
                        help='Split index (heterophilous) or seed offset (homophilous).')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=None, help='Initial learning rate.')
    parser.add_argument('--epoch', type=int, default=None, help='Number of epochs')
    parser.add_argument('--weight-decay', type=float, default=None, help='Weight decay (L2 loss on parameters).')
    parser.add_argument('--hidden-dim', type=int, default=None, help='Number of hidden dimension.')
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--power', type=int, default=None, help='Number of polynomial terms.')
    parser.add_argument('--num-layers', type=int, default=None)
    parser.add_argument('--in-dropout', type=float, default=None)
    parser.add_argument('--use-bn', type=int, default=None, choices=[None, 0, 1, 2],
                        help='0: no norm, 1: BatchNorm, 2: LayerNorm.')
    parser.add_argument('--num-filters', type=int, default=None)
    parser.add_argument('--router-dropout', type=float, default=None)
    parser.add_argument('--pre-mlp', type=int, default=None, choices=[None, 0, 1],
                        help='1/0 toggle for the input MLP.')
    parser.add_argument('--feature-norm', type=str, default=None,
                        choices=[None, 'raw', 'z_norm'])
    parser.add_argument('--mode', type=str, default=None,
                        choices=[None, 'full', 'precise_full', 'structural', 'semantic', 'bias_only'],
                        help='Router ablation.')
    parser.add_argument('--config', type=str,
                        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                             'configs', 'gramroute.yaml'))
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.SafeLoader)[args.dataset]
    config['dataset'] = args.dataset

    # Command-line arguments override the per-dataset config
    for key, value in vars(args).items():
        if value is not None and key not in ('dataset', 'config'):
            config[key] = value

    main_worker(config)
