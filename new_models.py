"""Fold-local RealMLP with PLR and a compact NODE implementation.

RealMLP uses pytabkit's official RealMLP_TD_Classifier. NODE below is an
independent compact implementation of dense oblivious differentiable trees;
it is not the original repository's default model or default hyperparameters.
"""
import numpy as np


def fit_realmlp_plr(X, y, Xtest, args):
    from pytabkit import RealMLP_TD_Classifier
    # n_epochs and stop_epoch are fixed before evaluation, with no row-random
    # validation split. The outer/inner source splits remain in the caller.
    epochs = int(getattr(args, 'realmlp_epochs', 120))
    model = RealMLP_TD_Classifier(
        device=args.actual_device, random_state=args.seed,
        n_cv=1, n_refit=0, val_fraction=0.0,
        n_epochs=epochs, stop_epoch=epochs,
        num_emb_type='plr', plr_hidden_1=8, plr_hidden_2=4,
        plr_sigma=0.1, hidden_sizes=[128, 128], batch_size=128,
        use_ls=False, n_threads=args.threads, verbosity=0,
    )
    model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int))
    result = model.predict_proba(np.asarray(Xtest, dtype=np.float32))
    classes = np.asarray(model.classes_)
    if 1 not in classes:
        raise RuntimeError('RealMLP训练结果不包含类别1')
    return np.asarray(result[:, np.flatnonzero(classes == 1)[0]], dtype=float)


def _sparsemax(logits, dim=0):
    """Sparsemax probability simplex projection, differentiable almost everywhere."""
    import torch
    z = logits - logits.max(dim=dim, keepdim=True).values
    sorted_z = torch.sort(z, dim=dim, descending=True).values
    sums = torch.cumsum(sorted_z, dim=dim)
    shape = [1] * z.ndim
    shape[dim] = z.shape[dim]
    ranks = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype).reshape(shape)
    support = 1 + ranks * sorted_z > sums
    count = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (sums.gather(dim, count.long() - 1) - 1) / count.to(z.dtype)
    return torch.clamp(z - tau, min=0)


def _build_node_network(n_features, n_trees, depth, layers):
    # Lazy import keeps --check-data usable without a torch installation.
    import torch
    import torch.nn as nn

    class ObliviousTreeLayer(nn.Module):
        def __init__(self, n_input):
            super().__init__()
            self.logits = nn.Parameter(torch.empty(n_input, n_trees, depth))
            nn.init.uniform_(self.logits, -0.5, 0.5)
            self.thresholds = nn.Parameter(torch.zeros(n_trees, depth))
            self.log_temperature = nn.Parameter(torch.zeros(n_trees, depth))
            self.leaf_response = nn.Parameter(torch.randn(n_trees, 2 ** depth, 2) * 0.05)
            leaf = torch.arange(2 ** depth, dtype=torch.long)
            position = torch.arange(depth, dtype=torch.long)
            self.register_buffer('leaf_bits', ((leaf[None, :] >> position[:, None]) & 1).bool())

        def selected(self, x):
            return torch.einsum('bf,ftd->btd', x, _sparsemax(self.logits, dim=0))

        def initialize_from_train(self, x):
            with torch.no_grad():
                selected = self.selected(x)
                values = torch.sort(selected, dim=0).values
                sampled_idx = torch.randint(len(x), (1, n_trees, depth), device=x.device)
                thresholds = values.gather(0, sampled_idx).squeeze(0)
                # Data-dependent initialization is fit exclusively on training.
                spread = torch.quantile(torch.abs(selected - thresholds), 0.9, dim=0)
                self.thresholds.copy_(thresholds)
                self.log_temperature.copy_(spread.clamp_min(0.05).log())

        def forward(self, x):
            selected = self.selected(x)
            temperature = self.log_temperature.clamp(-5, 5).exp()
            # Sparsemoid routing: each depth selects the same split for every
            # node of that depth, the defining oblivious-tree constraint.
            p = (0.5 + 0.5 * (selected - self.thresholds) / temperature).clamp(0, 1)
            bits = self.leaf_bits.view(1, 1, depth, 2 ** depth)
            leaf_weights = torch.where(bits, p.unsqueeze(-1), 1 - p.unsqueeze(-1)).prod(dim=2)
            return torch.einsum('btl,tlc->btc', leaf_weights, self.leaf_response)

    class DenseNODE(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([
                ObliviousTreeLayer(n_features + i * n_trees * 2) for i in range(layers)
            ])

        def initialize_from_train(self, x):
            with torch.no_grad():
                features = x
                for layer in self.layers:
                    layer.initialize_from_train(features)
                    features = torch.cat([features, layer(features).flatten(start_dim=1)], dim=1)

        def forward(self, x):
            features = x
            predictions = []
            for layer in self.layers:
                tree = layer(features)
                predictions.append(tree)
                features = torch.cat([features, tree.flatten(start_dim=1)], dim=1)
            # Each tree outputs two logits; average across layers and trees.
            return torch.cat(predictions, dim=1).mean(dim=1)

    return DenseNODE()


def fit_node(X, y, Xtest, args):
    """Fit a compact NODE for fixed epochs; no validation rows enter the fit."""
    import torch
    import torch.nn.functional as F

    train = np.asarray(X, dtype=np.float32)
    labels = np.asarray(y, dtype=np.int64)
    test = np.asarray(Xtest, dtype=np.float32)
    if train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]:
        raise ValueError('NODE训练与预测特征维度不一致')
    if not np.isfinite(train).all() or not np.isfinite(test).all() or set(np.unique(labels)) != {0, 1}:
        raise ValueError('NODE要求有限特征和0/1两类训练标签')
    device = args.actual_device
    cuda_devices = [torch.cuda.current_device()] if device == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(args.seed)
        if device == 'cuda':
            torch.cuda.manual_seed_all(args.seed)
        x = torch.as_tensor(train, dtype=torch.float32, device=device)
        target = torch.as_tensor(labels, dtype=torch.long, device=device)
        xt = torch.as_tensor(test, dtype=torch.float32, device=device)
        network = _build_node_network(train.shape[1],
                    n_trees=int(getattr(args, 'node_trees', 16)),
                    depth=int(getattr(args, 'node_depth', 3)),
                    layers=int(getattr(args, 'node_layers', 2))).to(device)
        network.initialize_from_train(x)
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01, weight_decay=0.0001)
        # Label 0 is the rare failure class. Weight is fixed before evaluation.
        weight = torch.tensor([float(getattr(args, 'node_fail_weight', 2.0)), 1.0], device=device)
        seen_gradient = False
        network.train()
        for _ in range(int(getattr(args, 'node_epochs', 120))):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(network(x), target, weight=weight)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError('NODE训练损失不是有限值；请检查数据与学习率')
            loss.backward()
            grads = [p.grad for p in network.parameters() if p.grad is not None]
            if not grads or not all(bool(torch.isfinite(g).all().item()) for g in grads):
                raise RuntimeError('NODE梯度无效')
            seen_gradient |= any(bool((g != 0).any().item()) for g in grads)
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=5.0)
            optimizer.step()
        if not seen_gradient:
            raise RuntimeError('NODE未收到非零梯度')
        network.eval()
        with torch.no_grad():
            result = torch.softmax(network(xt), dim=1)[:, 1].cpu().numpy()
        return np.asarray(result, dtype=float)
