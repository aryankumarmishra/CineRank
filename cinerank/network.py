"""Implicit-feedback models trained with pairwise logistic loss on CPU."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DIM = 32


class Towers(nn.Module):
    def __init__(self, n_users, n_items, neural=True):
        super().__init__()
        self.user = nn.Embedding(n_users, DIM)
        self.item = nn.Embedding(n_items, DIM)
        nn.init.normal_(self.user.weight, std=0.1)
        nn.init.normal_(self.item.weight, std=0.1)
        self.user_net = (
            nn.Sequential(nn.Linear(DIM, DIM * 2), nn.ReLU(), nn.Linear(DIM * 2, DIM))
            if neural
            else nn.Identity()
        )
        self.item_net = (
            nn.Sequential(nn.Linear(DIM, DIM * 2), nn.ReLU(), nn.Linear(DIM * 2, DIM))
            if neural
            else nn.Identity()
        )

    def user_tower(self, ids):
        return F.normalize(self.user_net(self.user(ids)), dim=-1)

    def item_tower(self, ids):
        return F.normalize(self.item_net(self.item(ids)), dim=-1)


def pairwise_batches(positives, seen, n_items, epochs, seed):
    rng = np.random.default_rng(seed)
    pairs = [(u, i) for u, i in positives if len(seen[u]) < n_items]
    if not pairs:
        raise ValueError("Training requires positives and available negative items")
    pairs = np.asarray(pairs, dtype=np.int64)
    for _ in range(epochs):
        for batch in np.array_split(
            rng.permutation(len(pairs)), max(1, (len(pairs) + 511) // 512)
        ):
            uu, ii = pairs[batch].T
            neg = rng.integers(n_items, size=len(uu))
            for row, u in enumerate(uu):
                while neg[row] in seen[u]:
                    neg[row] = rng.integers(n_items)
            yield torch.from_numpy(uu), torch.from_numpy(ii), torch.from_numpy(neg)


class NeuralCF(nn.Module):
    """Interaction MLP on pretrained matrix-factorization factors."""

    def __init__(self):
        super().__init__()
        self.interaction = nn.Sequential(
            nn.Linear(3 * DIM, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, users, items):
        users = users.expand_as(items)
        return self.interaction(
            torch.cat((users, items, users * items), dim=-1)
        ).flatten()


def fit_ncf(user_vectors, item_vectors, batches, seed):
    torch.manual_seed(seed)
    model = NeuralCF()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    users, items = torch.from_numpy(user_vectors), torch.from_numpy(item_vectors)
    for uu, ii, neg in batches:
        loss = F.softplus(
            model(users[uu], items[neg]) - model(users[uu], items[ii])
        ).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def train_embeddings(positives, seen, n_users, n_items, epochs, seed, neural):
    torch.manual_seed(seed)
    model = Towers(n_users, n_items, neural)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for uu, ii, neg in pairwise_batches(positives, seen, n_items, epochs, seed):
        u = model.user_tower(uu)
        p = model.item_tower(ii)
        n = model.item_tower(neg)
        loss = F.softplus(-6 * (u * (p - n)).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.inference_mode():
        return (
            model,
            model.user_tower(torch.arange(n_users)).numpy(),
            model.item_tower(torch.arange(n_items)).numpy(),
        )


def ranker():
    return nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))


def train_ranker(x, y, seed):
    if not y or sum(y) == 0 or sum(y) == len(y):
        raise ValueError(
            "Ranker examples need both classes. Use a larger training window."
        )
    torch.manual_seed(seed)
    model = ranker()
    inputs, labels = (
        torch.tensor(np.asarray(x), dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    weight = (len(labels) - labels.sum()) / labels.sum()
    for _ in range(28):
        for batch in torch.randperm(len(labels)).split(512):
            loss = F.binary_cross_entropy_with_logits(
                model(inputs[batch]).flatten(), labels[batch], pos_weight=weight
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()
