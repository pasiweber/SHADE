from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.setrecursionlimit(1_000_000)

from dcdist import DCTree, DCTree_Clusterer
from experiments.motivation.dcsi import dcsiscore


@dataclass(frozen=True)
class ExperimentConfig:
    batch_size: int = 500
    embedding_size: int = 10
    epochs: int = 100
    min_points: int = 5
    learning_rate: float = 1e-3


class InteractionAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embedding_size: int = 10,
        interaction_rank: int = 16,
        interaction: bool = True,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be positive")
        if interaction_rank < 1:
            raise ValueError("interaction_rank must be positive")

        self.input_dim = input_dim
        self.interaction_rank = interaction_rank
        self.interaction = interaction
        self.factor_a = nn.Parameter(torch.empty(input_dim, interaction_rank))
        self.factor_b = nn.Parameter(torch.empty(input_dim, interaction_rank))
        nn.init.xavier_uniform_(self.factor_a)
        nn.init.xavier_uniform_(self.factor_b)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim + interaction_rank, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Linear(128, embedding_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_size, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 512),
            nn.LeakyReLU(),
            nn.Linear(512, input_dim),
        )

    def interaction_features(self, x: torch.Tensor) -> torch.Tensor:
        projected_a = x @ self.factor_a
        projected_b = x @ self.factor_b
        if self.interaction:
            return projected_a * projected_b
        return torch.nn.functional.leaky_relu(projected_a) + torch.nn.functional.leaky_relu(
            projected_b
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        augmented = torch.cat((x, self.interaction_features(x)), dim=1)
        return self.encoder(augmented)

    def decode(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.decoder(embedding)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(x)
        return embedding, self.decode(embedding)

    def regularization_loss(self) -> torch.Tensor:
        denominator = 2 * self.input_dim * self.interaction_rank
        return (self.factor_a.abs().sum() + self.factor_b.abs().sum()) / denominator


class PlainAutoencoder(nn.Module):
    def __init__(self, input_dim: int, embedding_size: int = 10) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Linear(128, embedding_size),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_size, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 512),
            nn.LeakyReLU(),
            nn.Linear(512, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(x)
        return embedding, self.decoder(embedding)


def _set_seed(seed: int) -> None:
    random_state = np.random.RandomState(seed)
    torch_seed = int(random_state.randint(np.iinfo(np.int32).max))
    random.seed(torch_seed)
    np.random.seed(torch_seed)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(torch_seed)


def _encode_all(
    model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int
) -> np.ndarray:
    model.eval()
    embeddings = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=False):
            embeddings.append(model.encode(batch.to(device)).cpu().numpy())
    return np.concatenate(embeddings, axis=0)


def _cluster(embedding: np.ndarray, seed: int, min_points: int) -> np.ndarray:
    _set_seed(seed)
    clusterer = DCTree_Clusterer(
        min_points=min_points, increase_inter_cluster_distance=True
    )
    return np.asarray(clusterer.fit_predict(embedding))


def fit_original_shade(
    x: np.ndarray,
    seed: int,
    config: ExperimentConfig,
    device: torch.device,
    dc_distance_matrix: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    _set_seed(seed)
    original_x = np.asarray(x, dtype=np.float32)
    tensor_x = torch.from_numpy(original_x)
    train_data = TensorDataset(torch.arange(len(tensor_x)), tensor_x)
    train_loader = DataLoader(
        train_data, batch_size=config.batch_size, shuffle=True, drop_last=False
    )
    model = PlainAutoencoder(
        input_dim=original_x.shape[1], embedding_size=config.embedding_size
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    reconstruction_loss = nn.MSELoss()

    start = time.perf_counter()
    if dc_distance_matrix is None:
        dc_distance_matrix = DCTree(
            original_x, min_points=config.min_points
        ).dc_distances()
    model.train()
    for _ in range(config.epochs):
        for indices, batch_x in train_loader:
            if len(batch_x) <= config.min_points:
                continue
            batch_x = batch_x.to(device)
            embedding, reconstructed = model(batch_x)
            loss_rec = reconstruction_loss(reconstructed, batch_x)

            index_array = indices.numpy()
            dc_target = torch.as_tensor(
                dc_distance_matrix[np.ix_(index_array, index_array)],
                dtype=embedding.dtype,
                device=device,
            )
            embedding_distances = _squared_euclidean_distance(embedding, embedding)
            loss_density = (embedding_distances - dc_target).pow(2).mean()
            loss = loss_rec + loss_density
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    embedding = _encode_all(model, tensor_x, device, config.batch_size)
    labels = _cluster(embedding, seed, config.min_points)
    runtime = time.perf_counter() - start
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return labels, embedding, parameter_count, runtime


def _squared_euclidean_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    differences = x.unsqueeze(1) - y.unsqueeze(0)
    return differences.pow(2).sum(dim=2)


def fit_improved_shade(
    x: np.ndarray,
    seed: int,
    config: ExperimentConfig,
    *,
    model_kind: str,
    interaction_rank: int = 16,
    gamma: float = 0.0,
    device: Optional[torch.device] = None,
    dc_distance_matrix: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    if model_kind not in {"interaction", "sparse", "capacity"}:
        raise ValueError("model_kind must be interaction, sparse, or capacity")
    if model_kind != "sparse" and gamma != 0:
        raise ValueError("gamma is only supported for the sparse model")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")

    _set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original_x = np.asarray(x, dtype=np.float32)
    tensor_x = torch.from_numpy(original_x)
    train_data = TensorDataset(torch.arange(len(tensor_x)), tensor_x)
    train_loader = DataLoader(
        train_data, batch_size=config.batch_size, shuffle=True, drop_last=False
    )

    model = InteractionAutoencoder(
        input_dim=original_x.shape[1],
        embedding_size=config.embedding_size,
        interaction_rank=interaction_rank,
        interaction=model_kind != "capacity",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    reconstruction_loss = nn.MSELoss()

    start = time.perf_counter()
    if dc_distance_matrix is None:
        dc_distance_matrix = DCTree(
            original_x, min_points=config.min_points
        ).dc_distances()
    model.train()
    for _ in range(config.epochs):
        for indices, batch_x in train_loader:
            if len(batch_x) <= config.min_points:
                continue
            batch_x = batch_x.to(device)
            embedding, reconstructed = model(batch_x)
            loss_rec = reconstruction_loss(reconstructed, batch_x)

            index_array = indices.numpy()
            dc_target = torch.as_tensor(
                dc_distance_matrix[np.ix_(index_array, index_array)],
                dtype=embedding.dtype,
                device=device,
            )
            embedding_distances = _squared_euclidean_distance(embedding, embedding)
            loss_density = (embedding_distances - dc_target).pow(2).mean()
            loss = loss_rec + loss_density
            if model_kind == "sparse":
                loss = loss + gamma * model.regularization_loss()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    embedding = _encode_all(model, tensor_x, device, config.batch_size)
    labels = _cluster(embedding, seed, config.min_points)
    runtime = time.perf_counter() - start
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return labels, embedding, parameter_count, runtime


def evaluate_clustering(
    x: np.ndarray,
    embedding: np.ndarray,
    truth: np.ndarray,
    labels: np.ndarray,
    min_points: int,
    seed: int,
    dcsi_sample_limit: int = 2000,
) -> dict[str, float | int]:
    labels = np.asarray(labels)
    non_noise = labels >= 0
    if len(labels) > dcsi_sample_limit:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(labels), size=dcsi_sample_limit, replace=False))
    else:
        indices = np.arange(len(labels))
    dcsi_input = dcsiscore(x[indices], labels[indices].copy(), min_pts=min_points)
    dcsi_embedding = dcsiscore(
        embedding[indices], labels[indices].copy(), min_pts=min_points
    )
    return {
        "ari": float(adjusted_rand_score(truth, labels)),
        "nmi": float(normalized_mutual_info_score(truth, labels)),
        "dcsi_input": float(dcsi_input),
        "dcsi_embedding": float(dcsi_embedding),
        "dcsi_sample_size": int(len(indices)),
        "n_clusters": int(np.unique(labels[non_noise]).size),
        "noise_ratio": float(np.mean(~non_noise)),
    }
