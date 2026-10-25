"""
Collaborative Filtering Recommendation Model using PyTorch Matrix Factorization.
Learns user and item latent representations, user and item biases, and a global intercept.
Supports training with validation early stopping, metric tracking, and new-user latent projection.
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("ml.collaborative_model")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RatingsDataset(Dataset):
    """
    PyTorch Dataset for (user_idx, movie_idx, rating) triplets.
    """

    def __init__(self, user_indices: np.ndarray, movie_indices: np.ndarray, ratings: np.ndarray):
        self.user_indices = torch.tensor(user_indices, dtype=torch.long)
        self.movie_indices = torch.tensor(movie_indices, dtype=torch.long)
        self.ratings = torch.tensor(ratings, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.user_indices[idx], self.movie_indices[idx], self.ratings[idx]


class MatrixFactorizationNet(nn.Module):
    """
    Explicit-feedback Latent Factor Model with User/Item Biases and Global Mean:
    r_hat = global_mean + user_bias + movie_bias + (user_emb . movie_emb)
    """

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 32,
        global_mean: float = 3.5,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_dim = embedding_dim

        # Global bias initialized to dataset mean
        self.global_bias = nn.Parameter(torch.tensor([global_mean], dtype=torch.float32), requires_grad=True)

        # Biases
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)

        # Latent Embeddings
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.movie_emb = nn.Embedding(num_movies, embedding_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)
        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.movie_emb.weight, mean=0.0, std=0.05)

    def forward(self, u_idx: torch.Tensor, m_idx: torch.Tensor) -> torch.Tensor:
        dot = (self.user_emb(u_idx) * self.movie_emb(m_idx)).sum(dim=-1, keepdim=True)
        pred = self.global_bias + self.user_bias(u_idx) + self.movie_bias(m_idx) + dot
        return pred.squeeze(-1)


class CollaborativeRecommender:
    """
    Manages training, artifact persistence, evaluation, and inference for the
    PyTorch Matrix Factorization model.
    """

    def __init__(self, artifacts_dir: str = "artifacts/collaborative_model"):
        self.artifacts_dir = Path(artifacts_dir)
        self.model: Optional[MatrixFactorizationNet] = None
        self.user_to_idx: Dict[int, int] = {}
        self.idx_to_user: Dict[int, int] = {}
        self.movie_to_idx: Dict[int, int] = {}
        self.idx_to_movie: Dict[int, int] = {}
        self.global_mean: float = 3.5
        self.embedding_dim: int = 32
        self.config: Dict[str, Any] = {}
        self.train_history: List[Dict[str, Any]] = []
        self.is_loaded: bool = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        embedding_dim: int = 32,
        batch_size: int = 1024,
        epochs: int = 25,
        lr: float = 0.005,
        weight_decay: float = 1e-4,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Trains the Matrix Factorization model using Adam optimizer and MSE loss,
        validating at each epoch and retaining the best checkpoint.
        """
        set_seed(random_seed)
        logger.info(f"Training CollaborativeRecommender on {len(train_df)} ratings (Val: {len(val_df)})...")

        # Build ID mappings from training set
        unique_users = sorted(train_df["userId"].unique())
        unique_movies = sorted(train_df["movieId"].unique())

        self.user_to_idx = {int(uid): i for i, uid in enumerate(unique_users)}
        self.idx_to_user = {i: int(uid) for i, uid in enumerate(unique_users)}

        self.movie_to_idx = {int(mid): i for i, mid in enumerate(unique_movies)}
        self.idx_to_movie = {i: int(mid) for i, mid in enumerate(unique_movies)}

        self.global_mean = float(train_df["rating"].mean())
        self.embedding_dim = embedding_dim

        # Map train data
        u_train = np.array([self.user_to_idx[uid] for uid in train_df["userId"]])
        m_train = np.array([self.movie_to_idx[mid] for mid in train_df["movieId"]])
        r_train = train_df["rating"].values.astype(np.float32)

        # Map val data (filtering out unknown users/movies to prevent leakage errors)
        val_mask = val_df["userId"].isin(self.user_to_idx) & val_df["movieId"].isin(self.movie_to_idx)
        val_filtered = val_df[val_mask]

        u_val = np.array([self.user_to_idx[uid] for uid in val_filtered["userId"]])
        m_val = np.array([self.movie_to_idx[mid] for mid in val_filtered["movieId"]])
        r_val = val_filtered["rating"].values.astype(np.float32)

        train_dataset = RatingsDataset(u_train, m_train, r_train)
        val_dataset = RatingsDataset(u_val, m_val, r_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Initialize Model
        self.model = MatrixFactorizationNet(
            num_users=len(self.user_to_idx),
            num_movies=len(self.movie_to_idx),
            embedding_dim=embedding_dim,
            global_mean=self.global_mean,
        ).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        best_val_rmse = float("inf")
        best_state_dict = None
        best_epoch = -1
        self.train_history = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            total_train_loss = 0.0

            for u_b, m_b, r_b in train_loader:
                u_b = u_b.to(self.device)
                m_b = m_b.to(self.device)
                r_b = r_b.to(self.device)

                optimizer.zero_grad()
                pred = self.model(u_b, m_b)
                loss = criterion(pred, r_b)
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item() * len(r_b)

            train_loss = total_train_loss / len(train_dataset)

            # Validation
            self.model.eval()
            total_val_se = 0.0
            total_val_ae = 0.0
            with torch.no_grad():
                for u_b, m_b, r_b in val_loader:
                    u_b = u_b.to(self.device)
                    m_b = m_b.to(self.device)
                    r_b = r_b.to(self.device)

                    pred = self.model(u_b, m_b).clamp(0.5, 5.0)
                    total_val_se += ((pred - r_b) ** 2).sum().item()
                    total_val_ae += (pred - r_b).abs().sum().item()

            val_rmse = np.sqrt(total_val_se / len(val_dataset))
            val_mae = total_val_ae / len(val_dataset)

            epoch_record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_rmse": round(val_rmse, 4),
                "val_mae": round(val_mae, 4),
            }
            self.train_history.append(epoch_record)

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_epoch = epoch
                best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

            if epoch % 5 == 0 or epoch == epochs:
                logger.info(
                    f"Epoch {epoch:02d}/{epochs} - Train Loss: {train_loss:.4f} | "
                    f"Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f}"
                )

        # Restore best weights
        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)

        self.config = {
            "num_users": len(self.user_to_idx),
            "num_movies": len(self.movie_to_idx),
            "embedding_dim": embedding_dim,
            "global_mean": round(self.global_mean, 4),
            "epochs_trained": epochs,
            "best_epoch": best_epoch,
            "best_val_rmse": round(best_val_rmse, 4),
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "random_seed": random_seed,
        }

        self.is_loaded = True
        logger.info(f"Collaborative training complete! Best Val RMSE: {best_val_rmse:.4f} at epoch {best_epoch}.")
        return self.config

    def save(self) -> None:
        """
        Persists PyTorch model weights, ID dictionaries, training history, and config.
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("Cannot save unfitted CollaborativeRecommender.")

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), self.artifacts_dir / "model_weights.pt")

        with open(self.artifacts_dir / "user_to_idx.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.user_to_idx.items()}, f)

        with open(self.artifacts_dir / "idx_to_user.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.idx_to_user.items()}, f)

        with open(self.artifacts_dir / "movie_to_idx.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.movie_to_idx.items()}, f)

        with open(self.artifacts_dir / "idx_to_movie.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self.idx_to_movie.items()}, f)

        with open(self.artifacts_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2)

        with open(self.artifacts_dir / "train_history.json", "w", encoding="utf-8") as f:
            json.dump(self.train_history, f, indent=2)

        logger.info(f"CollaborativeRecommender artifacts saved to {self.artifacts_dir}")

    def load(self) -> None:
        """
        Loads saved model weights, configs, and ID mappings from disk.
        """
        weights_path = self.artifacts_dir / "model_weights.pt"
        config_path = self.artifacts_dir / "config.json"
        u_map_path = self.artifacts_dir / "user_to_idx.json"
        m_map_path = self.artifacts_dir / "movie_to_idx.json"

        if not (weights_path.exists() and config_path.exists() and u_map_path.exists() and m_map_path.exists()):
            raise FileNotFoundError(
                f"Missing collaborative model artifacts in {self.artifacts_dir}. Train the model first."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        with open(u_map_path, "r", encoding="utf-8") as f:
            self.user_to_idx = {int(k): v for k, v in json.load(f).items()}
        with open(self.artifacts_dir / "idx_to_user.json", "r", encoding="utf-8") as f:
            self.idx_to_user = {int(k): v for k, v in json.load(f).items()}

        with open(m_map_path, "r", encoding="utf-8") as f:
            self.movie_to_idx = {int(k): v for k, v in json.load(f).items()}
        with open(self.artifacts_dir / "idx_to_movie.json", "r", encoding="utf-8") as f:
            self.idx_to_movie = {int(k): v for k, v in json.load(f).items()}

        self.global_mean = float(self.config.get("global_mean", 3.5))
        self.embedding_dim = int(self.config.get("embedding_dim", 32))

        self.model = MatrixFactorizationNet(
            num_users=len(self.user_to_idx),
            num_movies=len(self.movie_to_idx),
            embedding_dim=self.embedding_dim,
            global_mean=self.global_mean,
        ).to(self.device)

        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        hist_path = self.artifacts_dir / "train_history.json"
        if hist_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                self.train_history = json.load(f)

        self.is_loaded = True
        logger.info(
            f"Loaded CollaborativeRecommender ({len(self.user_to_idx)} users, "
            f"{len(self.movie_to_idx)} movies, dim={self.embedding_dim})"
        )

    def is_known_user(self, user_id: int) -> bool:
        return user_id in self.user_to_idx

    def is_known_movie(self, movie_id: int) -> bool:
        return movie_id in self.movie_to_idx

    def predict_rating(self, user_id: int, movie_id: int) -> Optional[float]:
        """
        Predicts explicit rating for known (user_id, movie_id). Returns None if unknown.
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("CollaborativeRecommender is not loaded.")

        if user_id not in self.user_to_idx or movie_id not in self.movie_to_idx:
            return None

        u_idx = torch.tensor([self.user_to_idx[user_id]], dtype=torch.long, device=self.device)
        m_idx = torch.tensor([self.movie_to_idx[movie_id]], dtype=torch.long, device=self.device)

        with torch.no_grad():
            pred = self.model(u_idx, m_idx).clamp(0.5, 5.0)
            return float(pred.item())

    def predict_all_for_user(
        self,
        user_id: int,
        exclude_movie_ids: Optional[List[int]] = None,
    ) -> Dict[int, float]:
        """
        Computes predicted ratings for all known movies for a known user.
        Excludes specified movie IDs.
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("CollaborativeRecommender is not loaded.")

        if user_id not in self.user_to_idx:
            raise KeyError(f"User ID {user_id} not present in collaborative model training set.")

        u_idx_val = self.user_to_idx[user_id]
        exclude_set = set(exclude_movie_ids or [])

        # Filter movies
        target_movie_ids = [mid for mid in self.movie_to_idx.keys() if mid not in exclude_set]
        if not target_movie_ids:
            return {}

        target_m_indices = [self.movie_to_idx[mid] for mid in target_movie_ids]

        u_tensor = torch.full((len(target_m_indices),), u_idx_val, dtype=torch.long, device=self.device)
        m_tensor = torch.tensor(target_m_indices, dtype=torch.long, device=self.device)

        with torch.no_grad():
            preds = self.model(u_tensor, m_tensor).clamp(0.5, 5.0).cpu().numpy()

        return {mid: float(preds[i]) for i, mid in enumerate(target_movie_ids)}

    def infer_user_factors_and_predict(
        self,
        movie_ratings: Dict[int, float],
        exclude_rated: bool = True,
        lambda_reg: float = 0.1,
    ) -> Dict[int, float]:
        """
        For new user onboarding:
        Projects the new user's ratings into the collaborative latent space using Ridge Regression
        on the learned movie embeddings:
        p_u = (Q_r^T Q_r + lambda * I)^(-1) Q_r^T (r_r - mu - b_r)
        Then computes predicted ratings across all catalog movies.
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("CollaborativeRecommender is not loaded.")

        # Find which rated movies exist in the model
        valid_items = [mid for mid in movie_ratings if mid in self.movie_to_idx]
        if len(valid_items) == 0:
            return {}

        # Extract item embeddings and item biases
        m_indices = [self.movie_to_idx[mid] for mid in valid_items]
        m_tensor = torch.tensor(m_indices, dtype=torch.long, device=self.device)

        with torch.no_grad():
            Q_r = self.model.movie_emb(m_tensor).cpu().numpy()  # (n_rated, d)
            b_r = self.model.movie_bias(m_tensor).squeeze(-1).cpu().numpy()  # (n_rated,)
            mu = self.model.global_bias.item()

        r_r = np.array([movie_ratings[mid] for mid in valid_items], dtype=np.float32)
        y = r_r - mu - b_r  # residual to be explained by user latent factor and user bias

        # Joint estimation: estimate [p_u, b_u]
        # Design matrix X: [Q_r, 1]
        ones = np.ones((len(valid_items), 1), dtype=np.float32)
        X = np.hstack([Q_r, ones])  # (n_rated, d + 1)
        d_total = X.shape[1]

        # Regularization: lambda on p_u, smaller lambda on b_u
        reg_matrix = np.eye(d_total, dtype=np.float32) * lambda_reg
        reg_matrix[-1, -1] = lambda_reg * 0.1  # slightly lower reg on bias

        # Solve (X^T X + reg)^(-1) X^T y
        A = X.T @ X + reg_matrix
        b_vec = X.T @ y
        solution = np.linalg.solve(A, b_vec)

        p_u = solution[:-1]
        b_u = solution[-1]

        # Predict across all movies in collaborative catalog
        all_m_indices = list(self.idx_to_movie.keys())
        all_m_tensor = torch.tensor(all_m_indices, dtype=torch.long, device=self.device)

        with torch.no_grad():
            all_Q = self.model.movie_emb(all_m_tensor).cpu().numpy()  # (N, d)
            all_b = self.model.movie_bias(all_m_tensor).squeeze(-1).cpu().numpy()  # (N,)

        preds = mu + b_u + all_b + (all_Q @ p_u)
        preds = np.clip(preds, 0.5, 5.0)

        exclude_set = set(movie_ratings.keys()) if exclude_rated else set()
        results = {}
        for i, mid in enumerate(self.idx_to_movie.values()):
            if mid not in exclude_set:
                results[mid] = float(preds[i])

        return results
