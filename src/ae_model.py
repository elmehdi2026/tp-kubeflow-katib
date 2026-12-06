import json
import numpy as np
import optuna
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

optuna.logging.set_verbosity(optuna.logging.WARNING)


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int = 784, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def load_oneclass_data(max_train_zeros: int = 1500, max_test: int = 2000):
    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(root="/tmp/data", train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root="/tmp/data", train=False, download=True, transform=tfm)

    # On garde UNIQUEMENT les images du chiffre "0" pour l'entraînement et la validation
    x_all = train_ds.data.float().view(-1, 784) / 255.0
    y_all = train_ds.targets
    x_zeros = x_all[y_all == 0][:max_train_zeros]

    split = int(0.8 * len(x_zeros))
    x_train, x_val = x_zeros[:split], x_zeros[split:]

    # Sur le jeu de test : 1 = chiffre "0" (cible), 0 = autre chiffre (anomalie)
    x_test = test_ds.data.float().view(-1, 784)[:max_test] / 255.0
    y_test_is_zero = (test_ds.targets[:max_test] == 0).numpy().astype(int)
    return x_train, x_val, x_test, y_test_is_zero


def train_and_val_mse(x_train, x_val, latent_dim: int, lr: float, epochs: int = 6):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(784, latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss(reduction="none")

    loader = DataLoader(TensorDataset(x_train), batch_size=64, shuffle=True)
    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb).mean()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_errors = criterion(model(x_val.to(device)), x_val.to(device)).mean(dim=1).cpu().numpy()
    return model, float(np.mean(val_errors)), val_errors


def run_katib_like_tuning_and_eval(output_path: str = "/tmp/results.json"):
    x_train, x_val, x_test, y_test = load_oneclass_data()

    # Recherche automatique des meilleurs hyperparamètres (minimiser val_mse)
    def objective(trial):
        latent_dim = trial.suggest_categorical("latent_dim", [8, 16, 32])
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        _, val_mse, _ = train_and_val_mse(x_train, x_val, latent_dim=latent_dim, lr=lr, epochs=6)
        return val_mse

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=8)

    best_params = study.best_params
    model, _, val_errors = train_and_val_mse(
        x_train, x_val, latent_dim=best_params["latent_dim"], lr=best_params["lr"], epochs=10
    )

    device = next(model.parameters()).device
    criterion = nn.MSELoss(reduction="none")
    with torch.no_grad():
        test_errors = criterion(model(x_test.to(device)), x_test.to(device)).mean(dim=1).cpu().numpy()

    # Plus l'erreur est petite, plus la probabilité d'être un "0" est élevée
    roc_auc = float(roc_auc_score(y_test, -test_errors))
    threshold = float(np.percentile(val_errors, 95))
    preds_zero = (test_errors <= threshold).astype(int)
    f1 = float(f1_score(y_test, preds_zero))

    summary = {
        "best_hyperparameters": best_params,
        "best_val_mse": float(study.best_value),
        "threshold_mse": threshold,
        "test_roc_auc": roc_auc,
        "test_f1_class_0": f1,
    }
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary