import numpy as np
import pandas as pd
import torch
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.config import BOUNDS, HORIZON
from src.features import FEATURES

SEQUENCE_LENGTH = 24
LEAD = pd.Timedelta(hours=HORIZON)


class Naive:
    family = "naive"

    def __init__(self, target):
        self.target = target

    def fit(self, train):
        return self

    def predict(self, frame):
        return frame[self.target].to_numpy()


class RandomForest:
    family = "random_forest"

    def __init__(self, target):
        self.target = target
        self.model = RandomForestRegressor(n_estimators=100, min_samples_leaf=10, n_jobs=-1, random_state=0)

    def fit(self, train):
        self.model.fit(train[FEATURES], train[f"target_{self.target}"])
        return self

    def predict(self, frame):
        return self.model.predict(frame[FEATURES])


class ProphetModel:
    family = "prophet"

    def __init__(self, target):
        self.target = target
        self.model = Prophet(uncertainty_samples=0)
        self.model.add_regressor("lag_24h")

    def _frame(self, frame):
        return pd.DataFrame({"ds": frame.index + LEAD, "lag_24h": frame[self.target].to_numpy()})

    def fit(self, train):
        self.model.fit(self._frame(train).assign(y=train[f"target_{self.target}"].to_numpy()))
        return self

    def predict(self, frame):
        return self.model.predict(self._frame(frame))["yhat"].to_numpy()


class Network(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.lstm = nn.LSTM(inputs, 64, batch_first=True)
        self.head = nn.Linear(64, 1)

    def forward(self, sequences):
        output, _ = self.lstm(sequences)
        return self.head(output[:, -1]).squeeze(-1)


class LSTMModel:
    family = "lstm"
    epochs = 20

    def __init__(self, target):
        self.target = target
        self.scaler = StandardScaler()
        self.network = Network(len(FEATURES))

    def _sequences(self, frame):
        scaled = self.scaler.transform(frame[FEATURES])
        windows = np.lib.stride_tricks.sliding_window_view(scaled, SEQUENCE_LENGTH, axis=0)
        return torch.tensor(windows.transpose(0, 2, 1).copy(), dtype=torch.float32)

    def fit(self, train):
        torch.manual_seed(0)
        self.scaler.fit(train[FEATURES])
        values = train[f"target_{self.target}"].to_numpy()[SEQUENCE_LENGTH - 1 :]
        self.mean, self.std = values.mean(), values.std() or 1.0
        labels = torch.tensor((values - self.mean) / self.std, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(self._sequences(train), labels), batch_size=64, shuffle=True
        )
        optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-3)
        self.network.train()
        for _ in range(self.epochs):
            for sequences, expected in loader:
                optimizer.zero_grad()
                nn.functional.mse_loss(self.network(sequences), expected).backward()
                optimizer.step()
        return self

    def predict(self, frame):
        self.network.eval()
        with torch.no_grad():
            scaled = self.network(self._sequences(frame)).numpy()
        return np.concatenate([np.full(SEQUENCE_LENGTH - 1, np.nan), scaled * self.std + self.mean])


CANDIDATES = [RandomForest, ProphetModel, LSTMModel]


def predict(model, frame):
    return np.clip(model.predict(frame), *BOUNDS[model.target])
