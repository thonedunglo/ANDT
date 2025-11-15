import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional
import warnings
from tcdfkg.utils.early_stopping import EarlyStopping
from tqdm import tqdm

# --------- Dataset window cho Time Series ---------
class TimeSeriesWindowDataset(Dataset):
    def __init__(self, X, window):
        """
        X: numpy array [N, T] (N biến, T time step)
        window: kích thước cửa sổ
        """
        assert X.ndim == 2
        self.X = X.astype(np.float32)
        self.N, self.T = self.X.shape
        self.window = window
    def __len__(self):
        return self.T - self.window
    def __getitem__(self, idx):
        xw = self.X[:, idx:idx+self.window]   # [N, window]
        yt = self.X[:, idx+self.window]       # [N]
        return torch.from_numpy(xw), torch.from_numpy(yt)

# --------- Depthwise Separable Conv1d (chuẩn TCDF) ---------
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, ch, ksz=3, dilation=1):
        super().__init__()
        padding = (ksz - 1) * dilation
        self.depthwise = nn.Conv1d(ch, ch, ksz, padding=padding, dilation=dilation, groups=ch)
        self.pointwise = nn.Conv1d(ch, ch, 1)
        self._pad = padding
    def forward(self, x):
        out = self.depthwise(x)
        if self._pad:
            out = out[..., :-self._pad]
        out = self.pointwise(out)
        return out

# --------- TCN Block với Depthwise Separable Conv ---------
class TCNBlock(nn.Module):
    def __init__(self, ch, ksz=3, dilation=1, drop=0.0):
        super().__init__()
        self.c1 = DepthwiseSeparableConv1d(ch, ksz, dilation)
        self.c2 = DepthwiseSeparableConv1d(ch, ksz, dilation)
        self.n1 = nn.BatchNorm1d(ch); self.n2 = nn.BatchNorm1d(ch)
        self.do = nn.Dropout(drop)
    def forward(self, x):
        y = self.do(self.n1(F.relu(self.c1(x))))
        y = self.n2(F.relu(self.c2(y)))
        return x + y

# --------- Temporal CNN với Depthwise Separable ---------
class TemporalCNN(nn.Module):
    def __init__(self, in_ch, hid_ch=64, out_ch=1, dil=(1,2,4,8,16), ksz=3, drop=0.1):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, hid_ch, 1)
        self.blocks = nn.ModuleList([TCNBlock(hid_ch, ksz, d, drop) for d in dil])
        self.head = nn.Conv1d(hid_ch, out_ch, 1)
    def forward(self, x):
        h = F.relu(self.inp(x))
        for b in self.blocks:
            h = b(h)
        return self.head(h)  # (B,1,T)

# --------- Hàm entropy cho attention ---------
def att_entropy(att_probs):
    # att_probs: [N, N]
    entropy = - (att_probs * torch.log(att_probs + 1e-8)).sum(dim=0).mean()
    return -entropy  # càng âm càng sparse

# --------- TCDF chính ---------
class TCDF(nn.Module):
    """
    TCDF-style: attention nguồn→đích để chọn ứng viên, CNN nhân quả giãn nở dự báo X_j.
    Sau train, dùng softmax theo cột để lấy s_{i->j} và dùng saliency theo thời gian để ước lượng trễ.
    """
    def __init__(self, num_series, window, dilations=(1,2,4,8,16), kernel_size=3, hid_ch=64, dropout=0.1, device="cpu"):
        super().__init__()
        self.N, self.w = num_series, window
        self.register_buffer("diag_mask", (~torch.eye(self.N, dtype=torch.bool)).float())
        self.att_logits = nn.Parameter(0.01 * torch.randn(self.N, self.N))  # i->j
        self.cnn = TemporalCNN(self.N, hid_ch, 1, tuple(dilations), kernel_size, dropout)
        self.bias_j = nn.Parameter(torch.zeros(self.N))
        self.device = torch.device(device)
        self.to(self.device)

    def att_softmax(self, tau=0.1):  # tau < 1 làm attention sắc nét hơn
        logits = self.att_logits + torch.log(self.diag_mask + 1e-8)
        return torch.softmax(logits / tau, dim=0)

    def forward(self, xw: torch.Tensor):
        # xw: (B,N,w) -> y_hat: (B,N)
        B, N, w = xw.shape
        assert N == self.N and w == self.w
        S = self.att_softmax().to(xw.device)  # (N,N)
        outs = []
        for j in range(self.N):
            s_col = S[:, j].view(1, N, 1)   # (1,N,1)
            xs = xw * s_col
            yseq = self.cnn(xs)             # (B,1,w)
            outs.append(yseq[:, 0, -1] + self.bias_j[j])
        return torch.stack(outs, dim=1)      # (B,N)

    def fit(
        self,
        X: np.ndarray,
        epochs=20,
        lr=1e-3,
        batch_size=64,
        verbose=True,
        num_workers=4,
        lambda_entropy=-0.02,
        early_stop: Optional[int] = None,
        validation_data: Optional[np.ndarray] = None,
        val_batch_size: Optional[int] = None,
    ):
        """
        Fit TCDF cho X: [N, T]
        Với data lớn, dùng DataLoader sinh batch động, tiết kiệm RAM/GPU.
        """
        N, T = X.shape; assert N == self.N
        num_windows = T - self.w
        if num_windows <= 0:
            raise ValueError(
                f"TCDF.fit needs at least one window but got X.shape={X.shape}, "
                f"window={self.w} -> {num_windows} windows"
            )

        dataset = TimeSeriesWindowDataset(X, self.w)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
        val_loader = None
        if validation_data is not None:
            if validation_data.ndim != 2 or validation_data.shape[0] != self.N:
                raise ValueError(
                    "validation_data must have shape (num_series, T_val) matching the training input"
                )
            if validation_data.shape[1] <= self.w:
                warnings.warn(
                    "validation_data is too short for the specified window; "
                    "validation loss will not be computed",
                    RuntimeWarning,
                )
            else:
                val_dataset = TimeSeriesWindowDataset(validation_data, self.w)
                val_loader = DataLoader(
                    val_dataset,
                    batch_size=val_batch_size or batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=True,
                )
        opt = torch.optim.Adam(self.parameters(), lr=float(lr))
        mse = nn.MSELoss()
        es = EarlyStopping(patience=early_stop) if early_stop is not None else None
        train_losses = []
        val_losses = []
        for ep in range(epochs):
            self.train(); loss_sum = 0.0; n = 0
            pbar = tqdm(loader, desc=f"[TCDF] Epoch {ep+1}/{epochs}", disable=not verbose, leave=False)
            for xb, yb in pbar:
                xb = xb.to(self.device, non_blocking=True)        # xb: [B, N, w]
                yb = yb.to(self.device, non_blocking=True)        # yb: [B, N]
                opt.zero_grad(); yhat = self.forward(xb)
                loss_pred = mse(yhat, yb)
                # --- Add attention entropy regularization ---
                att_probs = self.att_softmax()
                entropy = - (att_probs * torch.log(att_probs + 1e-8)).sum(dim=0).mean()
                loss = loss_pred + lambda_entropy * entropy
                # --------------------------------------------
                loss.backward(); opt.step()
                loss_sum += loss.item() * xb.size(0); n += xb.size(0)
                pbar.set_postfix(loss=loss_sum/max(1,n))
                del xb, yb, yhat, loss
                torch.cuda.empty_cache()
            epoch_loss = loss_sum/max(1,n)
            train_losses.append(epoch_loss)
            val_loss = None
            if val_loader is not None:
                self.eval(); val_sum = 0.0; m = 0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb = xb.to(self.device, non_blocking=True)
                        yb = yb.to(self.device, non_blocking=True)
                        yhat = self.forward(xb)
                        loss = mse(yhat, yb)
                        val_sum += loss.item() * xb.size(0)
                        m += xb.size(0)
                val_loss = val_sum / max(1, m)
                val_losses.append(val_loss)
            if verbose:
                if val_loss is not None:
                    print(f"[TCDF] epoch {ep+1:02d} | train loss={epoch_loss:.6f} | val loss={val_loss:.6f}")
                else:
                    print(f"[TCDF] epoch {ep+1:02d} | loss={epoch_loss:.6f}")
            monitor_loss = val_loss if val_loss is not None else epoch_loss
            if es and es.step(monitor_loss, self):
                if verbose:
                    print(f"[TCDF] early stopped at epoch {ep+1:02d}")
                break
        if es:
            es.restore_best(self)
        return {"train_loss": train_losses, "val_loss": val_losses}

    def get_attention(self) -> np.ndarray:
        with torch.no_grad(): return self.att_softmax().cpu().numpy()
