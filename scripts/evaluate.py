import argparse, os, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.tcdfkg.utils.config import load_cfg
from src.tcdfkg.data.loaders import load_mts
from src.tcdfkg.causality.tcg import load_tcg
from src.tcdfkg.anomaly.detector import Detector
from src.tcdfkg.anomaly.mad import MadNormalizer
from src.tcdfkg.anomaly.pot import PotPerFeature
from src.tcdfkg.anomaly.pot2 import PotGlobal
from src.tcdfkg.anomaly.iqr import IqrDetector
from src.tcdfkg.anomaly.autoencoder import AutoEncoderDetector
from typing import Optional

class WindowDataset(Dataset):
    def __init__(self, Xn: np.ndarray, w: int, start:int, end:int):
        self.X, self.w = Xn, w
        self.ts = list(range(max(w, start), end))
    def __len__(self): return len(self.ts)
    def __getitem__(self, idx):
        t = self.ts[idx]
        xw = self.X[:, t-self.w:t]
        yt = self.X[:, t]
        return torch.from_numpy(xw).float(), torch.from_numpy(yt).float()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", required=True)
    ap.add_argument("--model_anom_yaml", required=True)
    ap.add_argument("--training_yaml", required=True)
    ap.add_argument("--tcg_path", default="artifacts/tcg.json")
    ap.add_argument("--save_dir", default="artifacts")
    ap.add_argument("--use_test_file", action="store_true", help="dùng đường dẫn test nếu có trong dataset.yaml")
    ap.add_argument("--anomaly_algo", choices=["pot", "pot2", "iqr", "autoencoder"], default="pot",
                    help="thuật toán phát hiện bất thường: pot (mặc định), pot2, iqr hoặc autoencoder")
    ap.add_argument("--normalize", dest="normalize", action="store_true",
                    help="chuẩn hoá dữ liệu đầu vào bằng z-score (mặc định)")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false",
                    help="bỏ qua bước chuẩn hoá z-score")
    ap.set_defaults(normalize=None)
    args = ap.parse_args()

    cfg = load_cfg(args.dataset_yaml, args.model_anom_yaml, args.save_dir)
    # load data
    if args.use_test_file and "test" in cfg.dataset.get("mts", {}):
        print(f"[INFO] Đang đọc file test")
        df = load_mts(cfg.dataset["mts"]["test"])
    else:
        print(f"[INFO] Không tìm thấy test file, dùng train file")
        df = load_mts(cfg.dataset["mts"]["train"])   # fallback: dùng đuôi của train làm test
    X = df.to_numpy(dtype=float).T
    # load normalizer
    nz = np.load(os.path.join(args.save_dir, "normalizer.npz"))
    stored_normalize = bool(nz["normalize"].item()) if "normalize" in nz.files else True
    if args.normalize is None:
        do_normalize = stored_normalize
    else:
        do_normalize = args.normalize
        if do_normalize != stored_normalize:
            print("[WARN] Tuỳ chọn normalize khác với cài đặt khi huấn luyện. Sử dụng giá trị do người dùng chỉ định.")
    if do_normalize:
        mu, sd = nz["mu"], nz["sd"]
        Xn = (X - mu) / sd
    else:
        Xn = X

    w = cfg.model_causal.get("encoder", cfg.model_causal).get("window", 256)
    if X.shape[1] <= w:
        w_new = max(1, X.shape[1] - 1)
        print(f"[WARN] window {w} >= series length {X.shape[1]}; using window {w_new}")
        if "encoder" in cfg.model_causal:
            cfg.model_causal["encoder"]["window"] = w_new
        else:
            cfg.model_causal["window"] = w_new
        w = w_new
    ds = WindowDataset(Xn, w=w, start=0, end=X.shape[1])
    dl = DataLoader(ds, batch_size=256, shuffle=False)

    # load TCG & model
    tcg = load_tcg(args.tcg_path)
    enc_cfg = cfg.model_causal["encoder"] if "encoder" in cfg.model_causal else cfg.model_causal
    attn_cfg = cfg.model_causal["attention"] if "attention" in cfg.model_causal else {"dmax": 32, "bias_mlp_hidden": 16}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det = Detector(enc_cfg=enc_cfg, attn_cfg=attn_cfg, tcg=tcg, device=str(device))
    ckpt = torch.load(os.path.join(args.save_dir, "detector.ckpt"), map_location=device)
    det.load_state_dict(ckpt); det.eval()

    # predict
    preds, gts = [], []
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(device); yb = yb.to(device)
            yhat = det(xb)
            preds.append(yhat.cpu().numpy()); gts.append(yb.cpu().numpy())
    Yhat = np.concatenate(preds, axis=0)  # (T_eff, N)
    Y = np.concatenate(gts, axis=0)

    # anomaly scores
    errors = np.abs(Yhat - Y)
    if args.anomaly_algo == "pot":
        norm = MadNormalizer(eps=cfg.model_causal.get("threshold", {}).get("eps_mad", 1e-6))
        norm.med, norm.mad = nz["med"], nz["mad"]
        A = norm.transform(errors)

        with open(os.path.join(args.save_dir, "thresholds.json")) as f:
            taus = {int(k): float(v) for k, v in json.load(f).items()}
        pot = PotPerFeature()
        Ypred = pot.predict(A, taus=taus)  # (T_eff, N)
    elif args.anomaly_algo == "pot2":
        norm = MadNormalizer(eps=cfg.model_causal.get("threshold", {}).get("eps_mad", 1e-6))
        norm.med, norm.mad = nz["med"], nz["mad"]
        A = norm.transform(errors)
        with open(os.path.join(args.save_dir, "pot2_threshold.json")) as f:
            tau = float(json.load(f)["tau"])
        pot = PotGlobal()
        Ypred = pot.predict(A, tau)
    elif args.anomaly_algo == "autoencoder":
        ae_cfg = cfg.model_causal.get("autoencoder", {})
        ae = AutoEncoderDetector(n_features=Y.shape[1], device=str(device), **ae_cfg)
        state = torch.load(os.path.join(args.save_dir, "autoencoder.ckpt"), map_location=device)
        ae.model.load_state_dict(state)
        with open(os.path.join(args.save_dir, "autoencoder_threshold.json")) as f:
            tau = float(json.load(f)["tau"])
        Ypred = ae.predict(Y, tau)
    else:
        # --- IQR-based thresholding ---

        iqr = IqrDetector()
        # q25/q75 here contain the 20th and 80th percentile statistics
        iqr.med, iqr.q25, iqr.q75 = nz["med"], nz["q25"], nz["q75"]
        with open(os.path.join(args.save_dir, "iqr_threshold.json")) as f:
            tau = float(json.load(f)["tau"])
        Ypred = iqr.predict(errors, tau)

    # ---- Accuracy metrics -------------------------------------------------
    def _load_labels(path: str) -> Optional[np.ndarray]:
        """Load label array from ``path`` if it exists."""
        if not path or not os.path.exists(path):
            return None
        if path.endswith(".npy"):
            return np.load(path)
        if path.endswith(".parquet"):
            return pd.read_parquet(path).to_numpy().reshape(-1)
        if path.endswith(".csv"):
            return pd.read_csv(path).to_numpy().reshape(-1)
        raise ValueError(f"Unsupported label file format: {path}")

    label_path = cfg.dataset.get("mts", {}).get("label")
    if label_path:
        print(f"[INFO] Đang đọc file label: {label_path}")
    else:
        print("[WARN] Không tìm thấy đường dẫn file label trong config.")
    labels = _load_labels(label_path)
    if labels is not None:
        # Align labels with prediction timestamps (skip initial window)
        y_true = labels[ds.ts]
        y_pred_ts = (Ypred.sum(axis=1) > 0).astype(int)
        y_true_ts = (y_true != 0).astype(int)

        tp = int(((y_pred_ts == 1) & (y_true_ts == 1)).sum())
        fp = int(((y_pred_ts == 1) & (y_true_ts == 0)).sum())
        fn = int(((y_pred_ts == 0) & (y_true_ts == 1)).sum())

        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        metrics = {"precision": precision, "recall": recall, "f1": f1}
        print("[METRICS]", json.dumps(metrics))
        with open(os.path.join(args.save_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f)
    else:
        print("[WARN] Label file not found. Skipping metric computation.")

    # Lưu outputs
    pd.DataFrame(Yhat, columns=df.columns[:Yhat.shape[1]]).to_parquet(os.path.join(args.save_dir, "preds.parquet"))
    pd.DataFrame(Ypred, columns=df.columns[:Ypred.shape[1]]).to_parquet(os.path.join(args.save_dir, "anomaly_labels.parquet"))
    print("[OK] Saved preds.parquet & anomaly_labels.parquet")

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    main()
