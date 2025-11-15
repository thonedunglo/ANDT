import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

try:  # Prefer editable "src" layout when available
    from src.tcdfkg.utils.config import load_cfg
    from src.tcdfkg.utils.seed import set_seed
    from src.tcdfkg.data.loaders import load_mts
    from src.tcdfkg.causality.tcg import load_tcg
    from src.tcdfkg.anomaly.detector import Detector
    from src.tcdfkg.anomaly.mad import MadNormalizer
    from src.tcdfkg.anomaly.pot import PotPerFeature
    from src.tcdfkg.anomaly.pot2 import PotGlobal
    from src.tcdfkg.anomaly.iqr import IqrDetector
    from src.tcdfkg.anomaly.autoencoder import AutoEncoderDetector
    from src.tcdfkg.utils.plotting import plot_loss_curves
except ModuleNotFoundError:  # Fallback to installed package name
    from tcdfkg.utils.config import load_cfg
    from tcdfkg.utils.seed import set_seed
    from tcdfkg.data.loaders import load_mts
    from tcdfkg.causality.tcg import load_tcg
    from tcdfkg.anomaly.detector import Detector
    from tcdfkg.anomaly.mad import MadNormalizer
    from tcdfkg.anomaly.pot import PotPerFeature
    from tcdfkg.anomaly.pot2 import PotGlobal
    from tcdfkg.anomaly.iqr import IqrDetector
    from tcdfkg.anomaly.autoencoder import AutoEncoderDetector
    from tcdfkg.utils.plotting import plot_loss_curves

class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, w: int, start:int, end:int):
        """
        X: (N,T) z-scored; windows [t-w:t] -> predict X[:,t]
        range t in [start, end)
        """
        self.X, self.w = X, w
        self.ts = list(range(max(w, start), end))
    def __len__(self): return len(self.ts)
    def __getitem__(self, idx):
        t = self.ts[idx]
        xw = self.X[:, t-self.w:t]     # (N,w)
        yt = self.X[:, t]              # (N,)
        return torch.from_numpy(xw).float(), torch.from_numpy(yt).float()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", required=True)
    ap.add_argument("--model_anom_yaml", required=True)
    ap.add_argument("--training_yaml", required=True)
    ap.add_argument("--tcg_path", default="artifacts/tcg.json")
    ap.add_argument("--save_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--anomaly_algo", choices=["pot", "pot2", "iqr", "autoencoder"], default="pot",
                    help="thuật toán phát hiện bất thường: pot (mặc định), pot2, iqr hoặc autoencoder")
    ap.add_argument("--normalize", dest="normalize", action="store_true",
                    help="chuẩn hoá dữ liệu đầu vào bằng z-score (mặc định)")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false",
                    help="bỏ qua bước chuẩn hoá z-score")
    ap.set_defaults(normalize=None)
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = load_cfg(args.dataset_yaml, args.model_anom_yaml, args.save_dir)
    # Load data
    df = load_mts(cfg.dataset["mts"]["train"])
    X = df.to_numpy(dtype=float).T  # (N,T)
    # split train/val (nếu chưa có file riêng)
    val_ratio = 0.1
    T = X.shape[1]
    cut = int(T*(1 - val_ratio))
    # z-score theo train
    mu = X[:, :cut].mean(axis=1, keepdims=True)
    sd = X[:, :cut].std(axis=1, keepdims=True) + 1e-8
    do_normalize = True if args.normalize is None else args.normalize
    if do_normalize:
        Xn = (X - mu) / sd
    else:
        print("[INFO] Bỏ qua bước chuẩn hoá vì đã truyền --no-normalize")
        Xn = X.copy()

    # windows & loaders
    w = cfg.model_causal.get("encoder", cfg.model_causal).get("window", 256)  # fallback nếu cấu hình gộp
    if cut <= w:
        w_new = max(1, cut - 1)
        print(f"[WARN] window {w} >= series length {cut}; using window {w_new}")
        if "encoder" in cfg.model_causal:
            cfg.model_causal["encoder"]["window"] = w_new
        else:
            cfg.model_causal["window"] = w_new
        w = w_new
    manom = cfg.model_causal if "encoder" in cfg.model_causal else None
    enc_cfg = cfg.model_causal["encoder"] if "encoder" in cfg.model_causal else cfg.model_causal
    attn_cfg = cfg.model_causal["attention"] if "attention" in cfg.model_causal else {"dmax": 32, "bias_mlp_hidden": 16}

    ds_tr = WindowDataset(Xn, w=w, start=0, end=cut)
    ds_va = WindowDataset(Xn, w=w, start=cut, end=T)
    tr_cfg = cfg.model_causal.get("training", {})
    dl_tr = DataLoader(ds_tr, batch_size=int(tr_cfg.get("batch_size", 64)), shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False)

    # load TCG
    tcg = load_tcg(args.tcg_path)
    # init model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    det = Detector(enc_cfg=enc_cfg, attn_cfg=attn_cfg, tcg=tcg, device=str(device))
    # train
    lr = float(tr_cfg.get("lr", 1e-3))
    epochs = int(tr_cfg.get("epochs", 50))
    early = int(tr_cfg.get("early_stop", 7))
    history = det.fit(dl_tr, dl_va, lr=lr, epochs=epochs, early_stop=early)
    plot_loss_curves(
        history["train_loss"],
        history["val_loss"],
        os.path.join(args.save_dir, "detector_training_curve.png"),
        title="Detector training vs validation MSE",
        ylabel="MSE",
    )

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "detector.ckpt")
    torch.save(det.state_dict(), ckpt_path)
    # collect predictions for train/val and compute validation errors
    det.eval()
    preds_tr, gts_tr, preds_val, gts_val = [], [], [], []
    dl_tr_pred = DataLoader(ds_tr, batch_size=256, shuffle=False)
    with torch.no_grad():
        for xb, yb in dl_tr_pred:
            xb = xb.to(device)
            yhat = det(xb)
            preds_tr.append(yhat.cpu().numpy())
            gts_tr.append(yb.numpy())
        for xb, yb in dl_va:
            xb, yb = xb.to(device), yb.to(device)
            yhat = det(xb)
            preds_val.append(yhat.cpu().numpy())
            gts_val.append(yb.cpu().numpy())
    Yhat_tr = np.concatenate(preds_tr, axis=0)
    Y_tr = np.concatenate(gts_tr, axis=0)
    Yhat_val = np.concatenate(preds_val, axis=0)
    Y_val = np.concatenate(gts_val, axis=0)
    errors_val = np.abs(Yhat_val - Y_val)  # (T_val, N)
    # Thresholding
    th_cfg = cfg.model_causal.get("threshold", {})
    if args.anomaly_algo == "pot":
        norm = MadNormalizer(eps=float(th_cfg.get("eps_mad", 1e-6)))
        norm.fit(errors_val)
        pot = PotPerFeature(
            q0=float(th_cfg.get("pot_q0", 0.95)),
            gamma=float(th_cfg.get("pot_gamma", 0.99)),
            min_exceed=int(th_cfg.get("pot_min_exceed", 50)),
        )
        a_val = norm.transform(errors_val)
        taus = pot.fit(a_val)
        np.savez(os.path.join(args.save_dir, "normalizer.npz"),
                 mu=mu, sd=sd, med=norm.med, mad=norm.mad, normalize=do_normalize)
        with open(os.path.join(args.save_dir, "thresholds.json"), "w") as f:
            json.dump({str(k): float(v) for k, v in taus.items()}, f, indent=2)
        print(f"[OK] Saved: {ckpt_path}, normalizer.npz, thresholds.json")
    elif args.anomaly_algo == "pot2":
        norm = MadNormalizer(eps=float(th_cfg.get("eps_mad", 1e-6)))
        norm.fit(errors_val)
        pot = PotGlobal(
            q0=float(th_cfg.get("pot_q0", 0.95)),
            gamma=float(th_cfg.get("pot_gamma", 0.99)),
            min_exceed=int(th_cfg.get("pot_min_exceed", 50)),
        )
        a_val = norm.transform(errors_val)
        tau = pot.fit(a_val)
        np.savez(os.path.join(args.save_dir, "normalizer.npz"),
                 mu=mu, sd=sd, med=norm.med, mad=norm.mad, normalize=do_normalize)
        with open(os.path.join(args.save_dir, "pot2_threshold.json"), "w") as f:
            json.dump({"tau": float(tau)}, f, indent=2)
        print(f"[OK] Saved: {ckpt_path}, normalizer.npz, pot2_threshold.json")
    elif args.anomaly_algo == "autoencoder":
        ae_cfg = cfg.model_causal.get("autoencoder", {})
        ae = AutoEncoderDetector(n_features=Y_tr.shape[1], **ae_cfg)
        tau = ae.fit(Y_tr, Y_val)
        torch.save(ae.model.state_dict(), os.path.join(args.save_dir, "autoencoder.ckpt"))
        with open(os.path.join(args.save_dir, "autoencoder_threshold.json"), "w") as f:
            json.dump({"tau": float(tau)}, f, indent=2)
        np.savez(os.path.join(args.save_dir, "normalizer.npz"), mu=mu, sd=sd, normalize=do_normalize)
        print(f"[OK] Saved: {ckpt_path}, autoencoder.ckpt, autoencoder_threshold.json, normalizer.npz")
    else:
        iqr = IqrDetector()
        tau = iqr.fit(errors_val)
        mad = np.median(np.abs(errors_val - iqr.med), axis=0)
        # q25/q75 store statistics at the 20th and 80th percentiles
        np.savez(os.path.join(args.save_dir, "normalizer.npz"),
                 mu=mu, sd=sd, med=iqr.med, mad=mad, q25=iqr.q25, q75=iqr.q75, normalize=do_normalize)
        with open(os.path.join(args.save_dir, "iqr_threshold.json"), "w") as f:
            json.dump({"tau": float(tau)}, f, indent=2)
        print(f"[OK] Saved: {ckpt_path}, normalizer.npz, iqr_threshold.json")

if __name__ == "__main__":
    main()
