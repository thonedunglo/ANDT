import argparse
import os
import numpy as np
from src.tcdfkg.utils.config import load_cfg
from src.tcdfkg.utils.seed import set_seed
from src.tcdfkg.data.loaders import load_mts
from src.tcdfkg.causality.tcdf import TCDF
from src.tcdfkg.utils.plotting import plot_loss_curves

from src.tcdfkg.causality.delay import estimate_lags_tcdf_saliency
from src.tcdfkg.kg.verification import KGVerifier
from src.tcdfkg.causality.scorer import fuse_scores
from src.tcdfkg.causality.tcg import save_tcg
from tqdm import tqdm

def _infer_types_from_columns(cols):
    return {i: str(c) for i, c in enumerate(cols)}

def tcdf_hard_softmax_column(att_probs_col):
    """
    Input: att_probs_col: np.ndarray (N,), đã softmax
    Output: mask: np.ndarray (N,), bool, True nếu được chọn
    """
    sorted_idx = np.argsort(-att_probs_col)  # Giảm dần
    sorted_scores = att_probs_col[sorted_idx]
    gaps = sorted_scores[:-1] - sorted_scores[1:]
    n_gap = len(gaps)
    n_limit = n_gap // 2 if n_gap > 5 else n_gap
    best_gap = -1
    gap_pos = -1
    for k in range(1, n_limit):  # BỎ GAP ĐẦU TIÊN
        if gaps[k] > best_gap:
            best_gap = gaps[k]
            gap_pos = k
    if gap_pos == -1:  # fallback: giữ 2 edge lớn nhất
        mask = np.zeros_like(att_probs_col, dtype=bool)
        mask[sorted_idx[:2]] = True
        return mask
    tau = sorted_scores[gap_pos]
    mask = att_probs_col > tau
    # Luôn giữ ít nhất 2 edge nếu có causal
    if mask.sum() < 2:
        mask[sorted_idx[:2]] = True
    return mask

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_yaml", required=True)
    ap.add_argument("--model_causal_yaml", required=True)
    ap.add_argument("--save_dir", default="./artifacts")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = load_cfg(args.dataset_yaml, args.model_causal_yaml, args.save_dir, device=args.device)

    # 1) Load train data
    df = load_mts(cfg.dataset["mts"]["train"])
    X = df.to_numpy(dtype=float).T  # (N,T)

    # 2) Train TCDF + attention candidates
    tcdf_cfg = cfg.model_causal["tcdf"]
    model = TCDF(num_series=X.shape[0],
                 window=tcdf_cfg["window"],
                 dilations=tcdf_cfg["dilations"],
                 kernel_size=tcdf_cfg["kernel_size"],
                 hid_ch=tcdf_cfg["channels"],
                 dropout=tcdf_cfg["dropout"],
                 device=cfg.device)
    val_ratio = float(tcdf_cfg.get("val_ratio", 0.1))
    val_data = None
    if 0.0 < val_ratio < 1.0:
        T = X.shape[1]
        cut = int(T * (1 - val_ratio))
        if cut <= tcdf_cfg["window"]:
            print("[WARN] Not enough points to create validation windows; skipping validation curve")
        elif cut >= T:
            print("[WARN] Validation split produced empty validation set; skipping validation curve")
        else:
            start = max(0, cut - tcdf_cfg["window"])
            val_data = X[:, start:]

    history = model.fit(
        X,
        epochs=tcdf_cfg["epochs"],
        lr=tcdf_cfg["lr"],
        batch_size=tcdf_cfg["batch_size"],
        verbose=True,
        early_stop=tcdf_cfg.get("early_stop"),
        validation_data=val_data,
    )
    plot_loss_curves(
        history["train_loss"],
        history["val_loss"],
        os.path.join(cfg.save_dir, "tcdf_training_curve.png"),
        title="TCDF training vs validation loss",
        ylabel="Loss",
    )
    print("[INFO] Training done. Extracting attention matrix...")
    S_att = model.get_attention()
    np.save(os.path.join(cfg.save_dir, "S_att.npy"), S_att)

    # 3) Delay estimation (TCDF saliency-based)
    print("[INFO] Attention matrix extracted. Estimating lag...")
    d_hat = estimate_lags_tcdf_saliency(model, X, max_lag=tcdf_cfg["max_lag"])

    # 4) Build candidate list by tau_att
    print("[INFO] Building candidate list done. Verifying KG...")
    # tau_att = float(tcdf_cfg["tau_att"])
    edges = []
    N = X.shape[0]
    print("[INFO] Building candidate edge list by HardSoftmax...")
    for j in tqdm(range(N), desc="Target variable"):
        # Bỏ self-loop
        att_col = S_att[:, j].copy()
        att_col[j] = 0
        mask = tcdf_hard_softmax_column(att_col)
        for i in range(N):
            if i == j: continue
            if mask[i]:
                s_ij = float(S_att[i, j])
                edges.append({
                    "src": i,
                    "dst": j,
                    "lag": int(d_hat.get((i, j), 0)),
                    "s_att": s_ij
                })
    print(f"[INFO] Built candidate edge list: {len(edges)} edges")


    # 5) KG verify
    types = _infer_types_from_columns(df.columns)
    meta = {"candidates": [(e["src"], e["dst"]) for e in edges], "type": types}
    ver = KGVerifier(cfg.dataset["kg"]["schema_path"],
                     alpha=cfg.model_causal["verify"]["alpha_struct"],
                     beta=cfg.model_causal["verify"]["beta_type"],
                     delta=cfg.model_causal["verify"]["delta_rule"],
                     kappa=cfg.model_causal["verify"]["kappa_dist"])
    s_kg = ver.score(meta)

    # 6) Fuse and save TCG
    tcg = fuse_scores(edges, s_kg,
                      lambda_mix=cfg.model_causal["verify"]["lambda_mix"],
                      theta_edge=cfg.model_causal["select"]["theta_edge"])
    os.makedirs(cfg.save_dir, exist_ok=True)
    out_path = os.path.join(cfg.save_dir, "tcg.json")
    save_tcg(tcg, out_path)
    print(f"[OK] Saved TCG with {len(tcg['edges'])} edges to {out_path}")

if __name__ == "__main__":
    main()
