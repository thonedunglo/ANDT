import argparse, os, json
from typing import List, Optional
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler

from src.tcdfkg.data.preprocessing import (
    load_timeseries_any,
    resample_df,
    align_columns,
    impute_df,
)

def _infer_paths_from_cfg(cfg_path: str):
    try:
        import yaml
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}
    data_dir = cfg.get("data_dir", "./data")
    raw_dir = cfg.get("raw_dir", os.path.join(data_dir, "raw"))
    processed_dir = cfg.get("processed_dir", os.path.join(data_dir, "processed"))
    kg_dir = cfg.get("kg", {}).get("dir", os.path.join(data_dir, "kg"))

    freq = (cfg.get("time") or {}).get("freq", None)
    split = cfg.get("split") or {}
    val_ratio = float(split.get("val_ratio", 0.1))

    raw_train = cfg.get("raw_train", os.path.join(raw_dir, "train.csv"))
    raw_test = cfg.get("raw_test", os.path.join(raw_dir, "test.csv"))

    return {
        "data_dir": data_dir,
        "raw_dir": raw_dir,
        "processed_dir": processed_dir,
        "kg_dir": kg_dir,
        "freq": freq,
        "val_ratio": val_ratio,
        "raw_train": raw_train,
        "raw_test": raw_test,
    }

def _save_npy(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, df.to_numpy())
    print(f"[prepare] saved {path} shape={df.shape}")

def _save_numpy_matrix(df_feats: pd.DataFrame, npy_path: str, transpose_to_NT: bool = True):
    """
    Lưu ma trận đặc trưng df_feats (T x N) thành .npy float32.
    - Nếu transpose_to_NT=True: lưu (N, T) liên tục theo C order (phù hợp TCDF).
    - Nếu False: lưu như (T, N).
    """
    os.makedirs(os.path.dirname(npy_path), exist_ok=True)
    X = df_feats.to_numpy(dtype=np.float32, copy=False)  # (T, N)
    if transpose_to_NT:
        X = np.ascontiguousarray(X.T)  # (N, T), contiguous
    else:
        X = np.ascontiguousarray(X)    # (T, N), contiguous
    np.save(npy_path, X)
    print(f"[prepare] saved {npy_path} shape={X.shape} dtype={X.dtype}")

def _default_npy_path(parquet_path: str, suffix: str):
    base, _ = os.path.splitext(parquet_path)
    return f"{base}{suffix}.npy"

def main():
    ap = argparse.ArgumentParser(description="Prepare MTS data từ 2 file train/test: resample/align/impute/scale")
    ap.add_argument("--dataset_yaml", default="configs/dataset.yaml")
    ap.add_argument("--train_input", default="", help="file/dir dữ liệu thô train; trống -> dùng cfg")
    ap.add_argument("--test_input", default="", help="file/dir dữ liệu thô test; trống -> dùng cfg")
    ap.add_argument("--freq", default="", help="vd 1min, 10S; trống -> dùng dataset.yaml (time.freq)")
    ap.add_argument("--val_ratio", type=float, default=-1, help="override; <0 -> dùng cfg")
    ap.add_argument("--impute", default="ffill_bfill",
                    choices=["ffill","bfill","ffill_bfill","mean"],
                    help="cách bù khuyết (không đụng tới giá trị ngoại lai)")
    ap.add_argument("--test_label_col", default="label", help="tên cột label trong file test")
    ap.add_argument("--save_train", default="data/processed/train.npy")
    ap.add_argument("--save_val",   default="data/processed/val.npy")
    ap.add_argument("--save_test",  default="data/processed/test.npy")
    ap.add_argument("--save_test_label", default="", help="file .npy lưu nhãn của test")
    ap.add_argument('--save_numpy', action='store_true', help='Save output as numpy arrays')
    ap.add_argument("--train_npy", default="", help="lưu ma trận train (N,T) khi --save_numpy")
    ap.add_argument("--val_npy", default="", help="lưu ma trận val (N,T) khi --save_numpy")
    ap.add_argument("--test_npy", default="", help="lưu ma trận test (N,T) khi --save_numpy")
    ap.add_argument("--test_label_npy", default="", help="lưu nhãn test khi --save_numpy")
    args = ap.parse_args()

    if not args.save_test_label:
        args.save_test_label = _default_npy_path(args.save_test, "_label")

    cfg = _infer_paths_from_cfg(args.dataset_yaml)
    train_input = args.train_input or cfg["raw_train"]
    test_input = args.test_input or cfg["raw_test"]
    freq = args.freq or cfg["freq"]
    val_ratio = cfg["val_ratio"] if args.val_ratio < 0 else args.val_ratio

    # 1) Load thô
    df_train = load_timeseries_any(train_input)
    print(f"[prepare] loaded train df shape={df_train.shape} from {train_input}")
    df_test = load_timeseries_any(test_input)
    print(f"[prepare] loaded test df shape={df_test.shape} from {test_input}")

    # 2) Resample & align (không đụng giá trị ngoại lai)
    if freq:
        if isinstance(df_train.index, pd.DatetimeIndex):
            df_train = resample_df(df_train, rule=freq, how="mean")
        else:
            print("[prepare] skip train resample (no timestamp)")
        if isinstance(df_test.index, pd.DatetimeIndex):
            df_test = resample_df(df_test, rule=freq, how="mean")
        else:
            print("[prepare] skip test resample (no timestamp)")
        print(f"[prepare] resampled to freq={freq}")
    df_train = align_columns(df_train)
    df_test = align_columns(df_test)

    # 3) Impute missing
    df_train = impute_df(df_train, method=args.impute)
    df_test = impute_df(df_test, method=args.impute)

    # 4) Tách label khỏi test nếu có; đồng thời loại khỏi train nếu tồn tại
    label_col = args.test_label_col
    label_series = None
    label_map = None
    if label_col in df_test.columns:
        label_series = df_test.pop(label_col)
    if label_col in df_train.columns:
        df_train = df_train.drop(columns=[label_col])

    # 5) Đảm bảo test có cùng cột với train
    df_test = df_test.reindex(columns=df_train.columns)
    df_test = impute_df(df_test, method=args.impute)

    # 6) Chuẩn hoá bằng StandardScaler (fit trên train)
    scaler = StandardScaler()
    scaler.fit(df_train)
    df_train = pd.DataFrame(scaler.transform(df_train), index=df_train.index, columns=df_train.columns)
    df_test_feats = pd.DataFrame(scaler.transform(df_test), index=df_test.index, columns=df_test.columns)

    # 7) Encode label nếu cần
    if label_series is not None:
        if label_series.dtype == object or pd.api.types.is_string_dtype(label_series):
            # Map nhãn xuất hiện nhiều nhất -> 0, các nhãn khác -> 1
            counts = label_series.value_counts()
            majority_label = counts.idxmax()
            label_map = {lbl: (0 if lbl == majority_label else 1) for lbl in counts.index}
            label_series = label_series.map(label_map).astype(int)
    df_test = df_test_feats

    # 8) Split train/val theo thời gian
    n = len(df_train)
    n_val = int(round(n * val_ratio))
    n_train = n - n_val
    if min(n_train, n_val) <= 0:
        raise ValueError(f"Split too small: train={n_train}, val={n_val}")

    df_train_split = df_train.iloc[:n_train].copy()
    df_val = df_train.iloc[n_train:].copy()

    # 9) Save
    _save_npy(df_train_split, args.save_train)
    _save_npy(df_val,   args.save_val)
    _save_npy(df_test,  args.save_test)
    if label_series is not None:
        y = label_series.to_numpy()
        os.makedirs(os.path.dirname(args.save_test_label), exist_ok=True)
        np.save(args.save_test_label, y)
        print(f"[prepare] saved {args.save_test_label} shape={y.shape}")

    # 9b) (MỚI) Save NumPy nếu yêu cầu
    if args.save_numpy:
        # Suy ra path nếu chưa truyền
        train_npy = args.train_npy or _default_npy_path(args.save_train, "")
        val_npy   = args.val_npy   or _default_npy_path(args.save_val,   "")
        test_npy  = args.test_npy  or _default_npy_path(args.save_test,  "_feats")
        test_lbl_npy = args.test_label_npy or args.save_test_label

        # Lưu feature matrices (float32, (N,T))
        _save_numpy_matrix(df_train_split, train_npy, transpose_to_NT=True)
        _save_numpy_matrix(df_val,         val_npy,   transpose_to_NT=True)
        _save_numpy_matrix(df_test,        test_npy,  transpose_to_NT=True)

        if label_series is not None:
            os.makedirs(os.path.dirname(test_lbl_npy), exist_ok=True)
            np.save(test_lbl_npy, np.ascontiguousarray(label_series.to_numpy()))
            print(f"[prepare] saved {test_lbl_npy} shape={label_series.shape} dtype={label_series.dtype}")

        # Lưu tên cột cho downstream (KG/TCDF)
        cols_path = os.path.join(os.path.dirname(args.save_train), "columns.json")
        with open(cols_path, "w", encoding="utf-8") as f:
            json.dump(list(df_train.columns), f, ensure_ascii=False, indent=2)
        print(f"[prepare] saved {cols_path}")

    # 10) Meta
    meta = {
        "freq": freq,
        "columns": list(df_train.columns),
        "shape": {"train": df_train_split.shape, "val": df_val.shape, "test": df_test.shape},
        "split": {"train": n_train, "val": n_val},
        "impute": args.impute,
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "outlier_clip": False,
    }
    if label_series is not None and label_map is not None:
        meta["label_col"] = label_col
        meta["label_encoding"] = label_map

    with open(os.path.join(os.path.dirname(args.save_train), "prepare_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2,
                  default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
    print("[prepare] done (no outlier clipping).")

if __name__ == "__main__":
    main()
