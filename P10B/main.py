import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from nn_scratch import MLP, bce_loss, gradient_check

# Parameter sesuai lembar parameter NIM + ketentuan P10B
CSV_PATH = "data/transaksi_fraud.csv"
OUT_DIR = Path("hasil")
SEED = 42
HIDDEN = [16, 16]
LR = 0.08
BETA = 0.8
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10


def load_data(csv_path):
    df = pd.read_csv(csv_path)
    cat_cols = ["merchant_category", "channel"]

    # Split stratified 70/15/15 sebelum transformasi statistik apa pun
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["is_fraud"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["is_fraud"], random_state=SEED
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    y_train = train_df["is_fraud"].to_numpy(float).reshape(-1, 1)
    y_val = val_df["is_fraud"].to_numpy(float).reshape(-1, 1)
    y_test = test_df["is_fraud"].to_numpy(float).reshape(-1, 1)

    parts = []
    for part in (train_df, val_df, test_df):
        X = part.drop(columns=["transaction_id", "is_fraud"]).copy()
        X["amount_idr"] = np.log1p(X["amount_idr"])
        parts.append(X)

    # One-hot kategori mengikuti kolom yang muncul di data latih
    X_tr = pd.get_dummies(parts[0], columns=cat_cols, dtype=float)
    cols = list(X_tr.columns)
    X_va = pd.get_dummies(parts[1], columns=cat_cols, dtype=float).reindex(
        columns=cols, fill_value=0.0
    )
    X_te = pd.get_dummies(parts[2], columns=cat_cols, dtype=float).reindex(
        columns=cols, fill_value=0.0
    )

    # Standardisasi di-fit HANYA di data latih
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_tr)
    X_val = scaler.transform(X_va)
    X_test = scaler.transform(X_te)
    return X_train, y_train, X_val, y_val, X_test, y_test, test_df


def best_f1_threshold(y, p):
    y_bin = y.ravel() == 1
    p_flat = p.ravel()
    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 181):
        f1 = f1_score(y_bin, p_flat >= thr, zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1 = float(round(thr, 4)), float(f1)
    return best_thr, best_f1


def train_model(X_train, y_train, X_val, y_val, beta):
    # Class weight seimbang dihitung hanya dari data latih
    n = len(y_train)
    n1 = float(np.sum(y_train == 1))
    n0 = n - n1
    w0, w1 = n / (2.0 * n0), n / (2.0 * n1)
    sw_tr = np.where(y_train == 1, w1, w0)
    sw_va = np.where(y_val == 1, w1, w0)

    net = MLP([X_train.shape[1], *HIDDEN, 1], seed=SEED)
    rng = np.random.default_rng(SEED)  # Urutan batch identik antar eksperimen beta

    train_hist, val_hist = [], []
    best_loss, best_ep, wait = float("inf"), 0, 0
    best_params = net.get_params()

    for ep in range(1, MAX_EPOCHS + 1):
        perm = rng.permutation(n)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            _, cache = net.forward(X_train[idx])
            dW, db = net.backward(y_train[idx], cache, sw_tr[idx])
            net.step(dW, db, lr=LR, beta=beta)

        tr_loss = bce_loss(y_train, net.forward(X_train)[0], sw_tr)
        va_loss = bce_loss(y_val, net.forward(X_val)[0], sw_va)
        train_hist.append(round(tr_loss, 6))
        val_hist.append(round(va_loss, 6))

        if va_loss < best_loss:
            best_loss, best_ep, wait = va_loss, ep, 0
            best_params = net.get_params()
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Pulihkan bobot terbaik lalu pilih threshold di data validasi saja
    net.set_params(best_params)
    thr, val_f1 = best_f1_threshold(y_val, net.forward(X_val)[0])
    return net, thr, val_f1, best_ep, (w0, w1), train_hist, val_hist


def evaluate(net, X_test, y_test, thr):
    y_true = y_test.ravel().astype(int)
    y_prob = net.forward(X_test)[0].ravel()
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "threshold_val": thr,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }
    return metrics, y_prob, y_pred


def save_plots(tr_m, va_m, ep_m, va_0, f1_m, f1_0):
    OUT_DIR.mkdir(exist_ok=True)

    # 1. Grafik loss latih vs validasi (model utama beta=0.8)
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(range(1, len(tr_m) + 1), tr_m, label="Train Loss")
    plt.plot(range(1, len(va_m) + 1), va_m, label="Val Loss")
    plt.axvline(ep_m, color="red", linestyle="--", label=f"Best Epoch ({ep_m})")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted BCE Loss")
    plt.title(f"Loss Latih vs Validasi (beta={BETA}, lr={LR})")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "loss_latih_validasi.png", dpi=150)
    plt.close()

    # 2. Perbandingan momentum (beta=0.8 vs beta=0.0): kurva loss & F1 uji
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax[0].plot(range(1, len(va_m) + 1), va_m, label=f"beta = {BETA}")
    ax[0].plot(range(1, len(va_0) + 1), va_0, "--", label="beta = 0.0")
    ax[0].set_title("Loss Validasi")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Weighted BCE")
    ax[0].grid(alpha=0.3)
    ax[0].legend()

    bars = ax[1].bar([f"beta = {BETA}", "beta = 0.0"], [f1_m, f1_0], color=["#1f77b4", "#ff7f0e"])
    ax[1].bar_label(bars, fmt="%.4f", padding=3)
    ax[1].set_ylim(0, 1.08)
    ax[1].set_title("Perbandingan F1 Data Uji")
    ax[1].set_ylabel("F1-score")
    ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "perbandingan_momentum.png", dpi=150)
    plt.close(fig)


def main():
    rel_err = gradient_check()
    print(f"Grad check lolos: rel_error = {rel_err:.3e} (< 1e-5)")

    X_tr, y_tr, X_va, y_va, X_te, y_te, test_df = load_data(CSV_PATH)
    print(f"Arsitektur: [{X_tr.shape[1]}, {HIDDEN[0]}, {HIDDEN[1]}, 1]")

    net_m, thr_m, vf1_m, ep_m, (w0, w1), tr_m, va_m = train_model(X_tr, y_tr, X_va, y_va, beta=BETA)
    net_0, thr_0, vf1_0, ep_0, _, tr_0, va_0 = train_model(X_tr, y_tr, X_va, y_va, beta=0.0)

    # Data uji hanya dipakai sekali di akhir
    met_m, prob_m, pred_m = evaluate(net_m, X_te, y_te, thr_m)
    met_0, _, _ = evaluate(net_0, X_te, y_te, thr_0)

    save_plots(tr_m, va_m, ep_m, va_0, met_m["f1"], met_0["f1"])

    # Ambil 5 contoh transaksi false negative (skor fraud terendah) untuk analisis README
    fn_df = test_df.copy()
    fn_df["prob_fraud"] = np.round(prob_m, 4)
    fn_df["pred_label"] = pred_m
    fn_rows = (
        fn_df[(fn_df["is_fraud"] == 1) & (fn_df["pred_label"] == 0)]
        .sort_values("prob_fraud")
        .head(5)
        .to_dict(orient="records")
    )

    hasil = {
        "config": {
            "layer_sizes": [int(X_tr.shape[1]), *HIDDEN, 1],
            "hidden_activation": "tanh",
            "output_activation": "sigmoid",
            "lr": LR,
            "beta": BETA,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "seed": SEED,
        },
        "gradcheck_rel_error": round(rel_err, 12),
        "class_weights": {"w0_sah": round(w0, 4), "w1_fraud": round(w1, 4)},
        "momentum_beta_0_8": {
            "best_epoch": ep_m,
            "epochs_run": len(tr_m),
            "val_f1": round(vf1_m, 4),
            **met_m,
            "train_loss": tr_m,
            "val_loss": va_m,
        },
        "tanpa_momentum_beta_0": {
            "best_epoch": ep_0,
            "epochs_run": len(tr_0),
            "val_f1": round(vf1_0, 4),
            **met_0,
            "train_loss": tr_0,
            "val_loss": va_0,
        },
        "contoh_false_negative": fn_rows,
    }

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "metrik.json", "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2)

    print(f"Class weights: w0={w0:.4f}, w1={w1:.4f}")
    print(f"beta={BETA} (best epoch {ep_m}/{len(tr_m)}): {met_m}")
    print(f"beta=0.0 (best epoch {ep_0}/{len(tr_0)}): {met_0}")
    print(f"5 contoh False Negative (dari total {met_m['confusion_matrix']['fn']}):")
    for r in fn_rows:
        print(f"  {r['transaction_id']} | prob={r['prob_fraud']:.4f} | Rp {r['amount_idr']:,.0f} | {r['merchant_category']} | {r['channel']}")


if __name__ == "__main__":
    main()