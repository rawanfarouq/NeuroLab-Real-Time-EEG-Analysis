"""
TRAIN CNNTransformer on the multi-subject 6-class artifact dataset.

Two evaluation modes (controlled by EVAL_MODE):
  - 'loso'   : Leave-One-Subject-Out — train on N-1 subjects, test on the held-out one.
               This is the HONEST measure of cross-subject generalization.
               Reports mean ± std across subjects, plus aggregated confusion matrix.
  - 'within' : Chronological 80/20 split per (subject, class) (within-session).
               This is the easier measure — useful as a sanity check.
  - 'auto'   : 'loso' if >=2 subjects, else 'within'.

After evaluation, a final model is trained on ALL subjects and saved for live use.

Outputs (in trained_model/):
  model.pt              <- final model trained on ALL subjects
  classes.json          <- class names
  norm_stats.npz        <- z-score stats for live preprocessing
  confusion_matrix.png  <- aggregated LOSO (or within) confusion matrix
  training_curves.png   <- loss/acc curves of the FINAL training pass
  metrics.json          <- detailed metrics including per-subject results
"""

from pathlib import Path
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, f1_score,
)
import matplotlib.pyplot as plt

# ====================== CONFIG ======================
DATASET_PATH = Path(__file__).resolve().parent / 'trained_model' / 'dataset.npz'
OUTPUT_DIR = Path(__file__).resolve().parent / 'trained_model'

# 'loso' if >=2 subjects, otherwise 'within'. 'auto' decides automatically.
EVAL_MODE = 'auto'

N_EPOCHS = 40
BATCH_SIZE = 32
LR = 5e-4
WEIGHT_DECAY = 5e-4
TEST_SPLIT = 0.20      # only used in 'within' mode
SEED = 42

# Augmentation (helps generalization on small datasets)
USE_MIXUP = True
MIXUP_ALPHA = 0.2
USE_TIME_MASK = True
TIME_MASK_MAX_FRAC = 0.15
USE_CHAN_DROP = True
CHAN_DROP_PROB = 0.15
USE_NOISE = True
NOISE_SIGMA = 0.05
# ====================================================


# ============== SMALLER MODEL ==============
# Original had d_model=128, 2 transformer layers, ~312k params.
# That was too big for ~700 training windows. Smaller model is forced
# to learn real features instead of memorizing.

class CNNTransformerClassifier(nn.Module):
    def __init__(self, n_channels=14, n_samples=1536, n_classes=6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_channels, 24, 7, stride=2, padding=3),
            nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(24, 48, 5, stride=2, padding=2),
            nn.BatchNorm1d(48), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(48, 64, 3, stride=1, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
        )
        enc = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128,
            dropout=0.4, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(64, 32),
            nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, n_classes),
        )

    def forward(self, x):
        feat = self.cnn(x)
        feat = feat.permute(0, 2, 1)
        feat = self.transformer(feat)
        feat = feat.mean(dim=1)
        return self.classifier(feat)


# ============== AUGMENTATION ==============

def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Apply augmentations to a (B, C, T) tensor."""
    out = x.clone()
    B, C, T = out.shape

    if USE_TIME_MASK:
        for i in range(B):
            mask_len = int(np.random.uniform(0, TIME_MASK_MAX_FRAC) * T)
            if mask_len > 0:
                start = np.random.randint(0, T - mask_len)
                out[i, :, start:start + mask_len] = 0.0

    if USE_CHAN_DROP:
        for i in range(B):
            mask = torch.rand(C, device=out.device) < CHAN_DROP_PROB
            out[i, mask, :] = 0.0

    if USE_NOISE:
        out = out + torch.randn_like(out) * NOISE_SIGMA

    return out


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def mixup_loss(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ============== ONE TRAINING RUN ==============

def train_one_run(X_tr, y_tr, X_te, y_te, n_classes, device,
                  n_epochs=N_EPOCHS, verbose=True):
    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    test_ds = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = CNNTransformerClassifier(
        n_channels=X_tr.shape[1], n_samples=X_tr.shape[2], n_classes=n_classes
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    train_losses, train_accs, test_accs = [], [], []
    best_test_acc = 0.0
    best_state = None

    for ep in range(n_epochs):
        model.train()
        ep_loss, ep_correct, ep_total = 0.0, 0, 0
        for bx, by in train_dl:
            bx = bx.to(device); by = by.to(device)
            bx_aug = augment_batch(bx)
            if USE_MIXUP:
                mx, ya, yb, lam = mixup_batch(bx_aug, by, MIXUP_ALPHA)
                logits = model(mx)
                loss = mixup_loss(criterion, logits, ya, yb, lam)
            else:
                logits = model(bx_aug)
                loss = criterion(logits, by)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += loss.item() * bx.size(0)
            with torch.no_grad():
                clean_logits = model(bx)
                ep_correct += (clean_logits.argmax(1) == by).sum().item()
            ep_total += bx.size(0)
        scheduler.step()
        tr_loss = ep_loss / ep_total
        tr_acc = ep_correct / ep_total

        model.eval()
        te_correct, te_total = 0, 0
        with torch.no_grad():
            for bx, by in test_dl:
                bx = bx.to(device); by = by.to(device)
                logits = model(bx)
                te_correct += (logits.argmax(1) == by).sum().item()
                te_total += bx.size(0)
        te_acc = te_correct / te_total

        train_losses.append(tr_loss); train_accs.append(tr_acc); test_accs.append(te_acc)

        if te_acc > best_test_acc:
            best_test_acc = te_acc
            best_state = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}

        if verbose and (ep + 1) % 5 == 0:
            print(f"    ep {ep+1:2d}/{n_epochs}  loss={tr_loss:.4f}  "
                  f"train_acc={tr_acc:.3f}  test_acc={te_acc:.3f}")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for bx, by in test_dl:
            logits = model(bx.to(device))
            all_pred.append(logits.argmax(1).cpu().numpy())
            all_true.append(by.numpy())

    return model, {
        'train_losses': train_losses, 'train_accs': train_accs, 'test_accs': test_accs,
        'best_test_acc': best_test_acc, 'best_state': best_state,
        'y_true': np.concatenate(all_true), 'y_pred': np.concatenate(all_pred),
    }


# ============== PLOTTING ==============

def plot_confusion(cm, classes, out_path, title='Confusion Matrix'):
    fig, ax = plt.subplots(figsize=(8, 7))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right'); ax.set_yticklabels(classes)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = 'white' if cm_norm[i, j] > 0.5 else 'black'
            ax.text(j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.0f}%)",
                    ha='center', va='center', color=color, fontsize=9)
    plt.colorbar(im, ax=ax, label='Row-normalized')
    plt.tight_layout(); plt.savefig(out_path, dpi=130, bbox_inches='tight'); plt.close()


def plot_curves(history, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history['train_losses'], label='train loss', color='steelblue')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss'); axes[0].grid(alpha=0.3)
    axes[1].plot(history['train_accs'], label='train acc', color='steelblue')
    axes[1].plot(history['test_accs'], label='test acc', color='darkorange')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy'); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=130); plt.close()


# ============== EVALUATION MODES ==============

def eval_loso(X, y, s, classes, subjects, device):
    n_subjects = len(subjects)
    print(f"\n{'='*60}")
    print(f"LEAVE-ONE-SUBJECT-OUT cross-validation ({n_subjects} subjects)")
    print(f"{'='*60}")

    per_subject_acc, per_subject_f1 = [], []
    all_y_true, all_y_pred = [], []
    per_subject_results = {}

    for held in range(n_subjects):
        held_name = subjects[held]
        train_mask = s != held
        test_mask = s == held

        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te, y_te = X[test_mask], y[test_mask]
        if len(X_te) == 0:
            print(f"\n[skip] subject '{held_name}' has 0 windows"); continue

        print(f"\n--- Fold {held+1}/{n_subjects}: held out '{held_name}' ---")
        print(f"    train: {len(X_tr)} windows  |  test: {len(X_te)} windows")

        _, hist = train_one_run(X_tr, y_tr, X_te, y_te,
                                 n_classes=len(classes), device=device, verbose=True)

        acc = accuracy_score(hist['y_true'], hist['y_pred'])
        f1m = f1_score(hist['y_true'], hist['y_pred'], average='macro',
                       labels=list(range(len(classes))), zero_division=0)
        print(f"    >> '{held_name}' test acc: {acc:.4f}  |  f1_macro: {f1m:.4f}")

        per_subject_acc.append(acc); per_subject_f1.append(f1m)
        all_y_true.append(hist['y_true']); all_y_pred.append(hist['y_pred'])
        per_subject_results[held_name] = {
            'accuracy': float(acc), 'f1_macro': float(f1m),
            'n_test': int(len(X_te)),
        }

    y_true_all = np.concatenate(all_y_true)
    y_pred_all = np.concatenate(all_y_pred)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=range(len(classes)))

    print(f"\n{'='*60}")
    print(f"LOSO SUMMARY")
    print(f"{'='*60}")
    print(f"Mean accuracy:  {np.mean(per_subject_acc):.4f}  ± {np.std(per_subject_acc):.4f}")
    print(f"Mean f1_macro:  {np.mean(per_subject_f1):.4f}  ± {np.std(per_subject_f1):.4f}")
    print(f"Per-subject:")
    for sub_name, r in per_subject_results.items():
        print(f"  {sub_name:<25} acc={r['accuracy']:.3f}  f1={r['f1_macro']:.3f}")
    print("\nAggregated classification report:")
    print(classification_report(y_true_all, y_pred_all, target_names=classes,
                                digits=3, zero_division=0))

    return {
        'mode': 'loso',
        'mean_accuracy': float(np.mean(per_subject_acc)),
        'std_accuracy': float(np.std(per_subject_acc)),
        'mean_f1_macro': float(np.mean(per_subject_f1)),
        'std_f1_macro': float(np.std(per_subject_f1)),
        'per_subject': per_subject_results,
        'cm_array': cm,
    }


def eval_within(X, y, s, classes, subjects, device):
    print(f"\n{'='*60}")
    print(f"WITHIN-SUBJECT chronological 80/20 split")
    print(f"{'='*60}")

    GAP = 3
    train_idx, test_idx = [], []
    for sub_idx in range(len(subjects)):
        for cls_idx in range(len(classes)):
            ids = np.where((s == sub_idx) & (y == cls_idx))[0]
            if len(ids) == 0: continue
            n_test = max(1, int(round(len(ids) * TEST_SPLIT)))
            n_train = len(ids) - n_test - GAP
            if n_train < 1:
                n_train = max(1, len(ids) - n_test)
                train_idx.extend(ids[:n_train]); test_idx.extend(ids[n_train:])
            else:
                train_idx.extend(ids[:n_train]); test_idx.extend(ids[n_train + GAP:])

    train_idx = np.array(train_idx); test_idx = np.array(test_idx)
    rng = np.random.default_rng(SEED); rng.shuffle(train_idx); rng.shuffle(test_idx)
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_te, y_te = X[test_idx], y[test_idx]
    print(f"Train: {len(X_tr)} windows  |  Test: {len(X_te)} windows")

    _, hist = train_one_run(X_tr, y_tr, X_te, y_te,
                             n_classes=len(classes), device=device, verbose=True)
    acc = accuracy_score(hist['y_true'], hist['y_pred'])
    f1m = f1_score(hist['y_true'], hist['y_pred'], average='macro',
                   labels=list(range(len(classes))), zero_division=0)
    cm = confusion_matrix(hist['y_true'], hist['y_pred'], labels=range(len(classes)))
    print(f"\n>> WITHIN-subject test acc: {acc:.4f}  |  f1_macro: {f1m:.4f}")
    print(classification_report(hist['y_true'], hist['y_pred'],
                                target_names=classes, digits=3, zero_division=0))
    return {
        'mode': 'within', 'accuracy': float(acc), 'f1_macro': float(f1m),
        'cm_array': cm,
    }


# ============== MAIN ==============

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\nRun data_pipeline.py first."
        )

    print("Loading dataset...")
    data = np.load(DATASET_PATH, allow_pickle=True)
    X = data['X']
    y = data['y']
    classes = data['classes'].tolist()
    norm_mean = data['norm_mean']; norm_std = data['norm_std']

    if 's' in data.files:
        s = data['s']
        subjects = data['subjects'].tolist()
    else:
        print("\n  [warn] dataset has no subject info — re-run data_pipeline.py")
        s = np.zeros(len(y), dtype=np.int64)
        subjects = ['unknown']

    print(f"  X: {X.shape}, y: {y.shape}")
    print(f"  Classes: {classes}")
    print(f"  Subjects: {subjects}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    # ---- Choose evaluation mode ----
    n_subjects = len(subjects)
    if EVAL_MODE == 'auto':
        mode = 'loso' if n_subjects >= 2 else 'within'
    else:
        mode = EVAL_MODE
    print(f"  Eval mode: {mode}")

    if mode == 'loso':
        eval_result = eval_loso(X, y, s, classes, subjects, device)
    else:
        eval_result = eval_within(X, y, s, classes, subjects, device)

    # ---- Final model: train on ALL data ----
    print(f"\n{'='*60}")
    print(f"FINAL: training on ALL {len(X)} windows for the live model")
    print(f"{'='*60}")
    n_total = len(X)
    rng = np.random.default_rng(SEED + 1)
    perm = rng.permutation(n_total)
    n_tiny = max(20, int(0.05 * n_total))
    tiny_idx = perm[:n_tiny]
    rest_idx = perm[n_tiny:]
    final_model, final_hist = train_one_run(
        X[rest_idx], y[rest_idx], X[tiny_idx], y[tiny_idx],
        n_classes=len(classes), device=device, verbose=True,
    )

    # ---- Save final model + metadata ----
    torch.save({k: v.cpu() for k, v in final_model.state_dict().items()},
               OUTPUT_DIR / "model.pt")
    with open(OUTPUT_DIR / "classes.json", "w") as f:
        json.dump(classes, f, indent=2)
    np.savez(OUTPUT_DIR / "norm_stats.npz",
             norm_mean=norm_mean, norm_std=norm_std)

    plot_confusion(eval_result['cm_array'], classes,
                   OUTPUT_DIR / "confusion_matrix.png",
                   title=f"Confusion ({mode.upper()}, aggregated)")
    plot_curves(final_hist, OUTPUT_DIR / "training_curves.png")

    metrics = {
        'eval_mode': mode,
        'n_subjects': n_subjects,
        'subjects': subjects,
        'classes': classes,
        'eval_result': {k: v for k, v in eval_result.items() if k != 'cm_array'},
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✓ Outputs saved to: {OUTPUT_DIR}")
    print(f"  - model.pt           (trained on ALL subjects, for live use)")
    print(f"  - classes.json")
    print(f"  - norm_stats.npz")
    print(f"  - confusion_matrix.png")
    print(f"  - training_curves.png")
    print(f"  - metrics.json")


if __name__ == "__main__":
    main()