import os
import gc
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from torch.utils.data.sampler import RandomSampler
from torch.amp import autocast, GradScaler
import torchvision.models as tvm
import albumentations as Albu
import optuna
from optuna.samplers import TPESampler
from warmup_scheduler import GradualWarmupScheduler
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, f1_score,
    classification_report, confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from IPython.display import display
import sys
sys.path.append('../..')
from utils.dataset import PandasOverlapDataset

# --- Stain / color-space augmentation ---------------------------------------
# We support several color-space reparametrizations of the same idea used by
# the original HED (Ruifrok & Johnston) stain-deconvolution augmentation:
# convert RGB -> some other color space, jitter each channel with a small
# multiplicative + additive perturbation, convert back to RGB. Which color
# space works best for H&E histopathology is an empirical question, so we let
# Optuna search over it instead of hard-coding HED.
from skimage.color import (
    rgb2hed, hed2rgb,
    rgb2hsv, hsv2rgb,
    rgb2lab, lab2rgb,
    rgb2ycbcr, ycbcr2rgb,
    rgb2xyz, xyz2rgb,
)
import cv2  # used for CLAHE on the LAB L-channel ('lab_clahe' color space)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% [markdown]
# ## Fixed Configuration

# %%
SEED           = 42
NUM_WORKERS    = 4
OUTPUT_CLASSES = 5       # ordinal thresholds for ISUP 0-5
WARMUP_EPOCHS  = 1
WARMUP_FACTOR  = 2
USE_AMP        = True    # mixed precision (fp16) — major VRAM saver
VAL_FOLD       = 3       # held-out fold used for HPO + final evaluation
ENTROPY_DROP_FRAC = 0.20 # fraction of noisiest images removed

# --- Color-space augmentation: default/fallback values -----------------------
DEFAULT_COLOR_SPACE = 'hed'
DEFAULT_AUG_SIGMA   = 0.05   # multiplicative jitter range per channel (1 ± sigma)
DEFAULT_AUG_BIAS    = 0.02   # additive jitter, as a *fraction* of each channel's dynamic range
# Applied to every train/val/test image (no longer skipped 50% of the time).
DEFAULT_AUG_P       = 1.0    # probability of applying the perturbation per image

# Candidate color spaces Optuna is allowed to pick between.
# 'none'      = no stain/color-space augmentation at all (acts as a control arm).
# 'lab_clahe' = LAB space, but with CLAHE (adaptive histogram equalization)
#               applied to the L (lightness) channel before the usual
#               multiplicative/additive jitter — boosts local contrast in the
#               tissue instead of only doing a global linear perturbation.
COLOR_SPACES = ['hed', 'hsv', 'lab', 'lab_clahe', 'xyz', 'ycbcr', 'none']

# --- CLAHE settings (only used by the 'lab_clahe' color space) --------------
CLAHE_CLIP_LIMIT      = 2.0
CLAHE_TILE_GRID_SIZE  = (8, 8)

# --- Optuna / training budget --------------------------------------------
# Only `color_space` is searched by Optuna now — everything else below is
# held fixed at the previously-found values, so the study becomes a clean
# "which color space is best?" comparison rather than a full HPO sweep.
N_EPOCHS_TRIAL = 6       # epochs per color-space trial (short proxy)
N_EPOCHS_FULL  = 40      # epochs for the final training of each backbone
PATIENCE       = 8       # early-stopping patience (full run)
EFFECTIVE_BATCH_SIZE = 8

# Which EfficientNet variants to sweep (the full b0-b7 family by default).
MODELS_TO_RUN  = ['b1']

# All hyperparameters except `color_space` are fixed to these values
# (previously found via the original full Optuna HPO sweep). Optuna is only
# used to compare `color_space` options against this fixed configuration.
FIXED_PARAMS = {
    "use_ordinal_loss": True,
    "lr": 0.00010869797004677294,
    "dropout_rate": 0.10528859252483509,
    "focal_gamma": 3.0235490879690055,
    "focal_alpha": 0.1126045253361395,
    "unfreeze_blocks": 5,
    "weight_decay": 0.0009483004018338738,
    "batch_size": 4,
    "ordinal_weight": 0.07329726162959471,
    "aug_sigma": DEFAULT_AUG_SIGMA,
    "aug_bias": DEFAULT_AUG_BIAS,
    "aug_p": DEFAULT_AUG_P,
}

REPO_DIR   = '../..'                                   # pos-propose/family -> repo root
DATA_DIR   = os.path.join(REPO_DIR, 'data')
IMAGES_DIR = os.path.join(f"{REPO_DIR}/..", 'overlap')


LOG_DIR    = 'logs'
MODEL_DIR  = 'models'
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

print(f'Device: {device}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')

# %% [markdown]
# ## VRAM Utility Helpers

# %%
def free_vram(*objs):
    """Aggressive cleanup: delete refs, run gc, empty CUDA cache."""
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def vram_report(tag=''):
    if not torch.cuda.is_available():
        return
    alloc    = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    peak     = torch.cuda.max_memory_allocated() / 1e9
    print(f'  [VRAM {tag}] allocated={alloc:.2f}GB reserved={reserved:.2f}GB peak={peak:.2f}GB')

# %% [markdown]
# ## Loss Function — Ordinal Focal Loss
#
# `ordinal_weight` and `focal_weight` are a convex combination that always sums to 1 (`focal_weight = 1 - ordinal_weight`, computed internally — never set independently). `use_ordinal` (wired from Optuna's `use_ordinal_loss`) forces `ordinal_weight=0` (pure focal loss), so the search can compare **focal-only** vs **focal + ordinal**.

# %%
class OrdinalFocalLoss(nn.Module):
    """Focal BCE over ordinal thresholds + an optional soft penalty on the
    expected-class distance (the "ordinal" term).

    The two terms are a convex combination that always sums to 1:
        total_loss = (1 - ordinal_weight) * focal_loss + ordinal_weight * ordinal_loss

    Only `ordinal_weight` is a free parameter — `focal_weight` is always
    `1 - ordinal_weight`, so it can never be set independently and the two
    can never sum to anything other than 1.

    Setting `use_ordinal=False` forces `ordinal_weight` to 0 (i.e. `focal_weight=1`),
    which reduces this to a pure focal loss — lets Optuna compare "focal only"
    vs "focal + ordinal" cleanly.
    """

    def __init__(self, alpha=0.25, gamma=2.0, ordinal_weight=0.2,
                 use_ordinal=True, reduction='mean'):
        super().__init__()
        if not 0.0 <= ordinal_weight <= 1.0:
            raise ValueError(f'ordinal_weight must be in [0, 1], got {ordinal_weight}')

        self.alpha = alpha
        self.gamma = gamma
        self.use_ordinal = use_ordinal
        # hard-zero the ordinal term when disabled, regardless of what was passed in
        self.ordinal_weight = ordinal_weight if use_ordinal else 0.0
        self.focal_weight   = 1.0 - self.ordinal_weight   # always sums to 1 with ordinal_weight
        self.reduction = reduction

    def forward(self, logits, targets):
        # numerical stability under AMP
        logits  = logits.float()
        targets = targets.float()

        probs = torch.sigmoid(logits)
        bce   = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')

        # focal term
        p_t  = probs * targets + (1 - probs) * (1 - targets)
        loss = self.alpha * ((1 - p_t) ** self.gamma) * bce

        if self.reduction == 'mean':
            focal_loss = loss.mean()
        elif self.reduction == 'sum':
            focal_loss = loss.sum()
        else:
            focal_loss = loss

        total = self.focal_weight * focal_loss

        if self.ordinal_weight != 0.0:
            # ordinal penalty on the (soft) predicted class index
            expected_class = probs.sum(dim=1)
            target_class   = targets.sum(dim=1)
            max_class      = logits.shape[1]
            ordinal_loss   = ((expected_class - target_class) ** 2).mean() / (max_class ** 2)
            total = total + self.ordinal_weight * ordinal_loss

        return total


def decode_ordinal_predictions(logits):
    """sigmoid -> threshold @ 0.5 -> sum  ==>  ISUP grade 0..5."""
    return (torch.sigmoid(logits.float()) > 0.5).sum(dim=1)


# %% [markdown]
# ## EfficientNet Wrapper + Backbone Registry (b0–b7)

# %%
EFFICIENTNET_REGISTRY = {
    'b1': (tvm.efficientnet_b1, tvm.EfficientNet_B1_Weights.DEFAULT)
}


class EfficientNetApi(nn.Module):
    """
    Generic torchvision EfficientNet (b0-b7) wrapper.

    Freezes the whole backbone, then unfreezes the last `unfreeze_blocks` feature
    blocks. The classifier is replaced by an ordinal-regression head.
    """
    def __init__(self, model, output_dimensions, dropout_rate=0.4, unfreeze_blocks=2):
        super().__init__()
        self.model = model

        for p in self.model.parameters():
            p.requires_grad = False

        if unfreeze_blocks > 0:
            for block in self.model.features[-unfreeze_blocks:]:
                for p in block.parameters():
                    p.requires_grad = True

        if isinstance(self.model.classifier, nn.Sequential):
            in_features = self.model.classifier[-1].in_features
        else:
            in_features = self.model.classifier.in_features
        self.model.classifier = nn.Identity()

        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, output_dimensions),
        )

    def extract(self, x):
        x = self.model(x)
        if x.ndim == 4:                 # safety for any non-pooled output
            x = x.mean(dim=[2, 3])
        return x

    def forward(self, x):
        return self.head(self.extract(x))


def build_model(name, dropout_rate, unfreeze_blocks):
    ctor, weights = EFFICIENTNET_REGISTRY[name]
    backbone = ctor(weights=weights)
    return EfficientNetApi(backbone, OUTPUT_CLASSES, dropout_rate, unfreeze_blocks).to(device)

# %% [markdown]
# ## Data Loading with Entropy-based Noise Cleaning

# %%
df_all = pd.read_csv(os.path.join(DATA_DIR, 'train_5fold.csv'))
df_all.columns = df_all.columns.str.strip()
print(f'Total records: {len(df_all)}')

# --- Noise cleaning: drop the noisiest images by difficulty score ---
df_entropy = pd.read_csv(os.path.join(DATA_DIR, 'entropy.csv'))
df_entropy = df_entropy.sort_values('difficulty_score', ascending=False)
n_remove   = int(len(df_entropy) * ENTROPY_DROP_FRAC)
noisy_ids  = set(df_entropy.head(n_remove)['image_id'])
df_all     = df_all[~df_all['image_id'].isin(noisy_ids)].reset_index(drop=True)
print(f'After entropy filter (removed {n_remove} noisiest): {len(df_all)}')


def drop_missing(df):
    exists = df['image_id'].apply(lambda x: os.path.isdir(os.path.join(IMAGES_DIR, str(x))))
    return df[exists].reset_index(drop=True)


df_train = drop_missing(df_all[df_all['fold'] != VAL_FOLD].reset_index(drop=True))
df_val   = drop_missing(df_all[df_all['fold'] == VAL_FOLD].reset_index(drop=True))

print(f'Train: {len(df_train)}   Val: {len(df_val)}')
print('Val class distribution:')
print(df_val['isup_grade'].value_counts().sort_index())

# %% [markdown]
# ## Augmentation — searchable color space
#
# `ColorSpaceAugmentation` generalizes the original HED-only stain augmentation
# to any of several color spaces. For a chosen `color_space`, it converts
# RGB -> that space, jitters each of the 3 channels with a small independent
# multiplicative + additive perturbation, then converts back to RGB:
#
#     transformed[c] = raw[c] * alpha_c + beta_c
#     alpha_c ~ Uniform(1 - sigma, 1 + sigma)
#     beta_c  ~ Uniform(-bias, +bias) * channel_range[c]
#
# `channel_range` rescales the additive jitter so that `bias` means roughly
# "the same fraction of the channel's dynamic range" regardless of which
# color space is in use (HED optical-density units, HSV in [0,1], LAB with
# L in [0,100]/a,b roughly in [-128,127], YCbCr in ~[0,255]).
#
# `color_space='none'` disables this augmentation entirely and acts as a
# control arm in the Optuna search (plain geometric/brightness augmentation
# only).
#
# `p=1.0` (via `DEFAULT_AUG_P` / `FIXED_PARAMS['aug_p']`) means the
# perturbation is now applied to **every** image — train, val, and test —
# instead of being skipped ~50% of the time. Note that this is still a
# *random* perturbation per call (new `alpha`/`beta` each time), so it's
# "always applied" but not deterministic between passes over val/test.

# %%
COLOR_SPACE_CONVERTERS = {
    'hed':   (rgb2hed,   hed2rgb,   np.array([1.0, 1.0, 1.0], dtype=np.float32)),
    'hsv':   (rgb2hsv,   hsv2rgb,   np.array([1.0, 1.0, 1.0], dtype=np.float32)),
    'lab':   (rgb2lab,   lab2rgb,   np.array([100.0, 255.0, 255.0], dtype=np.float32)),
    'ycbcr': (rgb2ycbcr, ycbcr2rgb, np.array([255.0, 255.0, 255.0], dtype=np.float32)),
    'xyz':   (rgb2xyz,   xyz2rgb,   np.array([1.0, 1.0, 1.0], dtype=np.float32)),
}
LAB_CLAHE_CHANNEL_RANGE = np.array([100.0, 255.0, 255.0], dtype=np.float32)


def _apply_clahe_to_l_channel(lab_img):
    """Apply CLAHE to the L (lightness) channel of a float LAB image (L in [0, 100])."""
    lab_img = lab_img.copy()
    L = lab_img[..., 0]
    L_uint8  = np.clip(L / 100.0 * 255.0, 0, 255).astype(np.uint8)
    clahe    = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    L_uint8  = clahe.apply(L_uint8)
    lab_img[..., 0] = L_uint8.astype(np.float32) / 255.0 * 100.0
    return lab_img


class ColorSpaceAugmentation(Albu.ImageOnlyTransform):
    """Randomly perturb an H&E image in a chosen color space (see module docstring above)."""

    def __init__(self, color_space=DEFAULT_COLOR_SPACE, sigma=DEFAULT_AUG_SIGMA,
                 bias=DEFAULT_AUG_BIAS, p=DEFAULT_AUG_P):
        super().__init__(p=p)
        valid_special = ('none', 'lab_clahe')
        if color_space not in COLOR_SPACE_CONVERTERS and color_space not in valid_special:
            raise ValueError(f'Unknown color_space {color_space!r}')
        self.color_space = color_space
        self.sigma = sigma
        self.bias = bias

    def apply(self, img, **params):
        if self.color_space == 'none':
            return img

        # img: HxWx3 uint8 RGB
        img_f = img.astype(np.float32) / 255.0

        if self.color_space == 'lab_clahe':
            transformed   = rgb2lab(img_f)
            transformed   = _apply_clahe_to_l_channel(transformed)
            channel_range = LAB_CLAHE_CHANNEL_RANGE
            to_rgb        = lab2rgb
        else:
            to_space, to_rgb, channel_range = COLOR_SPACE_CONVERTERS[self.color_space]
            transformed = to_space(img_f)

        alpha = np.random.uniform(1 - self.sigma, 1 + self.sigma, size=3).astype(np.float32)
        beta  = (np.random.uniform(-self.bias, self.bias, size=3).astype(np.float32) * channel_range)
        transformed = transformed * alpha + beta

        rgb = to_rgb(transformed)
        rgb = np.clip(rgb, 0.0, 1.0)
        return (rgb * 255.0).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ('color_space', 'sigma', 'bias')


def make_transforms(color_space=DEFAULT_COLOR_SPACE, sigma=DEFAULT_AUG_SIGMA,
                     bias=DEFAULT_AUG_BIAS, p=DEFAULT_AUG_P):
    """Build (train_transforms, val_transforms) for a given color-space augmentation config.

    `p` is applied identically to train AND val/test transforms, so with the
    default `p=1.0` every image in every split goes through the perturbation
    (subject only to `color_space='none'`, which is always a no-op).
    """
    train_tf = Albu.Compose([
        Albu.Transpose(p=0.5),
        Albu.VerticalFlip(p=0.5),
        Albu.HorizontalFlip(p=0.5),
        ColorSpaceAugmentation(color_space=color_space, sigma=sigma, bias=bias, p=p),
        Albu.RandomBrightnessContrast(p=0.3),
        Albu.HueSaturationValue(p=0.2),
    ])

    val_tf = Albu.Compose([
        ColorSpaceAugmentation(color_space=color_space, sigma=sigma, bias=bias, p=p),
    ])

    return train_tf, val_tf


# module-level defaults; reassigned once we know each model's best color-space config
train_transforms, val_transforms = make_transforms()

# %% [markdown]
# ## Data Loaders + Train/Val Epoch Helpers (AMP-enabled)

# %%
def make_loaders(batch_size, train_tf=None, val_tf=None):
    train_tf = train_tf if train_tf is not None else train_transforms
    val_tf   = val_tf if val_tf is not None else val_transforms

    train_ds = PandasOverlapDataset(IMAGES_DIR, df_train, transforms=train_tf, overlap=0)
    val_ds   = PandasOverlapDataset(IMAGES_DIR, df_val,   transforms=val_tf, overlap=0)

    common = dict(
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=RandomSampler(train_ds), **common)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader


def run_epoch_train(
    model,
    loader,
    optimizer,
    loss_fn,
    device,
    scaler,
    accum_steps=1,
):
    model.train()
    losses = []

    optimizer.zero_grad(set_to_none=True)

    for step, (imgs, targets, _) in enumerate(
        tqdm(loader, desc="Train", leave=False)
    ):
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with autocast(
            device_type="cuda",
            enabled=USE_AMP,
            dtype=torch.float16,
        ):
            logits = model(imgs)
            loss = loss_fn(logits, targets)

        # divide a loss para manter o gradiente equivalente
        loss = loss / accum_steps

        scaler.scale(loss).backward()

        # Atualiza apenas quando atingir o batch efetivo
        if ((step + 1) % accum_steps == 0) or ((step + 1) == len(loader)):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        losses.append(loss.item() * accum_steps)


    return float(np.mean(losses))


def run_epoch_val(model, loader, loss_fn, device):
    model.eval()
    losses, preds, gts = [], [], []
    with torch.no_grad():
        for imgs, targets, _ in tqdm(loader, desc='Val', leave=False):
            imgs    = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast(device_type='cuda', enabled=USE_AMP, dtype=torch.float16):
                logits = model(imgs)
                loss   = loss_fn(logits, targets)
            losses.append(loss.item())
            preds.append(decode_ordinal_predictions(logits).cpu())
            gts.append(targets.sum(1).long().cpu())

    preds = torch.cat(preds).numpy()
    gts   = torch.cat(gts).numpy()
    return dict(
        val_loss=float(np.mean(losses)),
        val_kappa=cohen_kappa_score(gts, preds, weights='quadratic'),
        val_acc=accuracy_score(gts, preds),
        val_f1=f1_score(gts, preds, average='macro', zero_division=0),
    )

# %% [markdown]
# ## Optuna Objective & Study
#
# Optuna here searches **only** `color_space` (`'hed'`, `'hsv'`, `'lab'`, `'ycbcr'`,
# or `'none'` as a no-color-augmentation control arm). Every other hyperparameter —
# learning rate, dropout, focal loss alpha/gamma, unfrozen blocks, weight decay,
# batch size, and the ordinal-loss weighting — is held fixed at `FIXED_PARAMS`
# (the values from the original full HPO sweep), so differences between trials
# can be attributed to the color space alone.
#
# We use a `GridSampler` over `COLOR_SPACES` so every color space is tried
# exactly once (deterministic, exhaustive comparison) rather than relying on
# a smart search over a single categorical knob. Each trial trains a short
# proxy (`N_EPOCHS_TRIAL` epochs) and returns the best validation QWK reached.
# OOM is caught and the trial is pruned rather than crashing the whole sweep.

# %%
def objective(trial, model_name):
    color_space = trial.suggest_categorical('color_space', COLOR_SPACES)

    p = FIXED_PARAMS  # shorthand; all non-color-space hyperparameters are fixed
    trial_train_tf, trial_val_tf = make_transforms(color_space, p['aug_sigma'], p['aug_bias'], p['aug_p'])

    model = None
    optimizer = None
    try:
        free_vram()
        model   = build_model(model_name, p['dropout_rate'], p['unfreeze_blocks'])
        loss_fn = OrdinalFocalLoss(
            alpha=p['focal_alpha'], gamma=p['focal_gamma'],
            ordinal_weight=p['ordinal_weight'], use_ordinal=p['use_ordinal_loss'],
        )
        scaler  = GradScaler(enabled=USE_AMP)
        train_loader, val_loader = make_loaders(p['batch_size'], trial_train_tf, trial_val_tf)
        accum_steps = max(1, EFFECTIVE_BATCH_SIZE // p['batch_size'])

        optimizer = optim.AdamW(
            [p_ for p_ in model.parameters() if p_.requires_grad],
            lr=p['lr'] / WARMUP_FACTOR, weight_decay=p['weight_decay'],
        )
        scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, N_EPOCHS_TRIAL - WARMUP_EPOCHS)
        )
        scheduler = GradualWarmupScheduler(
            optimizer, multiplier=WARMUP_FACTOR,
            total_epoch=WARMUP_EPOCHS, after_scheduler=scheduler_cos,
        )

        best_kappa = -1.0
        for epoch in range(1, N_EPOCHS_TRIAL + 1):
            run_epoch_train(model, train_loader, optimizer, loss_fn, device, scaler, accum_steps=accum_steps)
            metrics = run_epoch_val(model, val_loader, loss_fn, device)
            scheduler.step()

            best_kappa = max(best_kappa, metrics['val_kappa'])
            trial.report(metrics['val_kappa'], epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_kappa

    except torch.cuda.OutOfMemoryError:
        # treat OOM configurations as a bad-but-valid trial (pruned), not a crash
        raise optuna.TrialPruned()
    finally:
        free_vram(model, optimizer)


def generate_optuna_report(study, model_name, study_best_qwk):
    """Write a full plain-text report of every Optuna trial for this model's
    color-space study: study metadata, the winning trial, a per-trial table
    (number / color_space / state / QWK / duration), and a per-color-space
    summary. Complements the raw CSV (`cs-<name>-optuna-trials.csv`) and the
    grouped plot (`analyze_color_space_results`) with a single readable file.
    """
    report_path = os.path.join(LOG_DIR, f'cs-{model_name}-optuna-report.txt')
    trials = study.trials

    with open(report_path, 'w') as f:
        f.write(f'Optuna color-space study report — EfficientNet-{model_name.upper()}\n')
        f.write('=' * 72 + '\n\n')
        f.write(f'Study name        : {study.study_name}\n')
        f.write(f'Direction         : {study.direction.name}\n')
        f.write(f'Sampler           : {type(study.sampler).__name__}\n')
        f.write(f'Total trials      : {len(trials)}\n')
        f.write(f'Epochs per trial  : {N_EPOCHS_TRIAL}\n')
        f.write(f'Color spaces      : {", ".join(COLOR_SPACES)}\n\n')

        f.write(f'Best trial        : #{study.best_trial.number}\n')
        f.write(f'  color_space     : {study.best_trial.params.get("color_space")}\n')
        f.write(f'  val QWK         : {study_best_qwk:.4f}\n\n')

        f.write('All trials:\n')
        header = f'{"trial":>6}  {"color_space":<12}  {"state":<10}  {"val_qwk":>8}  {"duration_s":>10}\n'
        f.write(header)
        f.write('-' * (len(header) - 1) + '\n')
        for t in sorted(trials, key=lambda t: t.number):
            cs    = t.params.get('color_space', '-')
            state = t.state.name
            value = f'{t.value:.4f}' if t.value is not None else '-'
            dur   = t.duration.total_seconds() if t.duration is not None else float('nan')
            f.write(f'{t.number:>6}  {cs:<12}  {state:<10}  {value:>8}  {dur:>10.1f}\n')
        f.write('\n')

        # Per-color-space summary (mean/std/best over completed trials only)
        df = study.trials_dataframe()
        df_complete = df[df['state'] == 'COMPLETE'] if 'state' in df.columns else df.iloc[0:0]
        if not df_complete.empty and 'params_color_space' in df_complete.columns:
            grp = (
                df_complete.groupby('params_color_space')['value']
                .agg(n_trials='count', mean_qwk='mean', std_qwk='std', best_qwk='max')
                .sort_values('best_qwk', ascending=False)
            )
            f.write('Summary by color space (completed trials only):\n')
            f.write(grp.to_string() + '\n')
        else:
            f.write('No completed trials to summarize by color space.\n')

    print(f'[{model_name}] Optuna report saved to {report_path}')
    return report_path


def analyze_color_space_results(study, model_name):
    """Summarize + plot proxy validation QWK grouped by color space across all trials."""
    df = study.trials_dataframe()
    df = df[df['state'] == 'COMPLETE']
    if df.empty or 'params_color_space' not in df.columns:
        print(f'[{model_name}] No completed trials to analyze for color-space comparison.')
        return

    grp = (
        df.groupby('params_color_space')['value']
        .agg(n_trials='count', mean_qwk='mean', std_qwk='std', best_qwk='max')
        .sort_values('best_qwk', ascending=False)
    )
    print(f'\nColor-space comparison for {model_name} (proxy QWK, {N_EPOCHS_TRIAL}-epoch trials):')
    print(grp)
    grp.to_csv(os.path.join(LOG_DIR, f'{model_name}-colorspace-comparison.csv'))

    fig, ax = plt.subplots(figsize=(8, 5))
    order = grp.index.tolist()
    sns.boxplot(data=df, x='params_color_space', y='value', order=order, ax=ax, palette='Set2')
    sns.stripplot(data=df, x='params_color_space', y='value', order=order,
                  ax=ax, color='black', alpha=0.5, size=4)
    ax.set_xlabel('Color space (augmentation)')
    ax.set_ylabel('Val QWK (proxy)')
    ax.set_title(f'EfficientNet-{model_name.upper()} — Optuna trials by color space')
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(LOG_DIR, f'{model_name}-colorspace-comparison.png'), dpi=200, bbox_inches='tight')
    plt.show()


# %% [markdown]
# ## Full Training / Evaluation Helpers

# %%
def run_full_training(name, best_params, log_path, model_path, train_tf, val_tf):
    free_vram()

    model   = build_model(name, best_params['dropout_rate'], best_params['unfreeze_blocks'])
    loss_fn = OrdinalFocalLoss(
        alpha=best_params['focal_alpha'], gamma=best_params['focal_gamma'],
        ordinal_weight=best_params.get('ordinal_weight', 0.2),
        use_ordinal=best_params.get('use_ordinal_loss', True),
    )
    scaler  = GradScaler(enabled=USE_AMP)
    train_loader, val_loader = make_loaders(best_params['batch_size'], train_tf, val_tf)
    accum_steps = max(
        1,
        EFFECTIVE_BATCH_SIZE // best_params['batch_size']
    )

    print(f"Batch real: {best_params['batch_size']}")
    print(f"Gradient Accum: {accum_steps}")
    print(f"Batch efetivo: {best_params['batch_size'] * accum_steps}")
    print(f"Color space: {best_params.get('color_space', DEFAULT_COLOR_SPACE)}")

    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=best_params['lr'] / WARMUP_FACTOR, weight_decay=best_params['weight_decay'],
    )
    scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS_FULL - WARMUP_EPOCHS)
    scheduler     = GradualWarmupScheduler(optimizer, multiplier=WARMUP_FACTOR,
                                           total_epoch=WARMUP_EPOCHS, after_scheduler=scheduler_cos)

    history = dict(train_loss=[], val_loss=[], val_kappa=[], val_acc=[], val_f1=[])
    best_kappa, best_epoch, no_improve = -1.0, 0, 0
    open(log_path, 'w').close()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, N_EPOCHS_FULL + 1):
        train_loss = run_epoch_train(model, train_loader, optimizer, loss_fn, device, scaler, accum_steps=accum_steps)
        metrics    = run_epoch_val(model, val_loader, loss_fn, device)
        scheduler.step()
        lr_now = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        for k in ('val_loss', 'val_kappa', 'val_acc', 'val_f1'):
            history[k].append(metrics[k])

        with open(log_path, 'a') as f:
            f.write(
                f'epoch: {epoch} | lr: {lr_now:.7f} | train_loss: {train_loss:.5f} | '
                f'val_loss: {metrics["val_loss"]:.5f} | val_kappa: {metrics["val_kappa"]:.4f} | '
                f'val_acc: {metrics["val_acc"]:.4f}\n'
            )
        print(f'  [{name}] epoch {epoch:02d}/{N_EPOCHS_FULL}  train={train_loss:.4f}  '
              f'val_loss={metrics["val_loss"]:.4f}  QWK={metrics["val_kappa"]:.4f}  '
              f'acc={metrics["val_acc"]*100:.2f}%')

        if metrics['val_kappa'] > best_kappa:
            best_kappa, best_epoch, no_improve = metrics['val_kappa'], epoch, 0
            torch.save(model.state_dict(), model_path)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f'  [{name}] early stop @ epoch {epoch} (best QWK={best_kappa:.4f} @ epoch {best_epoch})')
                break

    free_vram(model, optimizer)
    return history, best_kappa, best_epoch


def evaluate_on_val(name, model_path, best_params, val_tf, n_boot=1000):
    free_vram()
    model = build_model(name, best_params['dropout_rate'], best_params['unfreeze_blocks'])
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    _, val_loader = make_loaders(best_params['batch_size'], val_tf=val_tf)

    preds, gts = [], []
    with torch.no_grad():
        for imgs, targets, _ in tqdm(val_loader, desc=f'Eval {name}', leave=False):
            imgs = imgs.to(device, non_blocking=True)
            with autocast(device_type='cuda', enabled=USE_AMP, dtype=torch.float16):
                logits = model(imgs)
            preds.append(decode_ordinal_predictions(logits).cpu())
            gts.append(targets.sum(1).long())
    preds = torch.cat(preds).numpy()
    gts   = torch.cat(gts).numpy()

    rng = np.random.default_rng(SEED)
    n   = len(gts)
    bacc = np.empty(n_boot); bkap = np.empty(n_boot); bf1 = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        bacc[i] = accuracy_score(gts[idx], preds[idx])
        bkap[i] = cohen_kappa_score(gts[idx], preds[idx], weights='quadratic')
        bf1[i]  = f1_score(gts[idx], preds[idx], average='macro', zero_division=0)

    res = dict(
        acc=accuracy_score(gts, preds),
        kappa=cohen_kappa_score(gts, preds, weights='quadratic'),
        f1=f1_score(gts, preds, average='macro', zero_division=0),
        acc_ci=(np.percentile(bacc, 2.5), np.percentile(bacc, 97.5)),
        kappa_ci=(np.percentile(bkap, 2.5), np.percentile(bkap, 97.5)),
        f1_ci=(np.percentile(bf1, 2.5), np.percentile(bf1, 97.5)),
        acc_std=bacc.std(ddof=1), kappa_std=bkap.std(ddof=1), f1_std=bf1.std(ddof=1),
        preds=preds, gts=gts,
    )
    free_vram(model)
    return res

# %% [markdown]
# ## Per-model Artifacts (curves, confusion matrix, results txt)

# %%
LABELS = [f'ISUP {i}' for i in range(6)]


def save_model_artifacts(name, history, best_epoch, res, best_params, study_best=None):
    # ── training curves (only if we actually trained this run) ────────
    if history is not None:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        axes[0, 0].plot(history['train_loss'], label='Train')
        axes[0, 0].plot(history['val_loss'],   label='Val')
        axes[0, 0].set_title('Loss'); axes[0, 0].legend(); axes[0, 0].grid(True)

        axes[0, 1].plot(history['val_kappa'], color='orange')
        axes[0, 1].axvline(best_epoch - 1, color='red', ls='--', label=f'best ep {best_epoch}')
        axes[0, 1].set_title('Val QWK'); axes[0, 1].legend(); axes[0, 1].grid(True)

        axes[1, 0].plot(history['val_acc'], color='green')
        axes[1, 0].set_title('Val Accuracy'); axes[1, 0].grid(True)

        axes[1, 1].plot(history['val_f1'], color='red')
        axes[1, 1].set_title('Val Macro F1'); axes[1, 1].grid(True)

        plt.suptitle(f'EfficientNet-{name.upper()} — Ordinal Focal Loss (Optuna)', y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(LOG_DIR, f'cs-{name}-training.png'), dpi=200, bbox_inches='tight')
        plt.show()

    # ── confusion matrix ─────────────────────────────────────────────
    cm      = confusion_matrix(res['gts'], res['preds'])
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=LABELS, yticklabels=LABELS, ax=axes[0])
    axes[0].set_title('Confusion (counts)'); axes[0].set_ylabel('True'); axes[0].set_xlabel('Pred')
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=LABELS, yticklabels=LABELS, ax=axes[1])
    axes[1].set_title('Confusion (normalized)'); axes[1].set_ylabel('True'); axes[1].set_xlabel('Pred')
    plt.suptitle(f'EfficientNet-{name.upper()} — Validation', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(LOG_DIR, f'cs-{name}-confusion-matrix.png'), dpi=200, bbox_inches='tight')
    plt.show()

    # ── results txt ──────────────────────────────────────────────────
    with open(os.path.join(LOG_DIR, f'cs-{name}-results.txt'), 'w') as f:
        f.write(f'EfficientNet-{name.upper()} + Ordinal Focal Loss (Optuna HPO incl. color space)\n')
        f.write('=' * 70 + '\n\nBest Optuna hyperparameters:\n')
        for k, v in best_params.items():
            f.write(f'  {k}: {v}\n')
        if study_best is not None:
            f.write(f'  (study best val QWK during HPO: {study_best:.4f})\n\n')
        f.write('Validation-set results (bootstrap 1000, 95% CI):\n')
        f.write(f'  Accuracy : {res["acc"]*100:.2f}% ± {res["acc_std"]*100:.2f}%  '
                f'[{res["acc_ci"][0]*100:.2f}%-{res["acc_ci"][1]*100:.2f}%]\n')
        f.write(f'  QW Kappa : {res["kappa"]:.4f} ± {res["kappa_std"]:.4f}  '
                f'[{res["kappa_ci"][0]:.4f}-{res["kappa_ci"][1]:.4f}]\n')
        f.write(f'  Macro F1 : {res["f1"]:.4f} ± {res["f1_std"]:.4f}  '
                f'[{res["f1_ci"][0]:.4f}-{res["f1_ci"][1]:.4f}]\n\n')
        f.write('Classification Report:\n')
        f.write(classification_report(res['gts'], res['preds'],
                                      target_names=LABELS, digits=4, zero_division=0))
        f.write('\nConfusion Matrix:\n' + str(cm) + '\n')

# %% [markdown]
# ## Run the Full Sweep — Optuna color-space comparison + Training + Evaluation
#
# This is the heavy cell. It iterates over `MODELS_TO_RUN`. For each backbone:
# - if `models/<name>-best_params.json` already exists, the previously-found winning
#   color space is reused instead of re-running the comparison;
# - otherwise, an Optuna `GridSampler` study evaluates every entry in `COLOR_SPACES`
#   exactly once (all other hyperparameters fixed to `FIXED_PARAMS`), and the winning
#   color space is cached to disk together with a comparison report/plot;
# - if a model checkpoint already exists on disk, it is **loaded and evaluated** (no retraining);
# - otherwise, the full training + evaluation runs using `FIXED_PARAMS` + the winning color space.
# In all cases the model ends up in `summary`, which the comparison and test-set
# sections further down depend on.

# %%
summary = {}

for name in MODELS_TO_RUN:
    model_path  = os.path.join(MODEL_DIR, f'cs-{name}.pth')
    log_path    = os.path.join(LOG_DIR,   f'cs-{name}.txt')
    params_path = os.path.join(MODEL_DIR, f'cs-{name}-best_params.json')

    # 1) Get the winning color space — from cache, or from a fresh Optuna grid study.
    study_best_qwk = None
    if os.path.exists(params_path):
        with open(params_path) as f:
            best_params = json.load(f)
        print(f'[{name}] Loaded cached best_params (color_space="{best_params.get("color_space")}") '
              f'from {params_path}')
    else:
        print('\n' + '#' * 72)
        print(f'#  EfficientNet-{name.upper()}  —  Optuna color-space comparison '
              f'({len(COLOR_SPACES)} spaces, {N_EPOCHS_TRIAL} epochs each, other params fixed)')
        print('#' * 72)

        sampler = optuna.samplers.GridSampler({'color_space': COLOR_SPACES})
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(lambda trial: objective(trial, name), n_trials=len(COLOR_SPACES))

        study_best_qwk = study.best_value
        best_params    = dict(FIXED_PARAMS)
        best_params['color_space'] = study.best_trial.params['color_space']
        print(f'[{name}] Best color_space="{best_params["color_space"]}"  QWK={study_best_qwk:.4f}')

        with open(params_path, 'w') as f:
            json.dump(best_params, f, indent=2)
        study.trials_dataframe().to_csv(os.path.join(LOG_DIR, f'cs-{name}-optuna-trials.csv'), index=False)

        generate_optuna_report(study, name, study_best_qwk)
        analyze_color_space_results(study, name)

    # 2) Build the (train, val) transforms that match the winning color-space config.
    name_train_tf, name_val_tf = make_transforms(
        best_params.get('color_space', DEFAULT_COLOR_SPACE),
        best_params.get('aug_sigma', DEFAULT_AUG_SIGMA),
        best_params.get('aug_bias', DEFAULT_AUG_BIAS),
        best_params.get('aug_p', DEFAULT_AUG_P),
    )
    train_transforms, val_transforms = name_train_tf, name_val_tf  # keep globals in sync too

    # 3) Train (if needed) and evaluate on the held-out validation fold.
    if os.path.exists(model_path):
        print(f"EfficientNet-{name.upper()} já treinada. Carregando checkpoint para avaliação...")

        res = evaluate_on_val(name, model_path, best_params, name_val_tf)
        print(f'  >>> VAL  QWK={res["kappa"]:.4f}  acc={res["acc"]*100:.2f}%  macroF1={res["f1"]:.4f}')

        summary[name] = dict(
            best_params=best_params, best_epoch=None,
            acc=res['acc'], kappa=res['kappa'], f1=res['f1'],
            acc_ci=res['acc_ci'], kappa_ci=res['kappa_ci'], f1_ci=res['f1_ci'],
            acc_std=res['acc_std'], kappa_std=res['kappa_std'], f1_std=res['f1_std'],
        )

        save_model_artifacts(name, history=None, best_epoch=None, res=res,
                              best_params=best_params, study_best=study_best_qwk)
        free_vram()
        continue

    history, best_val_kappa, best_epoch = run_full_training(
        name, best_params, log_path, model_path, name_train_tf, name_val_tf
    )

    res = evaluate_on_val(name, model_path, best_params, name_val_tf)
    print(f'  >>> VAL  QWK={res["kappa"]:.4f}  acc={res["acc"]*100:.2f}%  macroF1={res["f1"]:.4f}')

    summary[name] = dict(
        best_params=best_params, best_epoch=best_epoch,
        acc=res['acc'], kappa=res['kappa'], f1=res['f1'],
        acc_ci=res['acc_ci'], kappa_ci=res['kappa_ci'], f1_ci=res['f1_ci'],
        acc_std=res['acc_std'], kappa_std=res['kappa_std'], f1_std=res['f1_std'],
    )

    save_model_artifacts(name, history, best_epoch, res, best_params, study_best=study_best_qwk or best_val_kappa)
    free_vram()

print('\nSweep complete.')

# %% [markdown]
# ## Final Comparison — all EfficientNet b0–b7 on the validation set

# %%
rows = []
for name, s in summary.items():
    rows.append(dict(
        model=f'EfficientNet-{name}',
        color_space=s['best_params'].get('color_space', DEFAULT_COLOR_SPACE),
        qwk=s['kappa'], acc=s['acc'], macro_f1=s['f1'],
        qwk_lo=s['kappa_ci'][0], qwk_hi=s['kappa_ci'][1],
        best_epoch=s['best_epoch'],
    ))

df_summary = pd.DataFrame(rows).sort_values('qwk', ascending=False).reset_index(drop=True)
df_summary.to_csv(os.path.join(LOG_DIR, 'family-summary.csv'), index=False)
display(df_summary)

best_row = df_summary.iloc[0]
print(f'\nBest model on validation: {best_row["model"]}  (color_space={best_row["color_space"]})  '
      f'(QWK={best_row["qwk"]:.4f}, acc={best_row["acc"]*100:.2f}%, macroF1={best_row["macro_f1"]:.4f})')

# bar chart of validation QWK with 95% CI, colored/labeled by winning color space
order = df_summary.sort_values('qwk')
yerr  = np.vstack([order['qwk'] - order['qwk_lo'], order['qwk_hi'] - order['qwk']])
labels = [f'{m} ({cs})' for m, cs in zip(order['model'], order['color_space'])]
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(labels, order['qwk'], xerr=yerr, color='steelblue', alpha=0.85, capsize=4)
ax.set_xlabel('Validation QWK')
ax.set_title('EfficientNet b0-b7 — Validation QWK (Ordinal Focal Loss + Optuna, incl. color space)')
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(LOG_DIR, 'cs-comparison.png'), dpi=200, bbox_inches='tight')
plt.show()

# combined text summary + best params (incl. color space) per model
with open(os.path.join(LOG_DIR, 'cs-summary.txt'), 'w') as f:
    f.write('EfficientNet family (b0-b7) — Ordinal Focal Loss + Optuna HPO (incl. color space)\n')
    f.write('Validation-set comparison (noise-cleaned, entropy filter '
            f'{ENTROPY_DROP_FRAC:.0%})\n')
    f.write('=' * 72 + '\n\n')
    f.write(df_summary.to_string(index=False) + '\n\n')
    f.write('Best hyperparameters per model:\n')
    for name, s in summary.items():
        f.write(f'  {name}: {json.dumps(s["best_params"])}\n')

print('\nSaved: logs/family-summary.csv, logs/cs-summary.txt, logs/cs-comparison.png')

# %%
# --- Test Set Evaluation & Ensemble ---
print('\n' + '=' * 72)
print('=' * 20 + ' TEST SET EVALUATION & ENSEMBLE ' + '=' * 20)
print('=' * 72)

df_test = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
df_test.columns = df_test.columns.str.strip()
df_test = drop_missing(df_test)
print(f'Test records: {len(df_test)}')

test_gts = []
all_test_logits = {name: [] for name in summary.keys()}

for name in summary.keys():
    print(f'\nEvaluating EfficientNet-{name.upper()} on Test Set...')
    best_params = summary[name]['best_params']

    # Use this model's own winning color-space config for the test-time transform too,
    # since different models in the family may have converged on different color spaces.
    _, name_val_tf = make_transforms(
        best_params.get('color_space', DEFAULT_COLOR_SPACE),
        best_params.get('aug_sigma', DEFAULT_AUG_SIGMA),
        best_params.get('aug_bias', DEFAULT_AUG_BIAS),
        best_params.get('aug_p', DEFAULT_AUG_P),
    )
    test_ds = PandasOverlapDataset(IMAGES_DIR, df_test, transforms=name_val_tf, overlap=0)
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    free_vram()
    model = build_model(name, best_params['dropout_rate'], best_params['unfreeze_blocks'])
    model_path = os.path.join(MODEL_DIR, f'cs-{name}.pth')
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    preds, logits_list = [], []
    gts = []

    with torch.no_grad():
        for imgs, targets, _ in tqdm(test_loader, desc=f'Test {name}', leave=False):
            imgs = imgs.to(device, non_blocking=True)
            with autocast(device_type='cuda', enabled=USE_AMP, dtype=torch.float16):
                logits = model(imgs)
            logits_list.append(logits.float().cpu())
            preds.append(decode_ordinal_predictions(logits).cpu())

            if name == list(summary.keys())[0]:
                gts.append(targets.sum(1).long().cpu())

    preds = torch.cat(preds).numpy()
    if name == list(summary.keys())[0]:
        test_gts = torch.cat(gts).numpy()

    all_test_logits[name] = torch.cat(logits_list)

    acc = accuracy_score(test_gts, preds)
    kappa = cohen_kappa_score(test_gts, preds, weights='quadratic')
    f1 = f1_score(test_gts, preds, average='macro', zero_division=0)

    print(f'  >>> TEST  EfficientNet-{name.upper()}  (color_space={best_params.get("color_space")})  '
          f'QWK={kappa:.4f}  acc={acc*100:.2f}%  macroF1={f1:.4f}')

    free_vram(model)

print('\n' + '-' * 72)
print('--- Ensemble Evaluation ---')

# Average logits
ensemble_logits = torch.zeros_like(all_test_logits[list(summary.keys())[0]])
for name in summary.keys():
    ensemble_logits += all_test_logits[name]
ensemble_logits /= len(summary.keys())

# Average Probs
ensemble_probs = torch.zeros_like(all_test_logits[list(summary.keys())[0]])
for name in summary.keys():
    ensemble_probs += torch.sigmoid(all_test_logits[name])
ensemble_probs /= len(summary.keys())

ensemble_preds_logits = decode_ordinal_predictions(ensemble_logits).numpy()
ensemble_preds_probs = (ensemble_probs > 0.5).sum(dim=1).numpy()

acc_ens = accuracy_score(test_gts, ensemble_preds_logits)
kappa_ens = cohen_kappa_score(test_gts, ensemble_preds_logits, weights='quadratic')
f1_ens = f1_score(test_gts, ensemble_preds_logits, average='macro', zero_division=0)
print(f'  >>> TEST ENSEMBLE (Mean Logits) QWK={kappa_ens:.4f}  acc={acc_ens*100:.2f}%  macroF1={f1_ens:.4f}')

acc_ens_p = accuracy_score(test_gts, ensemble_preds_probs)
kappa_ens_p = cohen_kappa_score(test_gts, ensemble_preds_probs, weights='quadratic')
f1_ens_p = f1_score(test_gts, ensemble_preds_probs, average='macro', zero_division=0)
print(f'  >>> TEST ENSEMBLE (Mean Probs)  QWK={kappa_ens_p:.4f}  acc={acc_ens_p*100:.2f}%  macroF1={f1_ens_p:.4f}')

with open(os.path.join(LOG_DIR, 'cs-test-results.txt'), 'w') as f:
    f.write('Test Set Results\n')
    f.write('=' * 50 + '\n')
    for name in summary.keys():
        preds = decode_ordinal_predictions(all_test_logits[name]).numpy()
        k = cohen_kappa_score(test_gts, preds, weights='quadratic')
        a = accuracy_score(test_gts, preds)
        f1_sc = f1_score(test_gts, preds, average='macro', zero_division=0)
        cs = summary[name]['best_params'].get('color_space', DEFAULT_COLOR_SPACE)
        f.write(f'EfficientNet-{name.upper()} (color_space={cs}): QWK={k:.4f}, Acc={a*100:.2f}%, F1={f1_sc:.4f}\n')

    f.write('-' * 50 + '\n')
    f.write(f'Ensemble (Mean Logits): QWK={kappa_ens:.4f}, Acc={acc_ens*100:.2f}%, F1={f1_ens:.4f}\n')
    f.write(f'Ensemble (Mean Probs):  QWK={kappa_ens_p:.4f}, Acc={acc_ens_p*100:.2f}%, F1={f1_ens_p:.4f}\n')