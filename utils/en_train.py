import csv
import math
import json
import os
import re
import time
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from utils.metricsTop import MetricsTop, ConformalMetrics
from utils.en_model import CRANEModel, CRANEModelMVE, gaussian_nll_loss, freeze_backbone
import random
import numpy as np
from utils.data_loader import data_loader
from utils.conformal import (SplitConformalPredictor, MCAdaptiveConformalPredictor,
                              LocalizedConformalPredictor, DensityScorePredictor,
                              MondrianConformalPredictor, sentiment_group, NEUTRAL_THR,
                              mc_dropout_interval,
                              residual_bootstrap_interval,
                              ClassificationConformalPredictor,
                              classification_set_metrics,
                              map_to_7class, map_to_5class_sims,
                              SIMS_CLASS_CENTERS,
                              compute_coverage, compute_interval_width, compute_interval_score,
                              conditional_coverage_by_sentiment, conditional_coverage_by_bucket,
                              compute_dce)
from collections import defaultdict
from utils.visualization import save_all_figures, set_figures_dir

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def count_trainable_params_by_module(model):
    module_params = defaultdict(int)
    for name, param in model.named_parameters():
        if param.requires_grad:
            module_name = name.split('.')[0]
            module_params[module_name] += param.numel()

    print(f"{'Module':<30} {'Trainable Params':>20}")
    print("=" * 55)
    total = 0
    for module_name, count in module_params.items():
        print(f"{module_name:<30} {count:>20,}")
        total += count
    print("=" * 55)
    print(f"{'Total':<30} {total:>20,}")

def dict_to_str(src_dict):
    dst_str = ""
    for key in src_dict.keys():
        dst_str += " %s: %.4f " %(key, src_dict[key]) 
    return dst_str

def _label_bins(targets, dataset, scheme='fine'):
    labels = targets.view(-1)
    if scheme == 'coarse':
        bins = torch.ones_like(labels, dtype=torch.long)
        bins = torch.where(labels < -0.5, torch.zeros_like(bins), bins)
        bins = torch.where(labels > 0.5, torch.full_like(bins, 2), bins)
        return bins
    if dataset == 'sims':
        return torch.clamp(torch.round((labels + 1.0) * 2.0), 0, 4).long()
    return torch.clamp(torch.round(labels) + 3, 0, 6).long()

def supervised_contrastive_loss(projections, targets, dataset, temperature=0.1, bin_scheme='fine'):
    if projections.size(0) < 2:
        return projections.sum() * 0.0
    z = F.normalize(projections, dim=1)
    bins = _label_bins(targets, dataset, bin_scheme)
    logits = torch.matmul(z, z.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    batch_size = projections.size(0)
    eye = torch.eye(batch_size, dtype=torch.bool, device=projections.device)
    positive_mask = bins.unsqueeze(0).eq(bins.unsqueeze(1)) & ~eye
    logits_mask = (~eye).float()
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)
    pos_count = positive_mask.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return projections.sum() * 0.0
    mean_log_prob = (positive_mask.float() * log_prob).sum(dim=1) / pos_count.clamp(min=1)
    return -mean_log_prob[valid].mean()

def correlation_loss(outputs, targets):
    pred = outputs.view(-1)
    true = targets.view(-1)
    if pred.numel() < 2:
        return outputs.sum() * 0.0
    pred = pred - pred.mean()
    true = true - true.mean()
    corr = torch.sum(pred * true) / (torch.norm(pred) * torch.norm(true) + 1e-8)
    return 1.0 - corr

class EnConfig(object):
    def __init__(self,
                 seed=None,
                 batch_size=8,
                 learning_rate=5e-6,
                 fusion_method='v2',
                 modality='both',
                 dataset='mosi',
                 num_hidden_layer= 1,
                 model_save_path = './saved/',
                 train_mode='regression',
                 early_stop = 8,
                 dropout=0.3,
                 language='en',
                 run_cp=True,
                 skip_figures=False,
                 checkpoint_filter=None,
                 point_protocol='crane',
                 scl_lambda=0.0,
                 scl_temperature=0.1,
                 warmup_ratio=0.0,
                 scl_bin_scheme='fine',
                 scl_fine_lambda=0.0,
                 scl_coarse_lambda=0.0,
                 corr_loss_lambda=0.0,
                 grad_accum_steps=1,
                 head_only_epochs=0,
                 projection_dim=128,
                 max_epochs=50,
                 cp_seed_mode=False,
                ):
        self.seed = seed
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.fusion_method = fusion_method
        self.modality = modality
        self.dataset = dataset
        self.num_hidden_layer = num_hidden_layer
        self.model_save_path = model_save_path
        self.train_mode = train_mode
        self.early_stop = early_stop
        self.dropout = dropout
        self.language = language
        self.run_cp = run_cp
        self.skip_figures = skip_figures
        self.checkpoint_filter = checkpoint_filter
        self.point_protocol = point_protocol
        self.scl_lambda = scl_lambda
        self.scl_temperature = scl_temperature
        self.warmup_ratio = warmup_ratio
        self.scl_bin_scheme = scl_bin_scheme
        self.scl_fine_lambda = scl_fine_lambda
        self.scl_coarse_lambda = scl_coarse_lambda
        self.corr_loss_lambda = corr_loss_lambda
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.head_only_epochs = max(0, int(head_only_epochs))
        self.projection_dim = projection_dim
        self.max_epochs = max_epochs
        self.cp_seed_mode = bool(cp_seed_mode)

class EnTrainer():
    def __init__(self, config):
        self.config = config
        self.criterion = nn.L1Loss() if config.train_mode == 'regression' else nn.CrossEntropyLoss()
        self.metrics = MetricsTop(config.train_mode).getMetics(config.dataset)
        self.optimizer = None
        self.base_lrs = None
        self.global_step = 0
        self.warmup_steps = 0

    def _init_optimizer(self, model, data_loader):
        trainable_params = filter(
            lambda p: getattr(p, 'requires_grad', True), model.parameters())
        self.optimizer = torch.optim.AdamW(
            trainable_params, lr=self.config.learning_rate)
        if not hasattr(self.optimizer, 'param_groups'):
            self.base_lrs = []
            return
        self.base_lrs = [group['lr'] for group in self.optimizer.param_groups]
        ratio = getattr(self.config, 'warmup_ratio', 0.0)
        if ratio > 0:
            accum = max(1, getattr(self.config, 'grad_accum_steps', 1))
            total_steps = math.ceil(len(data_loader) / accum) * getattr(self.config, 'max_epochs', 50)
            self.warmup_steps = max(1, int(total_steps * ratio))

    def _apply_warmup_lr(self):
        if not self.warmup_steps or not self.base_lrs or self.global_step >= self.warmup_steps:
            return
        scale = (self.global_step + 1) / self.warmup_steps
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group['lr'] = base_lr * scale

    def do_train(self, model, data_loader):
        model.train()
        if self.optimizer is None:
            self._init_optimizer(model, data_loader)
        total_loss = 0
        accum = max(1, getattr(self.config, 'grad_accum_steps', 1))
        self.optimizer.zero_grad()
        batch_idx = 0
        for batch_idx, batch in enumerate(tqdm(data_loader), 1):
            text_inputs = batch["text_tokens"].to(device)
            text_mask = batch["text_masks"].to(device)
            audio_inputs = batch["audio_inputs"].to(device)
            audio_mask = batch["audio_masks"].to(device)
            targets = batch["targets"].to(device).view(-1, 1)
            use_scl = any((
                getattr(self.config, 'scl_lambda', 0.0) > 0,
                getattr(self.config, 'scl_fine_lambda', 0.0) > 0,
                getattr(self.config, 'scl_coarse_lambda', 0.0) > 0,
            ))
            if use_scl:
                outputs, z_proj, _, _ = model(
                    text_inputs, text_mask, audio_inputs, audio_mask,
                    return_projection=True)
            else:
                outputs, _, _ = model(text_inputs, text_mask, audio_inputs, audio_mask)
            loss = self.criterion(outputs, targets)
            if use_scl:
                temperature = getattr(self.config, 'scl_temperature', 0.1)
                if getattr(self.config, 'scl_lambda', 0.0) > 0:
                    scl = supervised_contrastive_loss(
                        z_proj, targets, self.config.dataset, temperature,
                        getattr(self.config, 'scl_bin_scheme', 'fine'))
                    loss = loss + self.config.scl_lambda * scl
                if getattr(self.config, 'scl_fine_lambda', 0.0) > 0:
                    scl_fine = supervised_contrastive_loss(
                        z_proj, targets, self.config.dataset, temperature, 'fine')
                    loss = loss + self.config.scl_fine_lambda * scl_fine
                if getattr(self.config, 'scl_coarse_lambda', 0.0) > 0:
                    scl_coarse = supervised_contrastive_loss(
                        z_proj, targets, self.config.dataset, temperature, 'coarse')
                    loss = loss + self.config.scl_coarse_lambda * scl_coarse
            if getattr(self.config, 'corr_loss_lambda', 0.0) > 0:
                loss = loss + self.config.corr_loss_lambda * correlation_loss(outputs, targets)
            total_loss += loss.item() * text_inputs.size(0)
            if accum == 1:
                loss.backward()
            else:
                (loss / accum).backward()
            if batch_idx % accum == 0:
                self._apply_warmup_lr()
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.global_step += 1
        if batch_idx and batch_idx % accum != 0:
            self._apply_warmup_lr()
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.global_step += 1
        total_loss = round(total_loss / len(data_loader.dataset), 4)
        return total_loss

    def do_test(self, model, data_loader, mode):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model.eval()
        y_pred = []
        y_true = []
        total_loss = 0
        with torch.no_grad():
            for batch in tqdm(data_loader):
                text_inputs = batch["text_tokens"].to(device)
                text_mask = batch["text_masks"].to(device)
                audio_inputs = batch["audio_inputs"].to(device)
                audio_mask = batch["audio_masks"].to(device)
                targets = batch["targets"].to(device).view(-1, 1)
                outputs, _, _ = model(text_inputs, text_mask, audio_inputs, audio_mask)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()*text_inputs.size(0)
                y_pred.append(outputs.cpu())
                y_true.append(targets.cpu())
            total_loss = round(total_loss / len(data_loader.dataset), 4)
            print(mode+" >> loss: ",total_loss)
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            eval_results = {}
            eval_results = self.metrics(pred, true)
            print('%s: >> ' %('M') + dict_to_str(eval_results))
            eval_results['Loss'] = total_loss
            if torch.cuda.is_available():
                allocated = torch.cuda.max_memory_allocated(device) / 1024 ** 2
                reserved = torch.cuda.max_memory_reserved(device) / 1024 ** 2
                print(f"Max memory allocated: {allocated:.2f} MB")
                print(f"Max memory reserved : {reserved:.2f} MB")
        return eval_results

    def do_mc_inference(self, model, data_loader, k=20):
        """MC Dropout inference. For each batch, run k independent forward passes without
        reloading data, then move on. This keeps batch size unchanged (no OOM risk) while
        avoiding the k-fold overhead of re-iterating the DataLoader."""
        torch.cuda.empty_cache()
        all_preds = []
        y_true = []
        model.train()
        with torch.no_grad():
            for batch in data_loader:
                text_inputs = batch["text_tokens"].to(device)
                text_mask = batch["text_masks"].to(device)
                audio_inputs = batch["audio_inputs"].to(device)
                audio_mask = batch["audio_masks"].to(device)
                targets = batch["targets"].to(device).view(-1, 1)
                batch_k = []
                for _ in range(k):
                    out, _, _ = model(text_inputs, text_mask, audio_inputs, audio_mask)
                    batch_k.append(out.cpu())
                all_preds.append(torch.stack(batch_k, dim=0).numpy())
                y_true.append(targets.cpu().numpy())
        model.eval()
        all_preds = np.concatenate(all_preds, axis=1).squeeze(-1)
        return all_preds.mean(axis=0), all_preds.std(axis=0), np.concatenate(y_true).flatten()

    def do_train_mve(self, model, data_loader, epochs=5, lr=1e-4):
        """Fine-tune MVE variance head with frozen backbone."""
        model.train()
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        for epoch in range(epochs):
            total_loss = 0
            for batch in tqdm(data_loader, desc=f"MVE epoch {epoch+1}/{epochs}"):
                text_inputs = batch["text_tokens"].to(device)
                text_mask = batch["text_masks"].to(device)
                audio_inputs = batch["audio_inputs"].to(device)
                audio_mask = batch["audio_masks"].to(device)
                targets = batch["targets"].to(device).view(-1, 1)
                optimizer.zero_grad()
                outputs, _, _ = model(text_inputs, text_mask, audio_inputs, audio_mask)
                loss = gaussian_nll_loss(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * text_inputs.size(0)
            avg_loss = total_loss / len(data_loader.dataset)
            print(f"  MVE epoch {epoch+1}: loss={avg_loss:.4f}")

    def do_mc_inference_modality(self, model, data_loader, modality='both', k=20):
        """MC inference with single modality: 'text', 'audio', or 'both'.
        Same per-batch k-pass strategy as do_mc_inference."""
        torch.cuda.empty_cache()
        all_preds = []
        y_true = []
        model.train()
        with torch.no_grad():
            for batch in data_loader:
                text_inputs = batch["text_tokens"].to(device)
                text_mask = batch["text_masks"].to(device)
                audio_inputs = batch["audio_inputs"].to(device)
                audio_mask = batch["audio_masks"].to(device)
                targets = batch["targets"].to(device).view(-1, 1)

                if modality == 'text':
                    audio_inputs = torch.zeros_like(audio_inputs)
                    audio_mask = torch.zeros_like(audio_mask)
                elif modality == 'audio':
                    text_inputs = torch.ones_like(text_inputs)
                    text_mask = torch.zeros_like(text_mask)

                batch_k = []
                for _ in range(k):
                    out, _, _ = model(text_inputs, text_mask, audio_inputs, audio_mask)
                    batch_k.append(out.cpu())
                all_preds.append(torch.stack(batch_k, dim=0).numpy())
                y_true.append(targets.cpu().numpy())
        model.eval()
        all_preds = np.concatenate(all_preds, axis=1).squeeze(-1)
        return all_preds.mean(axis=0), all_preds.std(axis=0), np.concatenate(y_true).flatten()

    def do_inference_mve(self, model, data_loader):
        """Deterministic inference for MVE model. Returns mean, std, true."""
        model.eval()
        means, stds, truths = [], [], []
        with torch.no_grad():
            for batch in tqdm(data_loader):
                text_inputs = batch["text_tokens"].to(device)
                text_mask = batch["text_masks"].to(device)
                audio_inputs = batch["audio_inputs"].to(device)
                audio_mask = batch["audio_masks"].to(device)
                targets = batch["targets"].to(device).view(-1, 1)
                outputs, _, _ = model(text_inputs, text_mask, audio_inputs, audio_mask)
                means.append(outputs[:, 0:1].cpu())
                stds.append(torch.exp(outputs[:, 1:2] / 2).cpu())
                truths.append(targets.cpu())
        return (torch.cat(means).numpy(), torch.cat(stds).numpy(),
                torch.cat(truths).numpy())

    def do_inference(self, model, data_loader):
        """Deterministic single-pass inference. Returns pred, conf_t, conf_a (conf may be None)."""
        model.eval()
        preds, cts, cas = [], [], []
        with torch.no_grad():
            for batch in data_loader:
                text_inputs = batch["text_tokens"].to(device)
                text_mask = batch["text_masks"].to(device)
                audio_inputs = batch["audio_inputs"].to(device)
                audio_mask = batch["audio_masks"].to(device)
                outputs, ct, ca = model(text_inputs, text_mask, audio_inputs, audio_mask)
                preds.append(outputs.cpu().numpy())
                if ct is not None:
                    cts.append(ct.cpu().numpy())
                    cas.append(ca.cpu().numpy())
        conf_t = np.concatenate(cts).flatten() if cts else None
        conf_a = np.concatenate(cas).flatten() if cas else None
        return np.concatenate(preds).flatten(), conf_t, conf_a

    def time_forward(self, model, data_loader, k, max_batches=50):
        """Forward-pass time per sample in ms, data loading excluded. k=1 runs in eval mode
        (deterministic cost); k>1 runs k dropout-active passes (MC Dropout cost)."""
        model.train() if k > 1 else model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= max_batches:
                    break
                inputs = [batch[key].to(device) for key in
                          ("text_tokens", "text_masks", "audio_inputs", "audio_masks")]
                if i == 0:
                    model(*inputs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(k):
                    model(*inputs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total += time.perf_counter() - start
                n += inputs[0].size(0)
        model.eval()
        return 1000.0 * total / n

def _checkpoint_tag(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r'[^A-Za-z0-9_.&-]+', '_', stem)

def _normalize_checkpoint_filter(checkpoint_filter):
    if not checkpoint_filter:
        return None
    if isinstance(checkpoint_filter, str):
        items = checkpoint_filter.split(',')
    else:
        items = checkpoint_filter
    allowed = set()
    for item in items:
        name = str(item).strip()
        if not name:
            continue
        stem = os.path.splitext(os.path.basename(name))[0]
        allowed.add(name)
        allowed.add(stem)
        allowed.add(re.sub(r'[^A-Za-z0-9_.&-]+', '_', stem))
    return allowed or None

def _checkpoint_allowed(path, checkpoint_filter):
    allowed = _normalize_checkpoint_filter(checkpoint_filter)
    if allowed is None:
        return True
    basename = os.path.basename(path)
    stem = os.path.splitext(basename)[0]
    return basename in allowed or stem in allowed or _checkpoint_tag(path) in allowed

def _checkpoint_paths(model_save_path, checkpoint_filter=None):
    if not os.path.isdir(model_save_path):
        return []
    paths = [
        os.path.join(model_save_path, name)
        for name in os.listdir(model_save_path)
        if name.endswith('.pth')
    ]
    paths = [path for path in paths if _checkpoint_allowed(path, checkpoint_filter)]

    def _key(path):
        name = os.path.basename(path)
        if name == 'RH_loss.pth':
            return (0, 0, name)
        if name == 'RH_acc.pth':
            return (1, 0, name)
        if name == 'RH_point_rank.pth':
            return (2, 0, name)
        if name == 'RH_head_only.pth':
            return (3, 0, name)
        match = re.match(r'acc2&7high(\d+)\.pth$', name)
        if match:
            return (4, int(match.group(1)), name)
        return (5, 0, name)

    return sorted(paths, key=_key)

def _checkpoint_thresholds(dataset):
    if dataset == 'mosei':
        return 0.80, 0.50
    if dataset == 'sims':
        return 0.60, 0.38
    return 0.80, 0.50

def _prune_candidate_checkpoints(candidates):
    if not candidates:
        return []
    keep_n = max(3, int(len(candidates) * 0.7))
    kept = set(c['path'] for c in sorted(candidates, key=lambda c: c['val_loss'])[:keep_n])
    for candidate in candidates:
        if candidate['path'] not in kept and os.path.exists(candidate['path']):
            os.remove(candidate['path'])
            print(f"Removed candidate checkpoint: {candidate['path']}")
    return [c for c in candidates if c['path'] in kept]

def _clear_candidate_checkpoints(model_save_path):
    if not os.path.isdir(model_save_path):
        return
    for name in os.listdir(model_save_path):
        if re.match(r'acc2&7high\d+\.pth$', name):
            path = os.path.join(model_save_path, name)
            os.remove(path)
            print(f"Removed stale candidate checkpoint: {path}")

def _freeze_training_backbones(model, config):
    """Freeze backbone models based on modality setting.

    CRANE design: audio_model (Data2Vec/HuBERT) is frozen to preserve pretrained
    speech representations; text_model (RoBERTa) is trainable for task-specific tuning.
    This applies to all modality configurations:
    - both: freeze audio_model, train text_model + fusion
    - text: freeze audio_model (unused), train text_model + unimodal branch
    - audio: freeze audio_model, train unimodal branch (text_model unused)
    """
    for param in model.audio_model.parameters():
        param.requires_grad = False

def _freeze_for_head_only(model):
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fused_output_layers.parameters():
        param.requires_grad = True

def _metric_row(dataset, checkpoint, test_metrics, method, y_true, y_pred, lo, up,
                alpha=0.10, extra=None):
    yt = np.asarray(y_true).flatten()
    lo = np.asarray(lo).flatten()
    up = np.asarray(up).flatten()
    buckets = conditional_coverage_by_bucket(
        y_pred, y_true, lo, up, label_range=1.0 if dataset == 'sims' else 3.0)
    finite = [(k, v) for k, v in buckets.items() if not np.isnan(v['coverage'])]
    worst_bucket, worst_cov = ("", "")
    if finite:
        worst_bucket, info = min(finite, key=lambda kv: kv[1]['coverage'])
        worst_cov = info['coverage']
    avg_w, med_w = compute_interval_width(lo, up)
    row = {
        'dataset': dataset,
        'checkpoint': checkpoint,
        'method': method,
        'alpha': alpha,
        'coverage': compute_coverage(yt, lo, up),
        'avg_width': avg_w,
        'med_width': med_w,
        'interval_score': compute_interval_score(yt, lo, up, alpha),
        'worst_bucket': worst_bucket,
        'worst_bucket_coverage': worst_cov,
        # Per-run minima must not be averaged across seeds: average each bucket
        # over seeds first, then take the minimum. This column keeps every bucket
        # so the manuscript's Table III can be reproduced from these CSVs.
        'bucket_coverages': json.dumps(
            {k: v['coverage'] for k, v in buckets.items()}, sort_keys=True),
    }
    for key, value in test_metrics.items():
        row[f'test_{key}'] = value
    if extra:
        row.update(extra)
    return row

def _write_summary_csv(rows, dataset, out_dir=None):
    if not rows:
        return
    out_dir = out_dir or os.path.join('figures', dataset)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'checkpoint_summary.csv')
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved checkpoint summary: {path}")

def _alpha_levels(config):
    levels = getattr(config, 'output_alpha_levels', None)
    if not levels:
        return [0.10]
    if isinstance(levels, str):
        levels = levels.split(',')
    return [float(a) for a in levels]

def _polarity_rows(dataset, checkpoint, method, alpha, y_true, lo, up):
    yt = np.asarray(y_true).flatten()
    lo = np.asarray(lo).flatten()
    up = np.asarray(up).flatten()
    labels = sentiment_group(yt, NEUTRAL_THR[dataset])
    groups = [(g, labels == g) for g in ('negative', 'neutral', 'positive')]
    rows = []
    for polarity, mask in groups:
        if mask.sum() == 0:
            rows.append({
                'dataset': dataset, 'checkpoint': checkpoint, 'method': method,
                'alpha': alpha, 'polarity': polarity, 'count': 0,
                'coverage': '', 'avg_width': '', 'med_width': '',
            })
            continue
        avg_w, med_w = compute_interval_width(lo[mask], up[mask])
        rows.append({
            'dataset': dataset, 'checkpoint': checkpoint, 'method': method,
            'alpha': alpha, 'polarity': polarity, 'count': int(mask.sum()),
            'coverage': compute_coverage(yt[mask], lo[mask], up[mask]),
            'avg_width': avg_w, 'med_width': med_w,
        })
    return rows

def _write_polarity_csv(rows, dataset):
    if not rows:
        return
    out_dir = os.path.join('figures', dataset)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'polarity_coverage.csv')
    fieldnames = ['dataset', 'checkpoint', 'method', 'alpha', 'polarity',
                  'count', 'coverage', 'avg_width', 'med_width']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved polarity coverage summary: {path}")

def _sample_ids(dataset):
    """(video_id, clip_id) arrays in loader order (cal/test loaders are unshuffled)."""
    if hasattr(dataset, 'video_ids'):
        return np.asarray(dataset.video_ids, dtype=str), np.asarray(dataset.clip_ids, dtype=str)
    return np.asarray(dataset.video_id, dtype=str), np.asarray(dataset.clip_id, dtype=str)

def _save_per_sample(model_save_path, tag, cal_loader, test_loader, arrays):
    """Dump per-example predictions so all CP evaluations can be recomputed offline."""
    run_dir = os.path.normpath(model_save_path).lstrip('.' + os.sep).lstrip(os.sep)
    out_dir = os.path.join('per_sample', run_dir)
    os.makedirs(out_dir, exist_ok=True)
    cal_vid, cal_cid = _sample_ids(cal_loader.dataset)
    test_vid, test_cid = _sample_ids(test_loader.dataset)
    data = {'cal_video_id': cal_vid, 'cal_clip_id': cal_cid,
            'test_video_id': test_vid, 'test_clip_id': test_cid}
    for key, value in arrays.items():
        if value is not None:
            data[key] = np.asarray(value).flatten()
    path = os.path.join(out_dir, f'{tag}.npz')
    np.savez(path, **data)
    print(f"Saved per-sample predictions: {path}")

def _point_rank_score(dataset, metrics):
    if dataset == 'sims':
        keys = ['Mult_acc_5', 'Mult_acc_3', 'Has0_acc_2', 'Non0_acc_2',
                'Has0_F1_score', 'Non0_F1_score', 'Corr']
    else:
        keys = ['Mult_acc_7', 'Has0_acc_2', 'Non0_acc_2',
                'Has0_F1_score', 'Non0_F1_score', 'Corr']
    return sum(float(metrics.get(key, 0.0)) for key in keys) - float(metrics.get('MAE', 0.0))

def _point_summary_row(config, checkpoint, metrics):
    row = {
        'dataset': config.dataset,
        'seed': config.seed,
        'lr': config.learning_rate,
        'fusion_method': config.fusion_method,
        'checkpoint': checkpoint,
        'point_rank_score': _point_rank_score(config.dataset, metrics),
    }
    for key, value in metrics.items():
        row[key] = value
    return row

def _write_point_summary_csv(rows, config):
    if not rows:
        return
    os.makedirs(config.model_save_path, exist_ok=True)
    path = os.path.join(config.model_save_path, 'point_checkpoint_summary.csv')
    fieldnames = []
    for row in sorted(rows, key=lambda r: r['point_rank_score'], reverse=True):
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r['point_rank_score'], reverse=True))
    print(f"Saved point checkpoint summary: {path}")

def run_checkpoint_analyses(config, trainer, model, test_loader, es_loader, cal_loader,
                            checkpoint_paths=None):
    if checkpoint_paths is None:
        checkpoint_paths = _checkpoint_paths(config.model_save_path, config.checkpoint_filter)
    if not checkpoint_paths:
        print(f"No checkpoints found in {config.model_save_path}; skip conformal analysis.")
        return []

    all_rows = []
    polarity_rows = []
    alphas = [0.05, 0.10, 0.15, 0.20]
    is_sims = config.dataset == 'sims'
    cls_mapper = map_to_5class_sims if is_sims else map_to_7class
    cls_centers = SIMS_CLASS_CENTERS if is_sims else None

    for checkpoint_path in checkpoint_paths:
        tag = _checkpoint_tag(checkpoint_path)
        print("\n" + "=" * 70)
        print(f" FULL CHECKPOINT ANALYSIS: {tag} ")
        print("=" * 70)
        if config.seed is not None:
            seed_everything(config.seed)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        model.eval()

        test_metrics = trainer.do_test(model, test_loader, f"TEST ({tag})")
        print(f"\nTEST ({tag}) : >> " + dict_to_str(test_metrics))

        print("\n--- MC Inference ---")
        y_pred_cal, mc_std_cal, y_true_cal = trainer.do_mc_inference(model, cal_loader, k=20)
        y_pred_test, mc_std_test, y_true_test = trainer.do_mc_inference(model, test_loader, k=20)

        split_cp = SplitConformalPredictor()
        split_cp.calibrate(y_true_cal, y_pred_cal)
        adaptive_cp = MCAdaptiveConformalPredictor()
        adaptive_cp.calibrate(y_true_cal, y_pred_cal, mc_std_cal)
        boot_fn = lambda a: residual_bootstrap_interval(y_true_cal, y_pred_cal, y_pred_test, a)
        neutral_thr = NEUTRAL_THR[config.dataset]
        cal_groups = sentiment_group(y_true_cal, neutral_thr)
        test_groups = sentiment_group(y_true_test, neutral_thr)
        mondrian_cp = MondrianConformalPredictor()
        mondrian_cp.calibrate(y_true_cal, y_pred_cal, cal_groups)
        loc_scores = np.abs(np.asarray(y_true_cal).flatten() - np.asarray(y_pred_cal).flatten())
        localized_cp = LocalizedConformalPredictor()
        localized_cp.calibrate(y_true_cal, y_pred_cal, mc_std_cal, loc_scores, alpha=0.10)

        seed_mode = getattr(config, 'cp_seed_mode', False)

        print("\n--- MVE ---")
        if not seed_mode:
            mve_model = CRANEModelMVE(config).to(device)
            pretrained_dict = model.state_dict()
            mve_dict = mve_model.state_dict()
            pretrained_dict = {k: v for k, v in pretrained_dict.items()
                               if k in mve_dict and not k.startswith('var_head')}
            mve_dict.update(pretrained_dict)
            mve_model.load_state_dict(mve_dict)
            freeze_backbone(mve_model)
            trainer.do_train_mve(mve_model, es_loader, epochs=5, lr=1e-4)
            mve_mean_cal, mve_std_cal, _ = trainer.do_inference_mve(mve_model, cal_loader)
            mve_mean_test, mve_std_test, _ = trainer.do_inference_mve(mve_model, test_loader)
            mve_logvar_cal = 2 * np.log(np.maximum(mve_std_cal, 1e-8))
            mve_logvar_test = 2 * np.log(np.maximum(mve_std_test, 1e-8))
            mve_cp = MCAdaptiveConformalPredictor()
            mve_cp.calibrate(y_true_cal, mve_mean_cal, mve_std_cal)
            mve_density_cp = DensityScorePredictor()
            mve_density_cp.calibrate(y_true_cal, mve_mean_cal, mve_logvar_cal)
            dce = compute_dce(y_true_test, mve_mean_test, mve_logvar_test)
            dce_extra = {'dce_ks': dce['dce_ks'], 'dce_binned': dce['dce_binned']}
            print(f"dCE (KS): {dce['dce_ks']:.4f}")
            print(f"dCE (binned): {dce['dce_binned']:.4f}")
        else:
            print("  (skipped in cp_seed_mode)")
            mve_mean_cal = mve_std_cal = None
            mve_mean_test = mve_std_test = mve_logvar_test = None
            mve_cp = mve_density_cp = dce_extra = dce = None

        _loc_candidates = 10 if seed_mode else 30

        def _localized_interval(alpha):
            cp = LocalizedConformalPredictor(n_candidates=_loc_candidates)
            cp.calibrate(y_true_cal, y_pred_cal, mc_std_cal, loc_scores, alpha=alpha)
            return cp.predict(y_pred_test, mc_std_test, alpha)

        if seed_mode:
            summary_methods = [
                ('MC Dropout RAW', y_true_test, y_pred_test,
                 lambda a: mc_dropout_interval(y_pred_test, mc_std_test, a), None, False),
                ('Split Conformal', y_true_test, y_pred_test,
                 lambda a: split_cp.predict(y_pred_test, a), None, True),
                ('Adaptive Conformal', y_true_test, y_pred_test,
                 lambda a: adaptive_cp.predict(y_pred_test, mc_std_test, a), None, True),
                ('Mondrian Conformal', y_true_test, y_pred_test,
                 lambda a: mondrian_cp.predict(y_pred_test, test_groups, a), None, True),
                ('Localized Conformal', y_true_test, y_pred_test,
                 _localized_interval, None, True),
            ]
        else:
            summary_methods = [
                ('MC Dropout RAW', y_true_test, y_pred_test,
                 lambda a: mc_dropout_interval(y_pred_test, mc_std_test, a), None, False),
                ('Split Conformal', y_true_test, y_pred_test,
                 lambda a: split_cp.predict(y_pred_test, a), None, True),
                ('Adaptive Conformal', y_true_test, y_pred_test,
                 lambda a: adaptive_cp.predict(y_pred_test, mc_std_test, a), None, True),
                ('Mondrian Conformal', y_true_test, y_pred_test,
                 lambda a: mondrian_cp.predict(y_pred_test, test_groups, a), None, True),
                ('Localized Conformal', y_true_test, y_pred_test,
                 _localized_interval, None, True),
                ('MVE + Adaptive Conformal', y_true_test, mve_mean_test,
                 lambda a: mve_cp.predict(mve_mean_test, mve_std_test, a), dce_extra, True),
                ('MVE Density Conformal', y_true_test, mve_mean_test,
                 lambda a: mve_density_cp.predict(mve_mean_test, mve_logvar_test, a), dce_extra, True),
            ]
        raw_lo, raw_up = summary_methods[0][3](0.10)
        split_lo, split_up = summary_methods[1][3](0.10)
        adapt_lo, adapt_up = summary_methods[2][3](0.10)

        print("\n--- Comparison Table (α=0.10) ---")
        print(f"{'Method':<42} {'Coverage':>10} {'Avg Width':>10} {'Med Width':>10} {'Int Score':>10}")
        print("-" * 86)

        def _print_and_store(method, yt, yp, lo, up, alpha=0.10, extra=None):
            row = _metric_row(config.dataset, tag, test_metrics, method, yt, yp, lo, up,
                              alpha=alpha, extra=extra)
            all_rows.append(row)
            if alpha == 0.10:
                print(f"{method:<42} {row['coverage']:>10.4f} {row['avg_width']:>10.4f} "
                      f"{row['med_width']:>10.4f} {row['interval_score']:>10.4f}")

        for alpha in _alpha_levels(config):
            for method, yt, yp, interval_fn, extra, is_cp in summary_methods:
                lo, up = interval_fn(alpha)
                _print_and_store(method, yt, yp, lo, up, alpha=alpha, extra=extra)
                if getattr(config, 'write_polarity_coverage', False) and is_cp:
                    polarity_rows.extend(_polarity_rows(config.dataset, tag, method, alpha, yt, lo, up))

        print("\n--- Conditional Coverage by True-Label Bucket (Adaptive MC Dropout, α=0.10) ---")
        print(ConformalMetrics.format_conditional_bucket(
            y_pred_test, y_true_test, adapt_lo, adapt_up,
            label_range=1.0 if is_sims else 3.0))

        if not seed_mode:
            cal_sizes = [20, 40, 60, 80, 100, 140, 180, 250, 400, 600, 1000, len(y_true_cal)]
            cal_sizes = sorted(set(s for s in cal_sizes if s <= len(y_true_cal)))
            n_cal_full = len(y_true_cal)
            cal_cov_split, cal_cov_adapt, cal_w_split, cal_w_adapt, cal_n = [], [], [], [], []
            for n in cal_sizes:
                idx = np.random.RandomState(42).choice(n_cal_full, n, replace=False)
                sc_tmp = SplitConformalPredictor()
                sc_tmp.calibrate(y_true_cal[idx], y_pred_cal[idx])
                sl, su = sc_tmp.predict(y_pred_test, 0.10)
                ac_tmp = MCAdaptiveConformalPredictor()
                ac_tmp.calibrate(y_true_cal[idx], y_pred_cal[idx], mc_std_cal[idx])
                al, au = ac_tmp.predict(y_pred_test, mc_std_test, 0.10)
                cal_n.append(n)
                cal_cov_split.append(compute_coverage(y_true_test.flatten(), sl.flatten(), su.flatten()))
                cal_cov_adapt.append(compute_coverage(y_true_test.flatten(), al.flatten(), au.flatten()))
                cal_w_split.append(compute_interval_width(sl.flatten(), su.flatten())[0])
                cal_w_adapt.append(compute_interval_width(al.flatten(), au.flatten())[0])

        if not seed_mode:
            masked = {}
            if config.modality == 'both':
                print("\n--- Multimodal Uncertainty Decomposition ---")
                yp_text, std_text, _ = trainer.do_mc_inference_modality(model, cal_loader, 'text', k=20)
                yp_text_t, std_text_t, _ = trainer.do_mc_inference_modality(model, test_loader, 'text', k=20)
                cp_text = MCAdaptiveConformalPredictor()
                cp_text.calibrate(y_true_cal, yp_text, std_text)
                tl, tu = cp_text.predict(yp_text_t, std_text_t, 0.10)
                yp_audio, std_audio, _ = trainer.do_mc_inference_modality(model, cal_loader, 'audio', k=20)
                yp_audio_t, std_audio_t, _ = trainer.do_mc_inference_modality(model, test_loader, 'audio', k=20)
                cp_audio = MCAdaptiveConformalPredictor()
                cp_audio.calibrate(y_true_cal, yp_audio, std_audio)
                al, au = cp_audio.predict(yp_audio_t, std_audio_t, 0.10)
                print(f"{'Text-only':<15} {compute_coverage(y_true_test.flatten(), tl.flatten(), tu.flatten()):>10.4f} "
                      f"{compute_interval_width(tl.flatten(), tu.flatten())[0]:>10.4f} "
                      f"{compute_interval_width(tl.flatten(), tu.flatten())[1]:>10.4f}")
                print(f"{'Audio-only':<15} {compute_coverage(y_true_test.flatten(), al.flatten(), au.flatten()):>10.4f} "
                      f"{compute_interval_width(al.flatten(), au.flatten())[0]:>10.4f} "
                      f"{compute_interval_width(al.flatten(), au.flatten())[0]:>10.4f}")
                masked = {
                    'cal_textonly_mc_mean': yp_text, 'cal_textonly_mc_std': std_text,
                    'test_textonly_mc_mean': yp_text_t, 'test_textonly_mc_std': std_text_t,
                    'cal_audioonly_mc_mean': yp_audio, 'cal_audioonly_mc_std': std_audio,
                    'test_audioonly_mc_mean': yp_audio_t, 'test_audioonly_mc_std': std_audio_t,
                }

        else:
            masked = {}

        conf_t = conf_a = conf_lab = None
        if config.fusion_method == 'v2' and config.modality == 'both':
            print("\n--- UBG Learned Modality Confidence ---")
            conf_text_vals, conf_audio_vals, conf_labels = [], [], []
            model.eval()
            with torch.no_grad():
                for batch in test_loader:
                    text_inputs = batch["text_tokens"].to(device)
                    text_mask = batch["text_masks"].to(device)
                    audio_inputs = batch["audio_inputs"].to(device)
                    audio_mask = batch["audio_masks"].to(device)
                    targets = batch["targets"].to(device).view(-1, 1)
                    _, ct, ca = model(text_inputs, text_mask, audio_inputs, audio_mask)
                    conf_text_vals.append(ct.cpu().numpy())
                    conf_audio_vals.append(ca.cpu().numpy())
                    conf_labels.append(targets.cpu().numpy())
            conf_t = np.concatenate(conf_text_vals).flatten()
            conf_a = np.concatenate(conf_audio_vals).flatten()
            conf_lab = np.concatenate(conf_labels).flatten()
            print(f"  Avg conf_text={np.mean(conf_t):.4f}  Avg conf_audio={np.mean(conf_a):.4f}")
            print(f"  Corr(conf_text, conf_audio)={np.corrcoef(conf_t, conf_a)[0,1]:.4f}")

        if not seed_mode:
            print("\n--- Classification Conformal ---")
            cls_cp = ClassificationConformalPredictor(
                class_centers=cls_centers, class_mapper=cls_mapper)
            cls_cp.calibrate(y_true_cal, y_pred_cal)
            for alpha in alphas:
                pred_sets = cls_cp.predict(y_pred_test, alpha)
                metrics = classification_set_metrics(y_true_test, pred_sets, cls_mapper)
                print(f"α={alpha:.2f}:  Coverage={metrics['coverage']:.4f}  "
                      f"Avg_Set_Size={metrics['avg_set_size']:.2f}  "
                      f"Med_Set_Size={metrics['med_set_size']}")

            method_specs = [
                ('MC RAW', lambda a: mc_dropout_interval(y_pred_test, mc_std_test, a)),
                ('Split', lambda a: split_cp.predict(y_pred_test, a)),
                ('Adaptive', lambda a: adaptive_cp.predict(y_pred_test, mc_std_test, a)),
                ('Mondrian', lambda a: mondrian_cp.predict(y_pred_test, test_groups, a)),
                ('Localized', _localized_interval),
                ('MVE', lambda a: mve_cp.predict(mve_mean_test, mve_std_test, a)),
                ('MVE Density', lambda a: mve_density_cp.predict(mve_mean_test, mve_logvar_test, a)),
            ]
            cw_results = {}
            for name, interval_fn in method_specs:
                pts = {}
                for a in alphas:
                    lo, up = interval_fn(a)
                    pts[a] = (
                        compute_coverage(y_true_test.flatten(), lo.flatten(), up.flatten()),
                        compute_interval_width(lo.flatten(), up.flatten())[0],
                    )
                cw_results[name] = pts

            set_dists = {}
            for a in alphas:
                ps = cls_cp.predict(y_pred_test, a)
                set_dists[a] = classification_set_metrics(y_true_test, ps, cls_mapper)['size_distribution']
            sent_cond = conditional_coverage_by_sentiment(
                y_true_test, y_pred_test, adapt_lo, adapt_up,
                neutral_thr=NEUTRAL_THR[config.dataset])
            buck_cond = conditional_coverage_by_bucket(
                y_pred_test, y_true_test, adapt_lo, adapt_up,
                label_range=1.0 if is_sims else 3.0)

        if not seed_mode:
            viz = {
                'coverage_width': {'methods': [m[0] for m in method_specs], 'alphas': alphas, 'results': cw_results},
                'calibration_sensitivity': {
                    'n_cal': cal_n, 'split_cov': cal_cov_split, 'adapt_cov': cal_cov_adapt,
                    'split_w': cal_w_split, 'adapt_mw': cal_w_adapt,
                },
                'residuals': (
                    np.abs(y_true_cal.flatten() - y_pred_cal.flatten()),
                    np.abs(y_true_test.flatten() - y_pred_test.flatten()),
                    (split_up[0] - split_lo[0]) / 2,
                    0.10,
                ),
                'conditional_coverage': (sent_cond, buck_cond),
                'prediction_sets': (set_dists, 0.10),
                'reliability': (y_pred_test, y_true_test, adapt_up - adapt_lo, mc_std_test),
                'mve_pit': (dce['pit_values'], dce['dce_ks'], dce['dce_binned']),
            }
            if conf_t is not None:
                sent_labels = np.array(['negative' if l < 0 else 'neutral' if l == 0 else 'positive'
                                        for l in conf_lab])
                viz['ubg_confidence'] = (conf_t, conf_a, sent_labels)
                viz['ubg_width_corr'] = (conf_t, conf_a, (adapt_up - adapt_lo).flatten(), sent_labels)

            if not config.skip_figures:
                set_figures_dir(os.path.join('figures', config.dataset, 'checkpoints'),
                                config.dataset.upper(), file_tag=tag)
                save_all_figures(viz)

        det_cal, ct_cal, ca_cal = trainer.do_inference(model, cal_loader)
        det_test, ct_test, ca_test = trainer.do_inference(model, test_loader)
        ms_det = ms_mc = None
        if not seed_mode:
            ms_det = trainer.time_forward(model, test_loader, k=1)
            ms_mc = trainer.time_forward(model, test_loader, k=20)
            print(f"Forward time per sample: deterministic {ms_det:.2f} ms, MC (T=20) {ms_mc:.2f} ms")
        save_extra = {
            'cal_y': y_true_cal, 'test_y': y_true_test,
            'cal_mc_mean': y_pred_cal, 'cal_mc_std': mc_std_cal,
            'test_mc_mean': y_pred_test, 'test_mc_std': mc_std_test,
            'cal_det': det_cal, 'test_det': det_test,
            'cal_conf_t': ct_cal, 'cal_conf_a': ca_cal,
            'test_conf_t': ct_test, 'test_conf_a': ca_test,
            **masked,
        }
        if ms_det is not None:
            save_extra['time_det_ms_per_sample'] = ms_det
            save_extra['time_mc20_ms_per_sample'] = ms_mc
        if mve_mean_cal is not None:
            save_extra['cal_mve_mean'] = mve_mean_cal
            save_extra['cal_mve_std'] = mve_std_cal
            save_extra['test_mve_mean'] = mve_mean_test
            save_extra['test_mve_std'] = mve_std_test
        _save_per_sample(config.model_save_path, tag, cal_loader, test_loader, save_extra)

    summary_dir = config.model_save_path if config.skip_figures else None
    _write_summary_csv(all_rows, config.dataset, summary_dir)
    _write_polarity_csv(polarity_rows, config.dataset)
    return all_rows

def EnRun(config):
    print(f"config are as follows: \n"
          f"batch_size: {config.batch_size}, \n"
          f"fusion_method: {config.fusion_method}, \n"
          f"modality: {config.modality}, \n"
          f"dataset: {config.dataset}, \n"
          f"dropout: {config.dropout}, \n"
          f"early_stop: {config.early_stop}, \n"
          f"learning_rate: {config.learning_rate}, \n"
          f"seed: {config.seed}, \n"
          f"point_protocol: {config.point_protocol}, \n"
          f"scl_lambda: {config.scl_lambda}, \n"
          f"scl_temperature: {config.scl_temperature}, \n"
          f"scl_bin_scheme: {config.scl_bin_scheme}, \n"
          f"scl_fine_lambda: {config.scl_fine_lambda}, \n"
          f"scl_coarse_lambda: {config.scl_coarse_lambda}, \n"
          f"corr_loss_lambda: {config.corr_loss_lambda}, \n"
          f"warmup_ratio: {config.warmup_ratio}, \n"
          f"grad_accum_steps: {config.grad_accum_steps}, \n"
          f"head_only_epochs: {config.head_only_epochs}, \n"
          f"skip_figures: {config.skip_figures}, \n"
          f"checkpoint_filter: {config.checkpoint_filter}, \n"
          f"run_cp: {config.run_cp}, \n")
    if config.run_cp and config.point_protocol != 'crane':
        raise ValueError("SAGE point protocol is only for --skip_cp; use crane protocol for CP.")
    if config.seed is not None:
        seed_everything(config.seed)
    os.makedirs(config.model_save_path, exist_ok=True)
    _clear_candidate_checkpoints(config.model_save_path)
    train_loader, test_loader, es_loader, cal_loader = data_loader(
        config.batch_size, config.dataset, config.seed, config.point_protocol)
    model = CRANEModel(config).to(device)
    _freeze_training_backbones(model, config)
    trainer = EnTrainer(config)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters (PARA): {total_params}")
    count_trainable_params_by_module(model)
    lowest_eval_loss = 100
    highest_eval_acc = 0
    highest_point_rank = -1e9
    acc2, acc_hi_threshold = _checkpoint_thresholds(config.dataset)

    num_model = 0
    candidate_checkpoints = []
    point_rows = []
    epoch = 0
    best_epoch = 0
    while epoch < config.max_epochs:
        print('---------------------EPOCH: ', epoch, '--------------------')
        trainer.do_train(model, train_loader)
        epoch += 1
        eval_results = trainer.do_test(model, es_loader,"VAL")
        if eval_results['Loss']<lowest_eval_loss:
             lowest_eval_loss = eval_results['Loss']
             model_save_path_name = os.path.join(config.model_save_path, 'RH_loss.pth')
             torch.save(model.state_dict(), model_save_path_name)
             best_epoch = epoch
        if eval_results['Has0_acc_2']>=highest_eval_acc:
             highest_eval_acc = eval_results['Has0_acc_2']
             model_save_path_name_acc = os.path.join(config.model_save_path, 'RH_acc.pth')
             torch.save(model.state_dict(), model_save_path_name_acc)
        point_rank = _point_rank_score(config.dataset, eval_results)
        if point_rank >= highest_point_rank:
             highest_point_rank = point_rank
             model_save_path_name_point = os.path.join(config.model_save_path, 'RH_point_rank.pth')
             torch.save(model.state_dict(), model_save_path_name_point)
        acc_hi = eval_results.get('Mult_acc_7', eval_results.get('Mult_acc_5', 0))
        if eval_results['Has0_acc_2']>=acc2 and acc_hi>=acc_hi_threshold:
             model_save_path = os.path.join(config.model_save_path, f'acc2&7high{num_model}.pth')
             torch.save(model.state_dict(), model_save_path)
             candidate_checkpoints.append({'path': model_save_path, 'val_loss': eval_results['Loss']})
             num_model += 1
        if epoch - best_epoch >= config.early_stop:
            break
    candidate_checkpoints = _prune_candidate_checkpoints(candidate_checkpoints)

    head_only_path = os.path.join(config.model_save_path, 'RH_head_only.pth')
    if config.head_only_epochs > 0:
        source_checkpoint = os.path.join(config.model_save_path, 'RH_point_rank.pth')
        if not os.path.exists(source_checkpoint):
            source_checkpoint = os.path.join(config.model_save_path, 'RH_loss.pth')
        model.load_state_dict(torch.load(source_checkpoint, map_location=device, weights_only=True))
        _freeze_for_head_only(model)
        trainer.optimizer = None
        trainer.base_lrs = None
        trainer.global_step = 0
        trainer.warmup_steps = 0
        old_losses = (config.scl_lambda, config.scl_fine_lambda,
                      config.scl_coarse_lambda, config.corr_loss_lambda)
        config.scl_lambda = 0.0
        config.scl_fine_lambda = 0.0
        config.scl_coarse_lambda = 0.0
        config.corr_loss_lambda = 0.0
        for _ in range(config.head_only_epochs):
            trainer.do_train(model, train_loader)
        config.scl_lambda, config.scl_fine_lambda, config.scl_coarse_lambda, config.corr_loss_lambda = old_losses
        torch.save(model.state_dict(), head_only_path)

    def _test_checkpoint(checkpoint_name, checkpoint_path):
        if not _checkpoint_allowed(checkpoint_path, config.checkpoint_filter):
            return None
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        metrics = trainer.do_test(model, test_loader, "TEST")
        print('\n%s: >> ' % (f"TEST ({checkpoint_name}) ") + dict_to_str(metrics))
        point_rows.append(_point_summary_row(config, checkpoint_name, metrics))
        return metrics

    _test_checkpoint('highest val acc', os.path.join(config.model_save_path, 'RH_acc.pth'))
    _test_checkpoint('lowest val loss', os.path.join(config.model_save_path, 'RH_loss.pth'))
    _test_checkpoint('highest val point rank', os.path.join(config.model_save_path, 'RH_point_rank.pth'))
    if os.path.exists(head_only_path):
        _test_checkpoint('head-only calibration', head_only_path)
    for candidate in candidate_checkpoints:
        _test_checkpoint(os.path.basename(candidate['path']), candidate['path'])
    _write_point_summary_csv(point_rows, config)

    if config.run_cp:
        run_checkpoint_analyses(config, trainer, model, test_loader, es_loader, cal_loader)
    else:
        print("Skipping conformal analysis (--skip_cp).")
    return

