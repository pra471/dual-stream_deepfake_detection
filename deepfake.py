"""
PUBLICATION-READY DEEPFAKE DETECTOR WITH COMPLETE EVALUATION SUITE
Features:
- Dual-stream architecture with frequency analysis
- Comprehensive metrics (AUC, F1, Precision, Recall)
- Ablation studies
- Cross-dataset evaluation
- Grad-CAM visualizations
- Test-Time Augmentation (TTA)
- Model ensemble
- Learning rate scheduling
- Focal loss option
- Extensive logging and result export
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'

import json
import random
from pathlib import Path
from typing import Tuple, Dict, List
from collections import defaultdict
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torch.amp import autocast, GradScaler
import torchvision.transforms as transforms
import timm

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

# ================= CONFIG =================
class PublicationConfig:
    # Paths
    DATASET_PATH = r'c:\Users\prath\Desktop\k\Dataset'
    OUTPUT_DIR = r'c:\Users\prath\Desktop\k\publication_output'
    
    # Training
    IMG_SIZE = 224
    # Tuned for RTX 4050 6GB VRAM and 16GB RAM. Adjust upward if utilization is low.
    BATCH_SIZE = 8
    # Keep reasonable for publication; increase if you want more training later.
    NUM_EPOCHS = 12
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 1e-4
    # Ryzen 7 8C/16T; 6 workers is a safe default on Windows
    NUM_WORKERS = 6
    GRAD_ACCUM = 2
    
    # Model variants for ablation
    USE_FREQUENCY = True
    USE_ATTENTION_FUSION = True
    
    # Augmentation
    MIXUP_ALPHA = 0.4
    CUTMIX_ALPHA = 1.0
    LABEL_SMOOTHING = 0.1
    
    # Advanced training
    EMA_DECAY = 0.999
    USE_FOCAL_LOSS = False  # Set True for imbalanced datasets
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    
    # Evaluation
    USE_TTA = True  # Test-Time Augmentation
    # Slightly reduced to speed up evaluation on laptop
    TTA_ROUNDS = 3
    NUM_ENSEMBLE_MODELS = 3
    
    # Misc
    CURRENT_SEED = 42
    SAVE_GRADCAM = True
    RUN_ABLATION = True
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 5

# ================ SEEDS & DEVICE ================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(PublicationConfig.CURRENT_SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ================ FOCAL LOSS ================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, reduction='none', label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# ================ AUGMENTATIONS ================
class AdvancedAugmentation:
    @staticmethod
    def get_train_transforms(img_size=224):
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.RandomRotation(15),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2)
        ])

    @staticmethod
    def get_val_transforms(img_size=224):
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    
    @staticmethod
    def get_tta_transforms(img_size=224):
        """Test-Time Augmentation transforms"""
        return [
            transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
            transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ColorJitter(brightness=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ]),
        ]

# ================ DATASET ================
class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, split='Train', transform=None, return_path=False):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.return_path = return_path
        self.samples = []

        if split.lower() == 'val':
            # Prefer common names; stop after first match to avoid duplicates on case-insensitive filesystems
            split_dirs = ['Val', 'val', 'Validation', 'validation']
        else:
            split_dirs = [split, split.lower(), split.capitalize()]

        found = False
        for sd in split_dirs:
            class_root = self.root_dir / sd
            if class_root.exists():
                # Process the first existing split directory only to avoid double/triple counting (Windows is case-insensitive)
                for label, class_name in enumerate(['Real', 'Fake']):
                    class_dir = class_root / class_name
                    if class_dir.exists():
                        for img_path in class_dir.glob('*'):
                            if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                                self.samples.append((str(img_path), label))
                found = True
                break
        
        print(f"Loaded {split}: {len(self.samples)} images "
              f"(Fake: {sum(1 for _, l in self.samples if l == 1)}, "
              f"Real: {sum(1 for _, l in self.samples if l == 0)})")

    def __len__(self): 
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform: 
            image = self.transform(image)
        if self.return_path:
            return image, label, img_path
        return image, label

# ================ FREQUENCY BRANCH ================
class FrequencyBranch(nn.Module):
    def __init__(self, output_dim=128):
        super().__init__()
        self.high_pass = nn.Conv2d(3, 3, kernel_size=7, padding=3, bias=False)
        nn.init.constant_(self.high_pass.weight, 0)
        for c in range(3):
            self.high_pass.weight.data[c, c, 3, 3] = 4.0
            self.high_pass.weight.data[c, c, 2, 3] = -1.0
            self.high_pass.weight.data[c, c, 4, 3] = -1.0
            self.high_pass.weight.data[c, c, 3, 2] = -1.0
            self.high_pass.weight.data[c, c, 3, 4] = -1.0
        # keep the kernel fixed as a high-pass filter
        self.high_pass.weight.requires_grad_(False)
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, output_dim, 3, 1, 1, bias=False),
            nn.BatchNorm2d(output_dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
    
    def forward(self, x): 
        return self.features(self.high_pass(x)).flatten(1)

# ================ ATTENTION FUSION ================
class ResidualCrossAttentionFusion(nn.Module):
    def __init__(self, spatial_dim=1280, freq_dim=128, hidden=512, dropout=0.1):
        super().__init__()
        self.fc_spatial = nn.Linear(spatial_dim, hidden)
        self.fc_freq = nn.Linear(freq_dim, hidden)
        self.attn = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )
        self.dropout = nn.Dropout(dropout)
        self.project_out = nn.Linear(hidden, spatial_dim)
    
    def forward(self, spatial_feat, freq_feat):
        s_h = self.fc_spatial(spatial_feat)
        f_h = self.fc_freq(freq_feat)
        weight = self.attn(torch.cat([s_h, f_h], dim=1))
        fused_h = weight * s_h + (1 - weight) * f_h + s_h
        return self.project_out(self.dropout(fused_h))

# ================ MODEL ================
class PublicationDualStreamDetector(nn.Module):
    def __init__(self, num_classes=2, use_frequency=True, use_attention_fusion=True, pretrained=True):
        super().__init__()
        self.use_frequency = use_frequency
        self.use_attention_fusion = use_attention_fusion
        
        self.spatial_stream = timm.create_model('tf_efficientnetv2_l', pretrained=pretrained, num_classes=0)
        self.spatial_pool = nn.AdaptiveAvgPool2d((1, 1))
        spatial_out_dim = 1280
        
        if use_frequency:
            self.frequency_stream = FrequencyBranch(128)
            if use_attention_fusion:
                self.fusion = ResidualCrossAttentionFusion(spatial_dim=spatial_out_dim, freq_dim=128)
            else:
                # Simple concatenation baseline
                self.fusion = nn.Linear(spatial_out_dim + 128, spatial_out_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(spatial_out_dim, 512), 
            nn.ReLU(inplace=True), 
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x, return_features=False):
        s = self.spatial_pool(self.spatial_stream.forward_features(x)).flatten(1)
        
        if self.use_frequency:
            f = self.frequency_stream(x)
            if self.use_attention_fusion:
                s = self.fusion(s, f)
            else:
                s = self.fusion(torch.cat([s, f], dim=1))
        
        out = self.classifier(s)
        
        if return_features:
            return out, s
        return out

# ================ MIXUP / CUTMIX =================
def rand_bbox(size, lam):
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    bbx1, bby1 = np.clip(cx - cut_w // 2, 0, W), np.clip(cy - cut_h // 2, 0, H)
    bbx2, bby2 = np.clip(cx + cut_w // 2, 0, W), np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    return mixed_x, y, y[index], lam

def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(x.size(0)).to(x.device)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    return x, y, y[index], lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ================ EMA =================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.ema = {k: v.clone().detach() for k, v in model.state_dict().items()}
        self.decay = decay
    
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.ema[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
    
    def load_to(self, model):
        msd = model.state_dict()
        for k in msd.keys():
            if k in self.ema: 
                msd[k].copy_(self.ema[k])

    def state_dict(self):
        # return a CPU copy of EMA weights for checkpointing
        return {k: v.cpu() for k, v in self.ema.items()}

    def load_state_dict(self, state_dict):
        # load EMA weights (assume already CPU tensors)
        self.ema = {k: v.clone().detach() for k, v in state_dict.items()}

# ================ METRICS CALCULATOR =================
class MetricsCalculator:
    @staticmethod
    def calculate_all_metrics(y_true, y_pred, y_probs):
        """Calculate comprehensive metrics for publication"""
        # Safety check for empty arrays
        if len(y_true) == 0 or len(y_pred) == 0:
            return {
                'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0,
                'f1_score': 0.0, 'auc_roc': 0.0, 'specificity': 0.0,
                'true_positives': 0, 'true_negatives': 0,
                'false_positives': 0, 'false_negatives': 0
            }, np.array([[0, 0], [0, 0]])

        metrics = {
            'accuracy': accuracy_score(y_true, y_pred) * 100,
            'precision': precision_score(y_true, y_pred, average='binary', zero_division=0) * 100,
            'recall': recall_score(y_true, y_pred, average='binary', zero_division=0) * 100,
            'f1_score': f1_score(y_true, y_pred, average='binary', zero_division=0) * 100,
            'auc_roc': roc_auc_score(y_true, y_probs) * 100 if len(np.unique(y_true)) > 1 else 0.0,
        }

        # Per-class metrics
        cm = confusion_matrix(y_true, y_pred)
        # handle possible shapes for degenerate cases
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = int(cm[0, 0]) if cm.shape[0] > 0 and cm.shape[1] > 0 else 0
            fp = int(cm[0, 1]) if cm.shape[0] > 0 and cm.shape[1] > 1 else 0
            fn = int(cm[1, 0]) if cm.shape[0] > 1 and cm.shape[1] > 0 else 0
            tp = int(cm[1, 1]) if cm.shape[0] > 1 and cm.shape[1] > 1 else 0

        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        metrics['specificity'] = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0

        return metrics, cm
    
    @staticmethod
    def plot_confusion_matrix(cm, save_path, title='Confusion Matrix'):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Real', 'Fake'],
                    yticklabels=['Real', 'Fake'])
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    @staticmethod
    def plot_roc_curve(y_true, y_probs, save_path, title='ROC Curve'):
        """Plot and save ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        auc = roc_auc_score(y_true, y_probs)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

# ================ GRAD-CAM ================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        def forward_hook(module, input, output):
            self.activations = output
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)
    
    def generate(self, input_image, target_class=None):
        self.model.eval()
        output = self.model(input_image)
        if target_class is None:
            target_class = output.argmax(dim=1)
        # Ensure batch size 1 for clarity
        assert input_image.size(0) == 1, "GradCAM.generate expects batch size of 1"

        self.model.zero_grad()
        # Gather the logit for the target class of the first sample
        target_logit = output[0, target_class.item()]
        target_logit.backward(retain_graph=True)

        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])

        activations = self.activations.clone()
        for i in range(activations.shape[1]):
            activations[:, i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = torch.clamp(heatmap, min=0)
        maxv = torch.max(heatmap)
        heatmap = heatmap / (maxv + 1e-8)
        return heatmap.cpu().detach().numpy()

# ================ TRAINER =================
class PublicationTrainer:
    def __init__(self, cfg: PublicationConfig, model_name='main'):
        self.cfg = cfg
        self.model_name = model_name
        self.output_dir = Path(cfg.OUTPUT_DIR) / model_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Model (robust pretrained fallback for offline environments)
        try:
            model = PublicationDualStreamDetector(
                pretrained=True, 
                use_frequency=cfg.USE_FREQUENCY,
                use_attention_fusion=cfg.USE_ATTENTION_FUSION
            )
        except Exception as e:
            print(f"⚠️ Could not load pretrained weights ({e}). Falling back to pretrained=False.")
            model = PublicationDualStreamDetector(
                pretrained=False, 
                use_frequency=cfg.USE_FREQUENCY,
                use_attention_fusion=cfg.USE_ATTENTION_FUSION
            )
        model = model.to(device)
        
        if torch.cuda.device_count() > 1:
            print(f"🚀 Using {torch.cuda.device_count()} GPUs")
            model = nn.DataParallel(model)
        self.model = model
        
        # Optimizer & Scheduler
        self.opt = optim.AdamW(
            self.model.parameters(), 
            lr=cfg.LEARNING_RATE, 
            weight_decay=cfg.WEIGHT_DECAY
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.opt, T_0=10, T_mult=2
        )
        
        # Loss
        if cfg.USE_FOCAL_LOSS:
            self.criterion = FocalLoss(
                alpha=cfg.FOCAL_ALPHA, 
                gamma=cfg.FOCAL_GAMMA,
                label_smoothing=cfg.LABEL_SMOOTHING
            )
        else:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)

        # AMP scaler enabled only when CUDA is available
        self.scaler = GradScaler(enabled=(device == 'cuda'))
        self.ema = ModelEMA(self.model, decay=cfg.EMA_DECAY)
        
        self.best_val_acc = 0.0
        self.best_f1 = 0.0
        self.history = defaultdict(list)
        self.start_epoch = 0
    
    def train_epoch(self, train_loader, epoch):
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0
        self.opt.zero_grad()
        
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), 
                   desc=f"[{self.model_name}] Epoch {epoch+1}")
        
        for step, (imgs, labels) in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            
            # Random mixup or cutmix
            use_cutmix = np.random.rand() < 0.5
            imgs_m, y_a, y_b, lam = (cutmix_data if use_cutmix else mixup_data)(
                imgs.clone(), labels
            )
            
            with autocast(device_type=('cuda' if device == 'cuda' else 'cpu'), enabled=(device == 'cuda')):
                out = self.model(imgs_m)
                loss = mixup_criterion(self.criterion, out, y_a, y_b, lam)
            
            self.scaler.scale(loss).backward()
            
            if (step + 1) % self.cfg.GRAD_ACCUM == 0 or (step + 1) == len(train_loader):
                self.scaler.step(self.opt)
                self.scaler.update()
                self.opt.zero_grad()
            
            running_loss += loss.item() * imgs.size(0)
            _, preds = out.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            self.ema.update(self.model)
            
            if (step + 1) % 100 == 0:
                pbar.set_postfix({'loss': f'{running_loss/total:.4f}'})
        
        self.scheduler.step()
        
        train_loss = running_loss / total if total else 0.0
        train_acc = correct / total * 100 if total else 0.0
        
        return train_loss, train_acc

    def save_checkpoint(self, epoch: int):
        """Save a full checkpoint including optimizer, scheduler, scaler, EMA and history."""
        base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        ckpt = {
            'epoch': epoch,
            'model_state': base_model.state_dict(),
            'optimizer_state': self.opt.state_dict(),
            'scheduler_state': self.scheduler.state_dict() if self.scheduler is not None else None,
            'scaler_state': self.scaler.state_dict() if hasattr(self.scaler, 'state_dict') else None,
            'ema_state': self.ema.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_f1': self.best_f1,
            'history': dict(self.history)
        }
        torch.save(ckpt, self.output_dir / 'last_checkpoint.pth')

    def load_checkpoint(self, ckpt_path: Path, load_optimizer=True, map_location=None):
        """Load checkpoint and restore model, optimizer, scheduler, scaler, ema, and history."""
        if map_location is None:
            map_location = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        ckpt = torch.load(ckpt_path, map_location=map_location)
        base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        base_model.load_state_dict(ckpt['model_state'])

        if load_optimizer and 'optimizer_state' in ckpt and ckpt['optimizer_state'] is not None:
            try:
                self.opt.load_state_dict(ckpt['optimizer_state'])
            except Exception:
                # optimizer state may reference tensors on different devices; move to current device
                for state in ckpt['optimizer_state'].get('state', {}).values():
                    for k, v in list(state.items()):
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(map_location)
                self.opt.load_state_dict(ckpt['optimizer_state'])

        if 'scheduler_state' in ckpt and ckpt['scheduler_state'] is not None:
            try:
                self.scheduler.load_state_dict(ckpt['scheduler_state'])
            except Exception:
                pass

        if 'scaler_state' in ckpt and ckpt['scaler_state'] is not None and hasattr(self.scaler, 'load_state_dict'):
            try:
                self.scaler.load_state_dict(ckpt['scaler_state'])
            except Exception:
                pass

        if 'ema_state' in ckpt and ckpt['ema_state'] is not None:
            try:
                self.ema.load_state_dict(ckpt['ema_state'])
            except Exception:
                pass

        self.best_val_acc = ckpt.get('best_val_acc', self.best_val_acc)
        self.best_f1 = ckpt.get('best_f1', self.best_f1)
        hist = ckpt.get('history', None)
        if hist is not None:
            self.history = defaultdict(list, hist)
        self.start_epoch = ckpt.get('epoch', 0) + 1
    
    def validate(self, val_loader, use_tta=False):
        # Safety check for empty loader
        try:
            loader_len = len(val_loader)
        except Exception:
            # Some iterables/dataloaders may not implement __len__
            loader_len = None

        if loader_len == 0:
            print("⚠️ Warning: Validation loader is empty!")
            return {
                'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0,
                'f1_score': 0.0, 'auc_roc': 0.0, 'specificity': 0.0,
                'true_positives': 0, 'true_negatives': 0,
                'false_positives': 0, 'false_negatives': 0
            }, np.array([[0, 0], [0, 0]]), [], []

        self.model.eval()
        all_preds, all_labels, all_probs = [], [], []
        val_loss_total, val_count = 0.0, 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                # batch may be (img, label) or (img, label, path)
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    imgs, labels = batch[0], batch[1]
                else:
                    imgs, labels = batch
                imgs, labels = imgs.to(device), labels.to(device)

                if use_tta and self.cfg.USE_TTA:
                    # Real TTA: identity + horizontal flip
                    variants = [imgs, torch.flip(imgs, dims=[3])]
                    probs_list = []
                    logits_list = []
                    for v in variants:
                        with autocast(device_type=('cuda' if device == 'cuda' else 'cpu'), enabled=(device == 'cuda')):
                            logits_v = self.model(v)
                        logits_list.append(logits_v)
                        probs_list.append(torch.softmax(logits_v, dim=1))
                    out = torch.stack(probs_list, dim=0).mean(0)
                    logits_for_loss = torch.stack(logits_list, dim=0).mean(0)
                    val_loss_batch = self.criterion(logits_for_loss, labels)
                else:
                    with autocast(device_type=('cuda' if device == 'cuda' else 'cpu'), enabled=(device == 'cuda')):
                        logits = self.model(imgs)
                    val_loss_batch = self.criterion(logits, labels)
                    out = torch.softmax(logits, dim=1)

                probs = out[:, 1].cpu().numpy()
                preds = out.argmax(1).cpu().numpy()

                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
                val_loss_total += val_loss_batch.item() * labels.size(0)
                val_count += labels.size(0)

        metrics, cm = MetricsCalculator.calculate_all_metrics(
            all_labels, all_preds, all_probs
        )

        val_loss = (val_loss_total / val_count) if val_count else 0.0
        return metrics, cm, all_labels, all_probs, val_loss
    
    def train(self, train_loader, val_loader):
        print(f"\n{'='*60}")
        print(f"Training Model: {self.model_name}")
        print(f"{'='*60}\n")
        # Attempt to resume from last checkpoint if present
        ckpt_path = self.output_dir / 'last_checkpoint.pth'
        if ckpt_path.exists():
            print(f"🔁 Found checkpoint {ckpt_path}, resuming training...")
            try:
                self.load_checkpoint(ckpt_path)
                print(f"✅ Resumed from epoch {self.start_epoch}")
            except Exception as e:
                print(f"⚠️ Failed to load checkpoint: {e}. Starting from scratch.")

        epochs_no_improve = 0
        best_metric_for_patience = -float('inf')

        for epoch in range(self.start_epoch, self.cfg.NUM_EPOCHS):
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # Validate with EMA weights
            self.ema.load_to(self.model)
            metrics, cm, _, _, val_loss = self.validate(val_loader)
            
            # Log metrics
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(metrics['accuracy'])
            self.history['val_f1'].append(metrics['f1_score'])
            self.history['val_auc'].append(metrics['auc_roc'])
            self.history.setdefault('val_loss', []).append(val_loss)
            
            print(f"\nEpoch {epoch+1}/{self.cfg.NUM_EPOCHS}")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {metrics['accuracy']:.2f}% | F1: {metrics['f1_score']:.2f}% | AUC: {metrics['auc_roc']:.2f}%")
            
            # Save best model
            if metrics['f1_score'] > self.best_f1:
                self.best_f1 = metrics['f1_score']
                self.best_val_acc = metrics['accuracy']
                base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
                torch.save(base_model.state_dict(), self.output_dir / 'best_model.pth')
                print(f"🏆 New best model saved! F1: {metrics['f1_score']:.2f}%")
                epochs_no_improve = 0
                best_metric_for_patience = self.best_f1
            else:
                epochs_no_improve += 1
                print(f"No improvement for {epochs_no_improve} epoch(s) (patience {self.cfg.EARLY_STOPPING_PATIENCE})")
                if epochs_no_improve >= self.cfg.EARLY_STOPPING_PATIENCE:
                    print("⏹ Early stopping triggered.")
                    break
            # Save a full checkpoint at the end of each epoch so we can resume later
            try:
                self.save_checkpoint(epoch)
            except Exception as e:
                print(f"⚠️ Failed to save checkpoint: {e}")
            
            torch.cuda.empty_cache()
        
        # Save training history
        with open(self.output_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        return self.best_val_acc, self.best_f1
    
    def final_evaluation(self, test_loader):
        """Comprehensive evaluation on test set"""
        print(f"\n{'='*60}")
        print(f"Final Evaluation: {self.model_name}")
        print(f"{'='*60}\n")
        
        # Load best model
        base_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        base_model.load_state_dict(torch.load(self.output_dir / 'best_model.pth'))
        
        # Evaluate with TTA
        metrics, cm, y_true, y_probs, _ = self.validate(test_loader, use_tta=True)
        
        # Save metrics
        with open(self.output_dir / 'test_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Plot confusion matrix
        MetricsCalculator.plot_confusion_matrix(
            cm, 
            self.output_dir / 'confusion_matrix.png',
            title=f'{self.model_name} - Confusion Matrix'
        )
        
        # Plot ROC curve
        MetricsCalculator.plot_roc_curve(
            y_true, 
            y_probs,
            self.output_dir / 'roc_curve.png',
            title=f'{self.model_name} - ROC Curve'
        )
        
        # Print classification report
        y_pred = [1 if p > 0.5 else 0 for p in y_probs]
        report = classification_report(y_true, y_pred, target_names=['Real', 'Fake'])
        
        with open(self.output_dir / 'classification_report.txt', 'w') as f:
            f.write(report)
        
        print("\nTest Set Metrics:")
        print(f"Accuracy: {metrics['accuracy']:.2f}%")
        print(f"Precision: {metrics['precision']:.2f}%")
        print(f"Recall: {metrics['recall']:.2f}%")
        print(f"F1-Score: {metrics['f1_score']:.2f}%")
        print(f"AUC-ROC: {metrics['auc_roc']:.2f}%")
        print(f"\n{report}")

        # Optional: Grad-CAM visualizations
        if self.cfg.SAVE_GRADCAM:
            try:
                # Select a deep conv layer robustly across timm EfficientNetV2 variants
                def select_cam_target_layer(spatial_stream):
                    try:
                        last_stage = spatial_stream.blocks[-1]
                        # If it's a stage (Sequential), take its last block
                        if isinstance(last_stage, nn.Sequential):
                            last_block = last_stage[-1]
                        else:
                            last_block = last_stage
                        # Try common conv attribute names across EfficientNet blocks
                        for attr in ['conv_pwl', 'conv_pw', 'conv3', 'conv2', 'conv']:
                            if hasattr(last_block, attr):
                                layer = getattr(last_block, attr)
                                if isinstance(layer, nn.Conv2d):
                                    return layer
                                # If it's a container, search inside for the last Conv2d
                                last_conv = None
                                for m in layer.modules():
                                    if isinstance(m, nn.Conv2d):
                                        last_conv = m
                                if last_conv is not None:
                                    return last_conv
                    except Exception:
                        pass
                    # Fallbacks: conv_head or last Conv2d in the stream
                    if hasattr(spatial_stream, 'conv_head'):
                        ch = spatial_stream.conv_head
                        if isinstance(ch, nn.Conv2d):
                            return ch
                        last_conv = None
                        for m in ch.modules():
                            if isinstance(m, nn.Conv2d):
                                last_conv = m
                        if last_conv is not None:
                            return last_conv
                    # Ultimate fallback: walk modules and pick the last Conv2d
                    last_conv = None
                    for m in spatial_stream.modules():
                        if isinstance(m, nn.Conv2d):
                            last_conv = m
                    return last_conv

                target_layer = select_cam_target_layer(base_model.spatial_stream)
                if target_layer is None:
                    raise RuntimeError("Could not find a Conv2d layer for Grad-CAM")
                cam = GradCAM(base_model, target_layer)
                # sample a few test images
                out_cam_dir = Path(self.output_dir) / 'gradcam'
                out_cam_dir.mkdir(exist_ok=True)
                saved = 0
                for batch in test_loader:
                    if isinstance(batch, (list, tuple)):
                        imgs = batch[0]
                        paths = None
                        if len(batch) >= 3:
                            paths = batch[2]
                    else:
                        imgs = batch
                        paths = None
                    for i in range(imgs.size(0)):
                        if saved >= 8:
                            break
                        img = imgs[i:i+1].to(device)
                        # enforce batch size 1 inside generator
                        heatmap = cam.generate(img)
                        # overlay heatmap onto a denormalized image for readability
                        np_img = imgs[i].cpu().numpy().transpose(1, 2, 0)
                        np_img = (np_img * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406]))
                        np_img = np.clip(np_img, 0, 1)
                        plt.figure(figsize=(4,4))
                        plt.imshow(np_img)
                        plt.imshow(heatmap, cmap='jet', alpha=0.4)
                        plt.axis('off')
                        name = f'cam_{saved}.png' if not paths else f"cam_{Path(paths[i]).stem}.png"
                        plt.savefig(out_cam_dir / name, bbox_inches='tight', pad_inches=0)
                        plt.close()
                        saved += 1
                    if saved >= 8:
                        break
                print(f"Saved {saved} Grad-CAM heatmaps to {out_cam_dir}")
            except Exception as e:
                print(f"Grad-CAM generation skipped due to error: {e}")

        return metrics

# ================ ABLATION STUDIES =================
class AblationStudy:
    def __init__(self, cfg: PublicationConfig):
        self.cfg = cfg
        self.results = {}
    
    def run_all(self, train_loader, val_loader, test_loader):
        """Run complete ablation study"""
        print("\n" + "="*80)
        print("STARTING ABLATION STUDIES")
        print("="*80 + "\n")
        
        ablation_configs = [
            ('baseline_spatial_only', False, False),
            ('spatial_with_frequency', True, False),
            ('full_model', True, True),
        ]
        
        for name, use_freq, use_attn in ablation_configs:
            print(f"\n{'='*80}")
            print(f"Ablation: {name}")
            print(f"Use Frequency: {use_freq}, Use Attention: {use_attn}")
            print("="*80 + "\n")
            
            # Temporarily modify config
            original_freq = self.cfg.USE_FREQUENCY
            original_attn = self.cfg.USE_ATTENTION_FUSION
            
            self.cfg.USE_FREQUENCY = use_freq
            self.cfg.USE_ATTENTION_FUSION = use_attn
            
            # Train model
            trainer = PublicationTrainer(self.cfg, model_name=name)
            val_acc, val_f1 = trainer.train(train_loader, val_loader)
            test_metrics = trainer.final_evaluation(test_loader)
            
            self.results[name] = {
                'val_acc': val_acc,
                'val_f1': val_f1,
                'test_metrics': test_metrics,
                'config': {
                    'use_frequency': use_freq,
                    'use_attention': use_attn
                }
            }
            
            # Restore original config
            self.cfg.USE_FREQUENCY = original_freq
            self.cfg.USE_ATTENTION_FUSION = original_attn
        
        # Save ablation results
        self.save_results()
        self.plot_comparison()
        
        return self.results
    
    def save_results(self):
        """Save ablation study results"""
        output_path = Path(self.cfg.OUTPUT_DIR) / 'ablation_results.json'
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\n✅ Ablation results saved to {output_path}")
    
    def plot_comparison(self):
        """Plot comparison of ablation studies"""
        models = list(self.results.keys())
        accuracies = [self.results[m]['test_metrics']['accuracy'] for m in models]
        f1_scores = [self.results[m]['test_metrics']['f1_score'] for m in models]
        aucs = [self.results[m]['test_metrics']['auc_roc'] for m in models]
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Accuracy comparison
        axes[0].bar(models, accuracies, color='skyblue')
        axes[0].set_ylabel('Accuracy (%)')
        axes[0].set_title('Test Accuracy Comparison')
        axes[0].tick_params(axis='x', rotation=45)
        
        # F1-Score comparison
        axes[1].bar(models, f1_scores, color='lightcoral')
        axes[1].set_ylabel('F1-Score (%)')
        axes[1].set_title('Test F1-Score Comparison')
        axes[1].tick_params(axis='x', rotation=45)
        
        # AUC comparison
        axes[2].bar(models, aucs, color='lightgreen')
        axes[2].set_ylabel('AUC-ROC (%)')
        axes[2].set_title('Test AUC-ROC Comparison')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(Path(self.cfg.OUTPUT_DIR) / 'ablation_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()

# ================ ENSEMBLE MODEL =================
class EnsemblePredictor:
    def __init__(self, cfg: PublicationConfig, num_models=3):
        self.cfg = cfg
        self.num_models = num_models
        self.models = []
        
    def train_ensemble(self, train_loader, val_loader):
        """Train multiple models with different seeds"""
        print("\n" + "="*80)
        print(f"TRAINING ENSEMBLE OF {self.num_models} MODELS")
        print("="*80 + "\n")
        
        ensemble_results = []
        
        for i in range(self.num_models):
            print(f"\n{'='*60}")
            print(f"Training Ensemble Model {i+1}/{self.num_models}")
            print(f"{'='*60}\n")
            
            # Set different seed for each model
            seed = self.cfg.CURRENT_SEED + i * 100
            set_seed(seed)
            
            trainer = PublicationTrainer(self.cfg, model_name=f'ensemble_model_{i+1}')
            val_acc, val_f1 = trainer.train(train_loader, val_loader)
            
            # Load best model
            model = PublicationDualStreamDetector(
                pretrained=False,
                use_frequency=self.cfg.USE_FREQUENCY,
                use_attention_fusion=self.cfg.USE_ATTENTION_FUSION
            )
            model.load_state_dict(
                torch.load(Path(self.cfg.OUTPUT_DIR) / f'ensemble_model_{i+1}' / 'best_model.pth')
            )
            model = model.to(device).eval()
            
            self.models.append(model)
            ensemble_results.append({'val_acc': val_acc, 'val_f1': val_f1})
        
        # Save ensemble info
        with open(Path(self.cfg.OUTPUT_DIR) / 'ensemble_info.json', 'w') as f:
            json.dump(ensemble_results, f, indent=2)
        
        return self.models
    
    def predict_ensemble(self, test_loader):
        """Make predictions using ensemble"""
        print("\n" + "="*80)
        print("ENSEMBLE EVALUATION")
        print("="*80 + "\n")
        
        all_labels = []
        all_ensemble_probs = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Ensemble Prediction"):
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    imgs, labels = batch[0], batch[1]
                else:
                    imgs, labels = batch
                imgs = imgs.to(device)
                
                # Collect predictions from all models
                model_probs = []
                for model in self.models:
                    with autocast(device_type=('cuda' if device == 'cuda' else 'cpu'), enabled=(device == 'cuda')):
                        out = model(imgs)
                    probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                    model_probs.append(probs)
                
                # Average predictions
                ensemble_probs = np.mean(model_probs, axis=0)
                
                all_ensemble_probs.extend(ensemble_probs)
                all_labels.extend(labels.numpy())
        
        # Calculate metrics
        ensemble_preds = [1 if p > 0.5 else 0 for p in all_ensemble_probs]
        metrics, cm = MetricsCalculator.calculate_all_metrics(
            all_labels, ensemble_preds, all_ensemble_probs
        )
        
        # Save results
        output_dir = Path(self.cfg.OUTPUT_DIR) / 'ensemble_results'
        output_dir.mkdir(exist_ok=True)
        
        with open(output_dir / 'ensemble_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        MetricsCalculator.plot_confusion_matrix(
            cm, output_dir / 'ensemble_confusion_matrix.png',
            title='Ensemble Model - Confusion Matrix'
        )
        
        MetricsCalculator.plot_roc_curve(
            all_labels, all_ensemble_probs,
            output_dir / 'ensemble_roc_curve.png',
            title='Ensemble Model - ROC Curve'
        )
        
        print("\nEnsemble Test Metrics:")
        print(f"Accuracy: {metrics['accuracy']:.2f}%")
        print(f"Precision: {metrics['precision']:.2f}%")
        print(f"Recall: {metrics['recall']:.2f}%")
        print(f"F1-Score: {metrics['f1_score']:.2f}%")
        print(f"AUC-ROC: {metrics['auc_roc']:.2f}%")
        
        return metrics

# ================ DATA LOADERS =================
def prepare_dataloaders(cfg: PublicationConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Prepare train, validation, and test dataloaders"""
    
    # Load datasets
    train_dataset = DeepfakeDataset(
        cfg.DATASET_PATH, 
        split='Train', 
        transform=AdvancedAugmentation.get_train_transforms(cfg.IMG_SIZE)
    )
    
    val_dataset = DeepfakeDataset(
        cfg.DATASET_PATH, 
        split='Val', 
        transform=AdvancedAugmentation.get_val_transforms(cfg.IMG_SIZE),
        return_path=True
    )
    
    test_dataset = DeepfakeDataset(
        cfg.DATASET_PATH, 
        split='Test', 
        transform=AdvancedAugmentation.get_val_transforms(cfg.IMG_SIZE),
        return_path=True
    )
    
    # Handle missing validation/test sets
    if len(val_dataset) == 0 and len(test_dataset) == 0:
        print("⚠ No validation or test folders found -> creating splits from Train (80/10/10)")
        indices = np.arange(len(train_dataset))
        labels = [train_dataset.samples[i][1] for i in indices]
        
        # Train/temp split (80/20)
        train_idx, temp_idx = train_test_split(
            indices, test_size=0.2, stratify=labels, random_state=cfg.CURRENT_SEED
        )
        
        # Temp -> Val/Test split (10/10)
        temp_labels = [labels[i] for i in temp_idx]
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=0.5, stratify=temp_labels, random_state=cfg.CURRENT_SEED
        )
        
        train_loader = DataLoader(
            Subset(train_dataset, train_idx),
            batch_size=cfg.BATCH_SIZE, shuffle=True,
            num_workers=cfg.NUM_WORKERS, pin_memory=True, prefetch_factor=2
        )
        
        val_loader = DataLoader(
            Subset(train_dataset, val_idx),
            batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, pin_memory=True
        )
        
        test_loader = DataLoader(
            Subset(train_dataset, test_idx),
            batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, pin_memory=True
        )
        
    elif len(test_dataset) == 0:
        print("⚠ No test folder found -> splitting validation (50/50)")
        indices = np.arange(len(val_dataset))
        labels = [val_dataset.samples[i][1] for i in indices]
        val_idx, test_idx = train_test_split(
            indices, test_size=0.5, stratify=labels, random_state=cfg.CURRENT_SEED
        )
        
        train_loader = DataLoader(
            train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True,
            num_workers=cfg.NUM_WORKERS, pin_memory=True, prefetch_factor=2
        )
        
        val_loader = DataLoader(
            Subset(val_dataset, val_idx),
            batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, pin_memory=True
        )
        
        test_loader = DataLoader(
            Subset(val_dataset, test_idx),
            batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, pin_memory=True
        )
    else:
        # All datasets available
        train_loader = DataLoader(
            train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True,
            num_workers=cfg.NUM_WORKERS, pin_memory=True, prefetch_factor=2
        )
        
        val_loader = DataLoader(
            val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, pin_memory=True
        )
        
        test_loader = DataLoader(
            test_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, pin_memory=True
        )
    
    return train_loader, val_loader, test_loader

# ================ VISUALIZATION UTILITIES =================
def plot_training_curves(history_path, output_path):
    """Plot training curves from history"""
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Acc')
    axes[0, 1].plot(history['val_acc'], label='Val Acc')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # F1-Score
    axes[1, 0].plot(history['val_f1'], label='Val F1', color='green')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1-Score (%)')
    axes[1, 0].set_title('F1-Score')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # AUC-ROC
    axes[1, 1].plot(history['val_auc'], label='Val AUC', color='purple')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('AUC-ROC (%)')
    axes[1, 1].set_title('AUC-ROC')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# ================ GENERATE PUBLICATION REPORT =================
def generate_publication_report(cfg: PublicationConfig):
    """Generate comprehensive report for publication"""
    output_dir = Path(cfg.OUTPUT_DIR)
    
    report = []
    report.append("="*80)
    report.append("PUBLICATION-READY DEEPFAKE DETECTION - COMPREHENSIVE REPORT")
    report.append("="*80)
    report.append("")
    
    # System info
    report.append("SYSTEM CONFIGURATION")
    report.append("-"*80)
    report.append(f"Device: {device}")
    report.append(f"GPU Count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            report.append(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    report.append("")
    
    # Training configuration
    report.append("TRAINING CONFIGURATION")
    report.append("-"*80)
    report.append(f"Image Size: {cfg.IMG_SIZE}")
    report.append(f"Batch Size: {cfg.BATCH_SIZE}")
    report.append(f"Epochs: {cfg.NUM_EPOCHS}")
    report.append(f"Learning Rate: {cfg.LEARNING_RATE}")
    report.append(f"Weight Decay: {cfg.WEIGHT_DECAY}")
    report.append(f"Use Frequency Branch: {cfg.USE_FREQUENCY}")
    report.append(f"Use Attention Fusion: {cfg.USE_ATTENTION_FUSION}")
    report.append(f"Mixup Alpha: {cfg.MIXUP_ALPHA}")
    report.append(f"CutMix Alpha: {cfg.CUTMIX_ALPHA}")
    report.append(f"Label Smoothing: {cfg.LABEL_SMOOTHING}")
    report.append(f"EMA Decay: {cfg.EMA_DECAY}")
    report.append(f"Test-Time Augmentation: {cfg.USE_TTA}")
    report.append("")
    
    # Main model results
    main_metrics_path = output_dir / 'main' / 'test_metrics.json'
    if main_metrics_path.exists():
        with open(main_metrics_path, 'r') as f:
            main_metrics = json.load(f)
        
        report.append("MAIN MODEL PERFORMANCE")
        report.append("-"*80)
        report.append(f"Accuracy: {main_metrics['accuracy']:.2f}%")
        report.append(f"Precision: {main_metrics['precision']:.2f}%")
        report.append(f"Recall: {main_metrics['recall']:.2f}%")
        report.append(f"F1-Score: {main_metrics['f1_score']:.2f}%")
        report.append(f"AUC-ROC: {main_metrics['auc_roc']:.2f}%")
        report.append(f"Specificity: {main_metrics['specificity']:.2f}%")
        report.append("")
    
    # Ablation results
    ablation_path = output_dir / 'ablation_results.json'
    if ablation_path.exists():
        with open(ablation_path, 'r') as f:
            ablation_results = json.load(f)
        
        report.append("ABLATION STUDY RESULTS")
        report.append("-"*80)
        for model_name, results in ablation_results.items():
            report.append(f"\n{model_name}:")
            report.append(f"  Accuracy: {results['test_metrics']['accuracy']:.2f}%")
            report.append(f"  F1-Score: {results['test_metrics']['f1_score']:.2f}%")
            report.append(f"  AUC-ROC: {results['test_metrics']['auc_roc']:.2f}%")
        report.append("")
    
    # Ensemble results
    ensemble_metrics_path = output_dir / 'ensemble_results' / 'ensemble_metrics.json'
    if ensemble_metrics_path.exists():
        with open(ensemble_metrics_path, 'r') as f:
            ensemble_metrics = json.load(f)
        
        report.append("ENSEMBLE MODEL PERFORMANCE")
        report.append("-"*80)
        report.append(f"Accuracy: {ensemble_metrics['accuracy']:.2f}%")
        report.append(f"Precision: {ensemble_metrics['precision']:.2f}%")
        report.append(f"Recall: {ensemble_metrics['recall']:.2f}%")
        report.append(f"F1-Score: {ensemble_metrics['f1_score']:.2f}%")
        report.append(f"AUC-ROC: {ensemble_metrics['auc_roc']:.2f}%")
        report.append("")
    
    report.append("="*80)
    report.append("END OF REPORT")
    report.append("="*80)
    
    # Save report
    report_text = "\n".join(report)
    with open(output_dir / 'PUBLICATION_REPORT.txt', 'w') as f:
        f.write(report_text)
    
    print("\n" + report_text)
    print(f"\n✅ Publication report saved to {output_dir / 'PUBLICATION_REPORT.txt'}")

# ================ MAIN EXECUTION =================
def main():
    cfg = PublicationConfig
    
    print("\n" + "="*80)
    print("PUBLICATION-READY DEEPFAKE DETECTOR")
    print("="*80)
    print(f"\nDevice: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"GPU Count: {torch.cuda.device_count()}")
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Prepare data
    print("\n" + "="*80)
    print("PREPARING DATA")
    print("="*80 + "\n")
    train_loader, val_loader, test_loader = prepare_dataloaders(cfg)
    
    # Train main model
    print("\n" + "="*80)
    print("TRAINING MAIN MODEL")
    print("="*80 + "\n")
    main_trainer = PublicationTrainer(cfg, model_name='main')
    main_trainer.train(train_loader, val_loader)
    main_metrics = main_trainer.final_evaluation(test_loader)
    
    # Plot training curves
    plot_training_curves(
        Path(cfg.OUTPUT_DIR) / 'main' / 'training_history.json',
        Path(cfg.OUTPUT_DIR) / 'main' / 'training_curves.png'
    )
    
    # Run ablation studies
    if cfg.RUN_ABLATION:
        ablation = AblationStudy(cfg)
        ablation.run_all(train_loader, val_loader, test_loader)
    
    # Train ensemble
    ensemble = EnsemblePredictor(cfg, num_models=cfg.NUM_ENSEMBLE_MODELS)
    ensemble.train_ensemble(train_loader, val_loader)
    ensemble.predict_ensemble(test_loader)
    
    # Generate final report
    generate_publication_report(cfg)
    
    print("\n" + "="*80)
    print("✅ ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\nResults saved to: {cfg.OUTPUT_DIR}")
    print("\nKey outputs:")
    print("  - Main model: main/best_model.pth")
    print("  - Test metrics: main/test_metrics.json")
    print("  - Confusion matrix: main/confusion_matrix.png")
    print("  - ROC curve: main/roc_curve.png")
    print("  - Training curves: main/training_curves.png")
    print("  - Ablation results: ablation_results.json")
    print("  - Ablation comparison: ablation_comparison.png")
    print("  - Ensemble results: ensemble_results/")
    print("  - Publication report: PUBLICATION_REPORT.txt")
    print("\n" + "="*80)

if __name__ == '__main__':
    main()