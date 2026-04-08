import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import argparse
from tqdm import tqdm
from pathlib import Path

from model.u_mamba import UMambaBot, UMambaEnc
from datasets.polyp_dataset import create_dataloaders



class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        bce = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class DiceCELoss(nn.Module):
    def __init__(self, use_focal=False, focal_alpha=0.75, focal_gamma=2.0, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
        self.use_focal = use_focal
        if use_focal:
            self.cls_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.cls_loss = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        pred_sigmoid = torch.sigmoid(pred)
        pred_flat = pred_sigmoid.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        # 防止除零错误
        dice = 1 - (2. * intersection + self.smooth) / (union + self.smooth)
        cls = self.cls_loss(pred, target)
        return cls + dice


class DiceScore(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = (torch.sigmoid(pred) > 0.5).float()
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        # 确保dice值在合理范围内
        return torch.clamp(dice, 0.0, 1.0)


def train_epoch(model, dataloader, optimizer, device, criterion, scaler=None):
    model.train()
    total_loss = 0
    load_times = []
    forward_times = []
    grad_norms = []

    loader_iter = iter(dataloader)
    for i, _ in enumerate(tqdm(range(len(dataloader)), desc='Training')):
        t_load_start = time.time()
        try:
            batch = next(loader_iter)
        except StopIteration:
            break
        t_load_end = time.time()
        load_times.append(t_load_end - t_load_start)

        images = batch['image'].to(device, non_blocking=True)
        masks = batch['mask'].to(device, non_blocking=True)

        t_fwd_start = time.time()
        optimizer.zero_grad()

        try:
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, masks)
                scaler.scale(loss).backward()
                # 梯度裁剪
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss.backward()
                # 梯度裁剪
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            # 记录梯度范数
            grad_norms.append(grad_norm.item() if hasattr(grad_norm, 'item') else float(grad_norm))
        except RuntimeError as e:
            if "out of memory" in str(e):
                print("Out of memory error, skipping batch...")
                torch.cuda.empty_cache()
                continue
            else:
                raise e

        t_fwd_end = time.time()
        forward_times.append(t_fwd_end - t_fwd_start)

        total_loss += loss.item()

    avg_load = np.mean(load_times) if load_times else 0
    avg_fwd = np.mean(forward_times) if forward_times else 0
    return total_loss / len(dataloader), avg_load, avg_fwd


def validate_epoch(model, dataloader, device, criterion):
    model.eval()
    total_loss = 0
    dice_metric = DiceScore()
    total_dice = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            try:
                images = batch['image'].to(device, non_blocking=True)
                masks = batch['mask'].to(device, non_blocking=True)

                outputs = model(images)
                loss = criterion(outputs, masks)

                total_loss += loss.item()
                total_dice += dice_metric(outputs, masks).item()
            except RuntimeError as e:
                if "out of memory" in str(e):
                    print("Validation: Out of memory error, skipping batch...")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0
    avg_dice = total_dice / len(dataloader) if len(dataloader) > 0 else 0

    return avg_loss, avg_dice


def main(args):
    # 设置日志
    logger = setup_logging(args.save_dir)
    logger.info(f"Starting training with args: {args}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    if args.model == 'bot':
        model = UMambaBot(
            in_channels=3,
            out_channels=1,
            base_channels=args.base_channels,
            depths=args.depths,
            mamba_layers=args.mamba_layers,
            dropout=args.dropout
        )
    else:
        model = UMambaEnc(
            in_channels=3,
            out_channels=1,
            base_channels=args.base_channels,
            depths=args.depths,
            mamba_layers=args.mamba_layers,
            dropout=args.dropout
        )

    model = model.to(device)
    logger.info(f'Model: UMamba{args.model.upper()}')
    logger.info(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')

    use_amp = args.use_amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    if use_amp:
        logger.info('Mixed precision training enabled')

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        dataset_name=args.dataset_name,
        image_size=args.image_size,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
        heavy_augmentation=args.heavy_augmentation,
        num_workers=args.num_workers,
        multi_scale_training=args.multi_scale_training,
        use_endoscope_augmentation=args.use_endoscope_augmentation,
        validate_data=args.validate_data,
        compute_norm_stats=args.compute_norm_stats,
        use_weighted_sampling=args.use_weighted_sampling,
    )

    logger.info(f'Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}')

    criterion = DiceCELoss(
        use_focal=args.use_focal_loss,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma
    )
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_dice = 0
    best_epoch = 0
    early_stop_counter = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        logger.info(f'\nEpoch {epoch+1}/{args.epochs}')

        try:
            train_loss, avg_load, avg_fwd = train_epoch(
                model, train_loader, optimizer, device, criterion, scaler)

            val_loss, val_dice = validate_epoch(model, val_loader, device, criterion)
            logger.info(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}')
            logger.info(f'Data load: {avg_load*1000:.1f}ms | Forward: {avg_fwd*1000:.1f}ms')

            if val_dice > best_dice:
                best_dice = val_dice
                best_epoch = epoch
                save_path = os.path.join(args.save_dir, f'best_model_{args.model}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'dice': best_dice,
                }, save_path)
                logger.info(f'Saved best model to {save_path}')
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            # 定期保存检查点
            if (epoch + 1) % args.save_every_n_epochs == 0:
                checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_dice': val_dice,
                }, checkpoint_path)
                logger.info(f'Saved checkpoint to {checkpoint_path}')

            # 早停机制
            if early_stop_counter >= args.early_stopping_patience:
                logger.info(f'Early stopping triggered after {args.early_stopping_patience} epochs without improvement')
                logger.info(f'Best epoch: {best_epoch + 1}, Best Dice: {best_dice:.4f}')
                break

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
            break
        except Exception as e:
            logger.error(f"Error during epoch {epoch+1}: {str(e)}")
            # 保存当前状态以便恢复
            error_save_path = os.path.join(args.save_dir, f'error_checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'error': str(e)
            }, error_save_path)
            logger.info(f'Saved error checkpoint to {error_save_path}')
            raise e

        scheduler.step()

    logger.info(f'\nTraining completed! Best Dice: {best_dice:.4f} at epoch {best_epoch + 1}')


import logging

def setup_logging(save_dir):
    """设置日志记录"""
    log_path = os.path.join(save_dir, 'training.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--dataset_name', type=str, default='CVC-ClinicDB', help='Dataset name')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Save directory')
    parser.add_argument('--model', type=str, default='bot', choices=['bot', 'enc'], help='Model variant')
    parser.add_argument('--image_size', type=int, default=256, help='Image size')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--base_channels', type=int, default=32, help='Base channels')
    parser.add_argument('--depths', type=int, nargs='+', default=[1, 2, 2, 2], help='Depths')
    parser.add_argument('--mamba_layers', type=int, default=2, help='Mamba layers')
    parser.add_argument('--dropout', type=float, default=0.0, help='Dropout')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='Training set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='Validation set ratio')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='Test set ratio')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--heavy_augmentation', action='store_true', help='Use heavy data augmentation')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--multi_scale_training', action='store_true', help='Enable multi-scale training')
    parser.add_argument('--use_endoscope_augmentation', action='store_true', help='Use custom endoscope augmentation')
    parser.add_argument('--validate_data', action='store_true', default=True, help='Validate dataset integrity')
    parser.add_argument('--no_validate_data', action='store_false', dest='validate_data', help='Skip data validation')
    parser.add_argument('--compute_norm_stats', action='store_true', help='Compute dataset mean/std for normalization')
    parser.add_argument('--use_focal_loss', action='store_true', help='Use focal loss instead of BCE')
    parser.add_argument('--focal_alpha', type=float, default=0.75, help='Focal loss alpha')
    parser.add_argument('--focal_gamma', type=float, default=2.0, help='Focal loss gamma')
    parser.add_argument('--use_weighted_sampling', action='store_true', help='Use weighted random sampling for class imbalance')
    parser.add_argument('--use_amp', action='store_true', help='Enable automatic mixed precision training')
    parser.add_argument('--early_stopping_patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--save_every_n_epochs', type=int, default=10, help='Save checkpoint every N epochs')

    args = parser.parse_args()
    main(args)