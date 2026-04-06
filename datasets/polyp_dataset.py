import os
import warnings
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from .albumentations_augmentation import get_augmentation


def multi_scale_collate_fn(batch):
    """
    Custom collate function for multi-scale training.
    Resizes all images in a batch to the largest size present.
    """
    if not isinstance(batch[0], dict):
        return torch.utils.data.default_collate(batch)

    keys = batch[0].keys()
    result = {}

    max_h = max(b['image'].shape[1] for b in batch)
    max_w = max(b['image'].shape[2] for b in batch)

    for key in keys:
        if key == 'image':
            resized = []
            for b in batch:
                img = b['image']
                if img.shape[1] != max_h or img.shape[2] != max_w:
                    img = F.interpolate(
                        img.unsqueeze(0), size=(max_h, max_w),
                        mode='bilinear', align_corners=False
                    ).squeeze(0)
                resized.append(img)
            result[key] = torch.stack(resized, dim=0)
        elif key == 'mask':
            resized = []
            for b in batch:
                m = b['mask']
                if m.shape[1] != max_h or m.shape[2] != max_w:
                    m = F.interpolate(
                        m.unsqueeze(0), size=(max_h, max_w),
                        mode='nearest'
                    ).squeeze(0)
                resized.append(m)
            result[key] = torch.stack(resized, dim=0)
        else:
            result[key] = [b[key] for b in batch]

    return result


class DataValidationError(Exception):
    pass


def validate_dataset(images_dir, masks_dir, image_files, split='train'):
    """
    验证数据集的完整性

    Checks:
    - 掩码文件是否存在
    - 图像和掩码尺寸是否匹配
    - 图像格式是否正确
    """
    errors = []
    warnings_list = []
    valid_files = []

    for img_name in image_files:
        img_path = images_dir / img_name
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = masks_dir / mask_name

        if not img_path.exists():
            errors.append(f"[{split}] 图像不存在: {img_path}")
            continue

        if not mask_path.exists():
            errors.append(f"[{split}] 掩码不存在: {mask_path}")
            continue

        try:
            img = Image.open(img_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')

            if img.size != mask.size:
                warnings_list.append(
                    f"[{split}] 尺寸不匹配: {img_name} 图像={img.size}, 掩码={mask.size}")

            valid_files.append(img_name)
        except Exception as e:
            errors.append(f"[{split}] 读取失败 {img_name}: {e}")

    if errors:
        raise DataValidationError(
            f"数据验证发现 {len(errors)} 个错误:\n" + "\n".join(errors[:10]))

    if warnings_list:
        for w in warnings_list[:5]:
            warnings.warn(w)

    return valid_files


def compute_dataset_stats(data_dir, dataset_name, image_files, images_dir):
    """
    计算数据集的 mean 和 std 用于归一化
    """
    print("Computing dataset mean and std...")
    channel_sum = np.zeros(3)
    channel_sq_sum = np.zeros(3)
    n_pixels = 0

    sample_files = image_files[:min(100, len(image_files))]

    for img_name in sample_files:
        img_path = images_dir / img_name
        try:
            img = np.array(Image.open(img_path).convert('RGB'), dtype=np.float32) / 255.0
            h, w, _ = img.shape
            n_pixels += h * w
            channel_sum += img.sum(axis=(0, 1))
            channel_sq_sum += (img ** 2).sum(axis=(0, 1))
        except Exception:
            continue

    if n_pixels == 0:
        print("Warning: Could not compute dataset stats, using ImageNet defaults.")
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    mean = channel_sum / n_pixels
    std = np.sqrt((channel_sq_sum / n_pixels) - (mean ** 2))
    std = np.clip(std, 1e-6, None)

    print(f"Dataset stats (from {len(sample_files)} samples): mean={mean.tolist()}, std={std.tolist()}")
    return mean.tolist(), std.tolist()


def compute_mask_ratios(data_dir, dataset_name, image_files, images_dir, masks_dir):
    """
    计算每个样本的掩码前景比例，用于加权采样
    """
    ratios = []
    for img_name in image_files:
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = masks_dir / mask_name
        try:
            mask = np.array(Image.open(mask_path).convert('L'))
            ratio = (mask > 127).sum() / mask.size
            ratios.append(ratio)
        except Exception:
            ratios.append(0.0)
    return ratios


class PolypDatasetAlbumentations(Dataset):
    """使用 Albumentations 的息肉分割数据集"""

    def __init__(
        self,
        data_dir,
        split='train',
        image_size=256,
        dataset_name='CVC-ClinicDB',
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
        heavy_augmentation=False,
        use_clahe=True,
        multi_scale_training=False,
        multi_scale_sizes=None,
        use_endoscope_augmentation=False,
        validate_data=True,
        norm_mean=None,
        norm_std=None,
        use_weighted_sampling=False,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        self.dataset_name = dataset_name
        self.use_weighted_sampling = use_weighted_sampling and split == 'train'

        if dataset_name == 'CVC-ClinicDB':
            self.images_dir = self.data_dir / dataset_name / 'images'
            self.masks_dir = self.data_dir / dataset_name / 'masks'
        else:
            self.images_dir = self.data_dir / split / 'images'
            self.masks_dir = self.data_dir / split / 'masks'

        all_image_files = sorted([
            f for f in os.listdir(self.images_dir)
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ])

        if len(all_image_files) > 0:
            train_files, temp_files = train_test_split(
                all_image_files,
                train_size=train_ratio,
                random_state=random_seed,
                shuffle=True
            )

            val_size = val_ratio / (val_ratio + test_ratio)
            val_files, test_files = train_test_split(
                temp_files,
                train_size=val_size,
                random_state=random_seed,
                shuffle=True
            )

            if split == 'train':
                self.image_files = train_files
            elif split == 'val':
                self.image_files = val_files
            elif split == 'test':
                self.image_files = test_files
            else:
                raise ValueError(f"Invalid split: {split}. Must be 'train', 'val', or 'test'")
        else:
            self.image_files = []

        if validate_data and self.masks_dir.exists() and len(self.image_files) > 0:
            self.image_files = validate_dataset(
                self.images_dir, self.masks_dir, self.image_files, split)

        print(f"Dataset: {dataset_name}, Split: {split}, Samples: {len(self.image_files)}")

        if self.use_weighted_sampling and split == 'train' and self.masks_dir.exists():
            self.mask_ratios = compute_mask_ratios(
                data_dir, dataset_name, self.image_files, self.images_dir, self.masks_dir)
        else:
            self.mask_ratios = None

        self.augmentation = get_augmentation(
            mode=split,
            image_size=image_size,
            heavy=heavy_augmentation,
            use_clahe=use_clahe,
            multi_scale_training=multi_scale_training and split == 'train',
            multi_scale_sizes=multi_scale_sizes,
            use_endoscope_augmentation=use_endoscope_augmentation,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = self.images_dir / img_name

        image = np.array(Image.open(img_path).convert('RGB'))

        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = self.masks_dir / mask_name
        mask = np.array(Image.open(mask_path).convert('L'))

        augmented = self.augmentation(image=image, mask=mask)

        result = {
            'image': augmented['image'],
            'mask': augmented['mask'],
            'filename': img_name
        }

        if self.mask_ratios is not None:
            result['weight'] = torch.tensor(
                1.0 - self.mask_ratios[idx] + 0.1, dtype=torch.float32)

        return result


class PolypTestDataset(Dataset):
    """测试数据集 - 不需要掩码"""

    def __init__(
        self,
        data_dir,
        split='test',
        image_size=256,
        dataset_name='CVC-ClinicDB',
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
        use_clahe=True,
        validate_data=True,
        norm_mean=None,
        norm_std=None,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        self.dataset_name = dataset_name

        if dataset_name == 'CVC-ClinicDB':
            self.images_dir = self.data_dir / dataset_name / 'images'
        else:
            self.images_dir = self.data_dir / split / 'images'

        all_image_files = sorted([
            f for f in os.listdir(self.images_dir)
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ])

        if len(all_image_files) > 0:
            train_files, temp_files = train_test_split(
                all_image_files,
                train_size=train_ratio,
                random_state=random_seed,
                shuffle=True
            )

            val_size = val_ratio / (val_ratio + test_ratio)
            val_files, test_files = train_test_split(
                temp_files,
                train_size=val_size,
                random_state=random_seed,
                shuffle=True
            )

            self.image_files = test_files
        else:
            self.image_files = []

        print(f"Test Dataset: {dataset_name}, Samples: {len(self.image_files)}")

        self.augmentation = get_augmentation(
            mode='val', image_size=image_size, use_clahe=use_clahe,
            norm_mean=norm_mean, norm_std=norm_std)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = self.images_dir / img_name

        image = np.array(Image.open(img_path).convert('RGB'))

        augmented = self.augmentation(image=image)

        return {
            'image': augmented['image'],
            'filename': img_name
        }


def create_dataloaders(
    data_dir,
    dataset_name='CVC-ClinicDB',
    image_size=256,
    batch_size=8,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    random_seed=42,
    heavy_augmentation=False,
    num_workers=4,
    use_clahe=True,
    multi_scale_training=False,
    multi_scale_sizes=None,
    use_endoscope_augmentation=False,
    validate_data=True,
    norm_mean=None,
    norm_std=None,
    compute_norm_stats=False,
    use_weighted_sampling=False,
):
    """
    创建训练、验证和测试数据加载器
    """
    if compute_norm_stats:
        temp_images_dir = Path(data_dir) / dataset_name / 'images' if dataset_name == 'CVC-ClinicDB' else Path(data_dir) / 'train' / 'images'
        all_files = sorted([
            f for f in os.listdir(temp_images_dir)
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ])
        norm_mean, norm_std = compute_dataset_stats(
            data_dir, dataset_name, all_files, temp_images_dir)

    train_dataset = PolypDatasetAlbumentations(
        data_dir=data_dir,
        split='train',
        image_size=image_size,
        dataset_name=dataset_name,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        heavy_augmentation=heavy_augmentation,
        use_clahe=use_clahe,
        multi_scale_training=multi_scale_training,
        multi_scale_sizes=multi_scale_sizes,
        use_endoscope_augmentation=use_endoscope_augmentation,
        validate_data=validate_data,
        norm_mean=norm_mean,
        norm_std=norm_std,
        use_weighted_sampling=use_weighted_sampling,
    )

    val_dataset = PolypDatasetAlbumentations(
        data_dir=data_dir,
        split='val',
        image_size=image_size,
        dataset_name=dataset_name,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        heavy_augmentation=False,
        use_clahe=use_clahe,
        multi_scale_training=False,
        validate_data=validate_data,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    test_dataset = PolypTestDataset(
        data_dir=data_dir,
        split='test',
        image_size=image_size,
        dataset_name=dataset_name,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        use_clahe=use_clahe,
        validate_data=validate_data,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    sampler = None
    shuffle_train = True
    if use_weighted_sampling and train_dataset.mask_ratios is not None:
        weights = torch.tensor(
            [1.0 - r + 0.1 for r in train_dataset.mask_ratios], dtype=torch.float32)
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True
        )
        shuffle_train = False
        print(f"WeightedRandomSampler created with {len(weights)} samples")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=multi_scale_collate_fn if multi_scale_training else None,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader


def test_dataset():
    """测试数据集"""
    data_dir = '/Users/yangzy/Documents/trae_projects/u_mamba/data'

    print("测试数据集加载...")

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=data_dir,
        dataset_name='CVC-ClinicDB',
        image_size=256,
        batch_size=4,
        heavy_augmentation=True,
        validate_data=True,
    )

    print(f"\n训练集批次数量: {len(train_loader)}")
    print(f"验证集批次数量: {len(val_loader)}")
    print(f"测试集批次数量: {len(test_loader)}")

    print("\n测试训练集...")
    for batch in train_loader:
        print(f"图像形状: {batch['image'].shape}")
        print(f"掩码形状: {batch['mask'].shape}")
        print(f"文件名: {batch['filename']}")
        break

    print("\n测试验证集...")
    for batch in val_loader:
        print(f"图像形状: {batch['image'].shape}")
        print(f"掩码形状: {batch['mask'].shape}")
        break

    print("\n测试测试集...")
    for batch in test_loader:
        print(f"图像形状: {batch['image'].shape}")
        break

    print("\n✅ 数据集测试完成！")


if __name__ == "__main__":
    test_dataset()
