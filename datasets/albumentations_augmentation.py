import random
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import cv2


DEFAULT_IMAGENET_MEAN = [0.485, 0.456, 0.406]
DEFAULT_IMAGENET_STD = [0.229, 0.224, 0.225]


class EndoscopeAugmentation:
    """基于 Albumentations 的内镜图像数据增强类"""

    def __init__(self, image_size=256, mode='train', use_clahe=True,
                 multi_scale_training=False, multi_scale_sizes=None,
                 norm_mean=None, norm_std=None):
        self.image_size = image_size
        self.mode = mode
        self.use_clahe = use_clahe
        self.multi_scale_training = multi_scale_training and mode == 'train'
        self.multi_scale_sizes = multi_scale_sizes or [288, 352, 416]
        self.norm_mean = norm_mean or DEFAULT_IMAGENET_MEAN
        self.norm_std = norm_std or DEFAULT_IMAGENET_STD

        if self.multi_scale_training:
            self.train_base_transforms = self._get_train_base_transforms()
            self.transform = None
        elif mode == 'train':
            self.transform = self._get_train_transform()
        else:
            self.transform = self._get_val_transform()

    def _get_current_size(self):
        if self.multi_scale_training:
            return random.choice(self.multi_scale_sizes)
        return self.image_size

    def _get_train_base_transforms(self):
        """返回不包含 Resize 的基础变换列表，用于多尺度训练"""
        transforms_list = []

        if self.use_clahe:
            transforms_list.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5))

        transforms_list.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=90, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=30,
                border_mode=0,
                p=0.3
            ),
            A.ElasticTransform(
                alpha=120,
                sigma=120 * 0.05,
                alpha_affine=120 * 0.03,
                p=0.2
            ),
            A.GridDistortion(p=0.2),
            A.OpticalDistortion(
                distort_limit=0.05,
                shift_limit=0.05,
                p=0.2
            ),
        ])

        transforms_list.extend([
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.8
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.15),
        ])

        transforms_list.append(
            A.CoarseDropout(
                max_holes=4,
                max_height=32,
                max_width=32,
                min_holes=1,
                min_height=16,
                min_width=16,
                fill_value=0,
                p=0.2
            )
        )

        return transforms_list

    def _build_train_transform(self, size):
        """根据给定尺寸构建训练变换"""
        transforms_list = list(self.train_base_transforms)
        transforms_list.extend([
            A.Resize(height=size, width=size),
            A.Normalize(
                mean=self.norm_mean,
                std=self.norm_std,
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2(),
        ])
        return A.Compose(transforms_list)

    def _get_train_transform(self):
        """训练时的数据增强（固定尺寸版本）"""
        transforms_list = []

        if self.use_clahe:
            transforms_list.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5))

        transforms_list.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=90, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=30,
                border_mode=0,
                p=0.3
            ),
            A.ElasticTransform(
                alpha=120,
                sigma=120 * 0.05,
                alpha_affine=120 * 0.03,
                p=0.2
            ),
            A.GridDistortion(p=0.2),
            A.OpticalDistortion(
                distort_limit=0.05,
                shift_limit=0.05,
                p=0.2
            ),
        ])

        transforms_list.extend([
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.8
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.15),
        ])

        transforms_list.append(
            A.CoarseDropout(
                max_holes=4,
                max_height=32,
                max_width=32,
                min_holes=1,
                min_height=16,
                min_width=16,
                fill_value=0,
                p=0.2
            )
        )

        transforms_list.extend([
            A.Resize(height=self.image_size, width=self.image_size),
            A.Normalize(
                mean=self.norm_mean,
                std=self.norm_std,
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2(),
        ])

        return A.Compose(transforms_list)

    def _get_val_transform(self):
        transforms_list = []

        if self.use_clahe:
            transforms_list.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2))

        transforms_list.extend([
            A.Resize(height=self.image_size, width=self.image_size),
            A.Normalize(
                mean=self.norm_mean,
                std=self.norm_std,
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2(),
        ])

        return A.Compose(transforms_list)

    def __call__(self, image, mask=None):
        if self.multi_scale_training:
            size = self._get_current_size()
            transform = self._build_train_transform(size)
        else:
            transform = self.transform

        if mask is not None:
            mask = (mask > 127).astype(np.uint8)
            transformed = transform(image=image, mask=mask)
            return {
                'image': transformed['image'],
                'mask': transformed['mask'].float().unsqueeze(0)
            }
        else:
            transformed = transform(image=image)
            return {'image': transformed['image']}


class HeavyEndoscopeAugmentation:
    """重度数据增强 - 模拟更多临床退化情况"""

    def __init__(self, image_size=256, norm_mean=None, norm_std=None):
        self.image_size = image_size
        self.norm_mean = norm_mean or DEFAULT_IMAGENET_MEAN
        self.norm_std = norm_std or DEFAULT_IMAGENET_STD
        self.transform = self._get_heavy_transform()

    def _get_heavy_transform(self):
        return A.Compose([
            A.Resize(height=self.image_size, width=self.image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.15,
                scale_limit=0.2,
                rotate_limit=45,
                border_mode=0,
                p=0.7
            ),
            A.ElasticTransform(
                alpha=150,
                sigma=150 * 0.05,
                alpha_affine=150 * 0.03,
                p=0.5
            ),
            A.GridDistortion(p=0.5),
            A.OpticalDistortion(
                distort_limit=0.1,
                shift_limit=0.1,
                p=0.5
            ),

            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.7
            ),
            A.HueSaturationValue(
                hue_shift_limit=30,
                sat_shift_limit=40,
                val_shift_limit=30,
                p=0.7
            ),
            A.RandomGamma(gamma_limit=(70, 130), p=0.5),
            A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.5),

            A.RandomBrightnessContrast(
                brightness_limit=(-0.4, 0.0),
                contrast_limit=0.0,
                p=0.5
            ),

            A.GaussNoise(var_limit=(15.0, 70.0), p=0.6),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.4),

            A.OneOf([
                A.MotionBlur(blur_limit=9, p=1.0),
                A.MedianBlur(blur_limit=9, p=1.0),
                A.GaussianBlur(blur_limit=9, p=1.0),
                A.Blur(blur_limit=9, p=1.0),
            ], p=0.5),

            A.ImageCompression(quality_lower=20, quality_upper=70, p=0.6),

            A.OneOf([
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=0,
                    p=1.0
                ),
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=255,
                    p=1.0
                ),
            ], p=0.4),

            A.Normalize(
                mean=self.norm_mean,
                std=self.norm_std,
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2(),
        ])

    def __call__(self, image, mask=None):
        if mask is not None:
            mask = (mask > 127).astype(np.uint8)
            transformed = self.transform(image=image, mask=mask)
            return {
                'image': transformed['image'],
                'mask': transformed['mask'].float().unsqueeze(0)
            }
        else:
            transformed = self.transform(image=image)
            return {'image': transformed['image']}


class EndoscopeAugmentationCustom:
    """集成 endoscope_augmentation.py 中的自定义增强"""

    def __init__(self, image_size=256, mode='train', use_clahe=True,
                 norm_mean=None, norm_std=None, seed=None):
        self.image_size = image_size
        self.mode = mode
        self.use_clahe = use_clahe
        self.norm_mean = norm_mean or DEFAULT_IMAGENET_MEAN
        self.norm_std = norm_std or DEFAULT_IMAGENET_STD
        self.seed = seed

        if mode == 'train':
            self.transform = self._get_train_transform()
        else:
            self.transform = self._get_val_transform()

    def _get_train_transform(self):
        from .endoscope_augmentation import EndoscopeAugmentation as CustomAug
        self.custom_aug = CustomAug(seed=self.seed)

        transforms_list = []

        if self.use_clahe:
            transforms_list.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5))

        transforms_list.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=90, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=30,
                border_mode=0,
                p=0.3
            ),
        ])

        transforms_list.extend([
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.8
            ),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.15),
        ])

        transforms_list.append(
            A.CoarseDropout(
                max_holes=4,
                max_height=32,
                max_width=32,
                min_holes=1,
                min_height=16,
                min_width=16,
                fill_value=0,
                p=0.2
            )
        )

        transforms_list.extend([
            A.Resize(height=self.image_size, width=self.image_size),
            A.Normalize(
                mean=self.norm_mean,
                std=self.norm_std,
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2(),
        ])

        return A.Compose(transforms_list)

    def _get_val_transform(self):
        transforms_list = []

        if self.use_clahe:
            transforms_list.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2))

        transforms_list.extend([
            A.Resize(height=self.image_size, width=self.image_size),
            A.Normalize(
                mean=self.norm_mean,
                std=self.norm_std,
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2(),
        ])

        return A.Compose(transforms_list)

    def __call__(self, image, mask=None):
        if self.mode == 'train' and hasattr(self, 'custom_aug'):
            if random.random() > 0.5:
                image = self.custom_aug.augment(image)

        if mask is not None:
            mask = (mask > 127).astype(np.uint8)
            transformed = self.transform(image=image, mask=mask)
            return {
                'image': transformed['image'],
                'mask': transformed['mask'].float().unsqueeze(0)
            }
        else:
            transformed = self.transform(image=image)
            return {'image': transformed['image']}


class TestTimeAugmentation:
    """测试时增强 - 提高推理精度"""

    def __init__(self, image_size=256, use_clahe=True, norm_mean=None, norm_std=None):
        self.image_size = image_size
        self.use_clahe = use_clahe
        self.norm_mean = norm_mean or DEFAULT_IMAGENET_MEAN
        self.norm_std = norm_std or DEFAULT_IMAGENET_STD

        self.transforms = [
            A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.Normalize(mean=self.norm_mean, std=self.norm_std),
                ToTensorV2(),
            ]),
            A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.HorizontalFlip(p=1.0),
                A.Normalize(mean=self.norm_mean, std=self.norm_std),
                ToTensorV2(),
            ]),
            A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.VerticalFlip(p=1.0),
                A.Normalize(mean=self.norm_mean, std=self.norm_std),
                ToTensorV2(),
            ]),
            A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.HorizontalFlip(p=1.0),
                A.VerticalFlip(p=1.0),
                A.Normalize(mean=self.norm_mean, std=self.norm_std),
                ToTensorV2(),
            ]),
        ]

        self.flip_ops = [
            None,
            'hflip',
            'vflip',
            'hvflip',
        ]

    def __call__(self, image):
        results = []
        for transform in self.transforms:
            transformed = transform(image=image)
            results.append(transformed['image'])
        return results

    def get_flip_ops(self):
        return self.flip_ops


def tta_predict(model, image, tta_aug=None, device=None):
    """
    使用 TTA 进行推理并融合预测结果

    Args:
        model: 模型
        image: numpy array (H, W, C)
        tta_aug: TestTimeAugmentation 实例，None 则自动创建
        device: 设备

    Returns:
        融合后的预测结果 (H, W)
    """
    import torch

    if tta_aug is None:
        tta_aug = TestTimeAugmentation(image_size=image.shape[0])

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tta_images = tta_aug(image)
    flip_ops = tta_aug.get_flip_ops()

    predictions = []
    model.eval()

    with torch.no_grad():
        for img, flip_op in zip(tta_images, flip_ops):
            img = img.unsqueeze(0).to(device)
            pred = model(img)
            pred = torch.sigmoid(pred).squeeze().cpu().numpy()

            if flip_op == 'hflip':
                pred = np.flip(pred, axis=1)
            elif flip_op == 'vflip':
                pred = np.flip(pred, axis=0)
            elif flip_op == 'hvflip':
                pred = np.flip(np.flip(pred, axis=1), axis=0)

            predictions.append(pred)

    fused = np.mean(predictions, axis=0)
    return fused


def get_augmentation(mode='train', image_size=256, heavy=False, use_clahe=True,
                     multi_scale_training=False, multi_scale_sizes=None,
                     use_endoscope_augmentation=False, norm_mean=None, norm_std=None):
    """
    获取数据增强器

    Args:
        mode: 'train', 'val', 'test'
        image_size: 目标图像大小
        heavy: 是否使用重度增强
        use_clahe: 是否使用CLAHE对比度增强
        multi_scale_training: 是否启用多尺度训练
        multi_scale_sizes: 多尺度尺寸列表
        use_endoscope_augmentation: 是否使用自定义内窥镜增强
        norm_mean: 归一化均值
        norm_std: 归一化标准差

    Returns:
        数据增强器实例
    """
    if mode == 'train':
        if heavy:
            return HeavyEndoscopeAugmentation(
                image_size, norm_mean=norm_mean, norm_std=norm_std)
        elif use_endoscope_augmentation:
            return EndoscopeAugmentationCustom(
                image_size, mode='train', use_clahe=use_clahe,
                norm_mean=norm_mean, norm_std=norm_std)
        else:
            return EndoscopeAugmentation(
                image_size, mode='train', use_clahe=use_clahe,
                multi_scale_training=multi_scale_training,
                multi_scale_sizes=multi_scale_sizes,
                norm_mean=norm_mean, norm_std=norm_std)
    else:
        return EndoscopeAugmentation(
            image_size, mode=mode, use_clahe=use_clahe,
            norm_mean=norm_mean, norm_std=norm_std)
