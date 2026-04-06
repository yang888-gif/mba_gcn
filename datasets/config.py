"""
数据处理配置文件
定义了数据增强、数据集划分等参数配置
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class DataConfig:
    """
    数据处理配置
    """
    # 图像尺寸
    image_size: int = 256

    # 数据集划分比例 (70/15/15)
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 数据增强配置
    use_clahe: bool = True
    multi_scale_training: bool = True
    heavy_augmentation: bool = False
    use_endoscope_augmentation: bool = False
    batch_size: int = 8
    num_workers: int = 4
    random_seed: int = 42

    # 多尺度训练支持的尺寸
    multi_scale_sizes: Tuple[int, ...] = (288, 352, 416)

    # 归一化参数 (数据集自身统计量，None 时使用 ImageNet 默认值)
    norm_mean: Optional[Tuple[float, float, float]] = None
    norm_std: Optional[Tuple[float, float, float]] = None

    # 类别不平衡处理
    use_focal_loss: bool = False
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    use_weighted_sampling: bool = False

    # 混合精度训练
    use_amp: bool = True

    # 数据验证
    validate_data: bool = True


DEFAULT_DATA_CONFIG = DataConfig()


def get_data_config(**kwargs) -> DataConfig:
    """
    获取数据配置，允许覆盖默认值

    Args:
        **kwargs: 配置参数

    Returns:
        DataConfig: 配置对象
    """
    config = DataConfig()
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config