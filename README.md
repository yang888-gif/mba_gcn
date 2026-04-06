# MBAGCN Ablation Study

This repository contains the code for the ablation study of the MBAGCN (Message Aggregation and Graph Convolution Network) model.

## Overview

MBAGCN is a novel architecture combining message aggregation and graph convolution network techniques for polyp segmentation. This repository contains the ablation study to evaluate the contribution of different components in the model.

## Project Structure

- `run_ablation_study.py`: Main script for conducting ablation experiments
- `analyze_ablation_results.py`: Result analysis and visualization script
- `run_ablation_study.sh`: Automated execution script
- `model/mbagcn/`: MBAGCN model source code
- `train_mbagcn.py`: Training script for the MBAGCN model
- `datasets/`: Data loading and preprocessing scripts

## Ablation Study Configurations

The experiments include the following configurations:

1. **Full Model**: Complete MBAGCN model with NSPL and S3TL components
2. **Without NSPL**: Model with only S3TL component
3. **Without S3TL**: Model with only NSPL component
4. **No Components**: Model with only MAL (Message Aggregation Layer)
5. **No Graph Structure**: Model without adjacency matrix (without graph convolution part)
6. **Smaller State Size**: Using state_size=8 instead of default 16
7. **Deeper Network**: Using deeper network structure (depths=[2,3,3,3])

## Requirements

- Python 3.7+
- PyTorch
- pandas
- matplotlib
- seaborn
- albumentations
- opencv-python
- scikit-image

Install the dependencies using:

```bash
pip install -r requirements.txt
```

## Usage

### Method 1: Using shell script (recommended)

```bash
bash run_ablation_study.sh
```

Optional parameters:
```bash
bash run_ablation_study.sh --epochs 100 --batch_size 4 --lr 1e-3
```

### Method 2: Direct Python script execution

```bash
python run_ablation_study.py --epochs 50 --batch_size 8
```

## Results

- **Experiment Results**: Saved in `./checkpoints/ablation_study/` directory
- **Analysis Reports**: Generated in `./analysis_results/` directory
  - `ablation_summary.csv`: Results summary table
  - `ablation_report.txt`: Detailed text report
  - `ablation_analysis.png`: Visualization charts

## Data

The model is trained on the CVC-ClinicDB dataset. Please ensure the data path is correctly configured in the dataset loader.

## License

[Specify your license here]