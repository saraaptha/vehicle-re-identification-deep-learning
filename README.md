# Vehicle Re-Identification Using Deep Learning

## Project Overview

This project explores deep learning approaches for **Vehicle Re-Identification (Vehicle Re-ID)**, the task of identifying the same vehicle across different camera views.

The project uses the VeRi dataset and investigates different neural network architectures, data augmentation techniques and hyperparameter configurations to evaluate their impact on vehicle re-identification performance.

## Objectives

- Implement a deep learning pipeline for vehicle re-identification.
- Compare CNN-based architectures with a Vision Transformer.
- Evaluate data augmentation techniques.
- Investigate the impact of learning rate, batch size and optimiser selection.
- Measure performance using Cumulative Matching Characteristics (CMC) and mean Average Precision (mAP).

## Models Evaluated

Three neural network architectures were evaluated:

| Architecture | Rank-1 | Rank-5 | Rank-10 | Rank-20 | mAP |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 80.1% | 90.9% | 94.3% | 96.4% | 45.4% |
| ResNet-50_fc512 | 87.1% | 93.9% | 96.2% | 98.0% | 54.3% |
| ViT-B/16 | 77.7% | 88.4% | 92.5% | 95.8% | 42.6% |

ResNet-50_fc512 achieved the strongest results among the three reported architectures.

## Data Augmentation Experiments

The project investigated the effect of augmentation on model performance.

| Configuration | Rank-1 | Rank-5 | Rank-10 | Rank-20 | mAP |
|---|---:|---:|---:|---:|---:|
| No augmentation | 80.7% | 90.3% | 93.3% | 96.1% | 44.3% |
| Random Erasing | 82.0% | 92.1% | 95.2% | 97.0% | 47.9% |
| Colour augmentation | 80.2% | 90.5% | 93.9% | 95.6% | 44.1% |
| Combined augmentation | 80.5% | 91.4% | 94.5% | 96.4% | 47.9% |

Random Erasing improved retrieval performance compared with the baseline. Colour augmentation alone had a marginally negative effect on mAP, while the combined configuration improved mAP.

## Hyperparameter Experiments

### Learning Rate

Four learning-rate configurations were evaluated using MobileNetV3-Small.

| Learning Rate | Rank-1 | Rank-5 | Rank-10 | Rank-20 | mAP |
|---|---:|---:|---:|---:|---:|
| 0.001 | 81.2% | 90.5% | 93.8% | 95.9% | 42.7% |
| 0.0001 | 74.9% | 88.0% | 92.0% | 94.7% | 42.1% |
| 0.0005 | 81.2% | 91.8% | 94.7% | 96.7% | 46.7% |
| 0.0007 | 81.5% | 91.1% | 94.5% | 96.3% | 45.3% |

A learning rate of 0.0005 achieved the highest mAP in this experiment.

### Batch Size

With the learning rate fixed at 0.0005, different batch sizes were evaluated.

| Batch Size | Rank-1 | Rank-5 | Rank-10 | Rank-20 | mAP |
|---|---:|---:|---:|---:|---:|
| 32 | 82.1% | 91.3% | 94.5% | 96.9% | 44.5% |
| 128 | 82.4% | 91.6% | 95.1% | 97.1% | 48.1% |
| 256 | 81.6% | 92.0% | 95.4% | 97.4% | 49.3% |
| 512 | 82.5% | 92.4% | 95.1% | 97.3% | 50.4% |

Batch size 512 achieved the highest mAP in this experiment.

### Optimiser Comparison

| Optimiser | Rank-1 | Rank-5 | Rank-10 | Rank-20 | mAP |
|---|---:|---:|---:|---:|---:|
| AMSGrad | 82.5% | 92.4% | 95.1% | 97.3% | 50.4% |
| SGD | 33.8% | 53.5% | 64.1% | 72.6% | 10.3% |

AMSGrad substantially outperformed SGD under the reported experimental settings.

## Evaluation Metrics

- **CMC (Cumulative Matching Characteristics):** Measures the probability that the correct vehicle identity appears within the top-k retrieved results.
- **Rank-1, Rank-5, Rank-10 and Rank-20:** Evaluate retrieval accuracy at different ranking positions.
- **mAP (mean Average Precision):** Measures retrieval quality across query samples, considering precision and ranking.

## Technology Stack

- Python
- PyTorch
- TorchVision
- NumPy
- Computer Vision
- Deep Learning
- Convolutional Neural Networks
- Vision Transformers

## Dataset

The project uses the **VeRi vehicle re-identification dataset**.

The dataset is not included in this repository and must be downloaded separately. Configure the dataset root directory before running the training script.

## Repository Structure

```text
vehicle-reidentification/
│
├── main.py
├── args.py
├── train.sh
├── src/
│   ├── datasets/
│   ├── losses/
│   ├── models/
│   ├── utils/
│   ├── data_manager.py
│   ├── dataset_loader.py
│   ├── eval_metrics.py
│   ├── optimizers.py
│   ├── lr_schedulers.py
│   ├── samplers.py
│   └── transforms.py
│
└── README.md
```

## Running the Baseline Experiment

The baseline training configuration uses MobileNetV3-Small, AMSGrad and a learning rate of 0.0003.

```bash
bash train.sh
```

The original training configuration uses `/content` as its dataset root. Update the dataset path if running in a different environment.

## Project Focus

This project provided practical experience in:

- Deep learning model implementation.
- Vehicle retrieval and image-based identification.
- Experimental evaluation using CMC and mAP.
- Data augmentation and hyperparameter optimisation.
- Comparing CNN and transformer-based architectures.

## Acknowledgement and Attribution

This project was developed as part of the **EEEM071 Advanced Topics in Computer Vision and Deep Learning** coursework at the **University of Surrey**.

The original coursework source files contain the following attribution:

`Copyright (c) EEEM071, University of Surrey.`

This repository presents the project for educational and portfolio purposes.

## Results Disclaimer

The performance figures presented in this README are taken from the original coursework report. They represent reported experimental results and have not been independently reproduced or revalidated for this repository.

**Note:** The attribution above does not constitute an open-source licence or permission to redistribute third-party coursework materials. Public distribution of the original code is subject to the applicable University of Surrey terms and permissions.