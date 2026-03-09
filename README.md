# Magnetic Tunnel Junction (MTJ) Neuromorphic Toolkit
**Bridging the Device-to-Algorithm Gap in Edge AI Hardware**

This repository contains a reproducible framework that simulates Spin-Orbit-Torque Magnetic Tunnel Junctions (SOT-MTJs) as synaptic weights in neural networks. It incorporates realistic physical non-idealities and provides benchmarking scripts to evaluate accuracy-energy-latency trade-offs for next-generation edge AI.

## 📌 Project Overview
SOT-MTJs offer decoupled read/write paths and excellent endurance, making them prime candidates for non-volatile edge computing. However, standard AI training fails to account for physical constraints. This toolkit solves this by introducing:
* **State Dispersion & Read Noise Simulation:** Mathematical modeling of MTJ physical variations.
* **Limited Update Granularity:** Quantizing continuous AI weights into discrete MTJ states.
* **Hardware-Aware AI:** Custom PyTorch layers utilizing the Straight-Through Estimator (STE) to enable Quantization-Aware Training (QAT).

## 📂 Repository Structure
* `/device`: Pure mathematical models (NumPy) simulating SOT-MTJ hardware constraints.
* `/models`: Custom PyTorch layers (`MTJLinear`) that inject hardware non-idealities into the forward pass.
* `/training`: Scripts demonstrating Quantization-Aware Training (QAT) to recover accuracy drops caused by hardware noise.
* `/benchmarks`: Evaluation scripts testing the Pareto frontier of Accuracy vs. Hardware Read Noise.
* `/results`: Generated trade-off graphs and latency/energy (nJ) calculations.

## 🚀 Getting Started

### 1. Installation
Clone this repository and install the required dependencies:
```bash
pip install torch torchvision numpy matplotlib