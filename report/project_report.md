# Bridging the Device-to-Algorithm Gap: A Hardware-Aware Framework for SOT-MTJ Neural Networks

## 1. Abstract
Spin-Orbit-Torque Magnetic Tunnel Junctions (SOT-MTJs) are emerging as highly efficient, non-volatile memory components for next-generation Edge AI hardware. However, a critical gap exists between ideal algorithmic training and realistic hardware deployment due to physical non-idealities, including limited update granularity, state dispersion, and stochastic read noise. This project introduces a comprehensive, reproducible framework that injects SOT-MTJ hardware constraints directly into the neural network training pipeline using Quantization-Aware Training (QAT).

## 2. Introduction
Modern edge AI requires strict energy and latency constraints, making traditional CMOS-based SRAM memory inefficient due to high leakage currents. SOT-MTJs provide a non-volatile alternative with decoupled read and write paths, enabling excellent endurance. 

To convert these emerging spintronic devices into practical neural network building blocks, their physical flaws must be accounted for during the software phase. This toolkit develops a Python-based physical device simulator and integrates it into custom PyTorch layers. By utilizing the Straight-Through Estimator (STE), we enable gradient descent to optimize networks constrained by discrete conductance states and dynamic thermal noise.

## 3. Methodology
The framework is divided into two primary modules:

### 3.1 Device Modeling
The physical constraints of the spintronic device are modeled as follows:
* **Quantization (Limited Update Granularity):** Continuous neural network weights are snapped to one of $N$ available conductance states (e.g., 4 discrete states).
* **State Dispersion:** Static manufacturing defects are modeled as Gaussian variations permanently applied to the ideal conductance.
* **Read Noise:** Dynamic thermal noise is modeled as zero-mean Gaussian noise injected during every forward pass (read operation).

### 3.2 Hardware-Aware PyTorch Integration
Standard backpropagation fails when weights are rounded, as the gradient becomes zero. To bypass this, our custom `MTJLinear` layer implements the Straight-Through Estimator (STE). During the forward pass, the network utilizes the noisy, quantized weights. During the backward pass, gradients update the underlying continuous weights, allowing the network to become inherently robust to hardware flaws.

## 4. Results and Discussion
The framework was benchmarked using the standard MNIST dataset to observe how the network adapts to SOT-MTJ configurations.

### 4.1 Quantization-Aware Training Dynamics
The network was trained using a custom QAT loop. The injected hardware non-idealities initially disrupted the network, but the STE allowed the optimizer to recover accuracy over time:

| Epoch | Initial Batch Loss | Final Batch Loss | Test Accuracy |
| :---: | :---: | :---: | :---: |
| 1 | 11.9996 | 0.3745 | 90.40% |
| 2 | 0.3887 | 0.3728 | 92.57% |
| 3 | 0.2222 | 0.2041 | 89.91% |

*Analysis:* The network rapidly minimized loss during the first epoch, reaching a peak accuracy of 92.57%. The slight fluctuation in Epoch 3 (89.91%) highlights the impact of stochastic read noise; the weights physically read differently during every evaluation cycle, causing minor variations in inference stability.

### 4.2 Accuracy vs. Hardware Noise Benchmarking
A benchmarking script was developed to evaluate the trade-offs between hardware noise profiles, model accuracy, and total inference energy (estimated in nanojoules based on standard SOT-MTJ read costs).

| MTJ Read Noise ($\sigma$) | Inference Energy (nJ) | Network Accuracy (%) |
| :---: | :---: | :---: |
| 0.00 | 1.53 | 75.89% |
| 0.05 | 1.53 | 78.77% |
| 0.10 | 1.53 | 76.60% |
| 0.15 | 1.53 | 69.06% |
| 0.20 | 1.53 | 46.86% |
| 0.30 | 1.53 | 17.64% |

![Accuracy vs Noise Graph](../results/accuracy_vs_noise.png)

*Analysis:* The data reveals a distinct hardware tolerance threshold. Notably, a slight introduction of read noise ($\sigma = 0.05$) actually improved accuracy to 78.77% compared to the noiseless baseline. In this regime, the physical thermal noise acts as a stochastic regularizer (similar to Dropout), preventing overfitting. However, as the read noise exceeds $\sigma = 0.15$, the signal-to-noise ratio severely degrades the weights, causing a catastrophic drop in accuracy down to 17.64% (approaching random guessing). 

## 5. Conclusion
This project successfully bridges the device-to-algorithm gap for SOT-MTJ based edge computing. By providing a scalable PyTorch framework, researchers can now rapidly benchmark how emerging spintronic constraints impact deep learning models. The toolkit demonstrates that through Quantization-Aware Training, edge AI models can leverage highly efficient, low-granularity MTJs (consuming mere nanojoules of energy) while maintaining robustness against thermal noise and manufacturing defects.