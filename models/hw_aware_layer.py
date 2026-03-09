import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MTJLinear(nn.Linear):
    """
    A custom PyTorch Linear layer that simulates SOT-MTJ hardware constraints 
    during the forward pass to enable Quantization-Aware Training (QAT).
    """
    def __init__(self, in_features, out_features, num_states=4, read_noise_std=0.05):
        super(MTJLinear, self).__init__(in_features=in_features, out_features=out_features)
        self.in_features = in_features
        self.out_features = out_features
        self.num_states = num_states
        self.read_noise_std = read_noise_std

        # Underlying continuous weights. This will be updated during backpropagation.
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        # Standard PyTorch initialization
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input):
        """1. DEVICE AWARE QUANTIZATION """
        # Normalize weights to [0, 1]
        normalized_w = (self.weight + 1.0) / 2.0
        intervals = self.num_states - 1
        scaled_w = normalized_w * intervals

        # The Straight-Through Estimator (STE) Trick:
        # torch.round() breaks gradients. This trick applies rounding in the forward pass,
        # but lets gradients bypass the rounding in the backward pass!
        quantized_w = torch.round(scaled_w)
        quantized_w = (quantized_w - scaled_w).detach() + scaled_w

        # Rescale back to original range [-1, 1]
        restored_w = (quantized_w / intervals)

        # Simulate the actual MTJ conductance values (e.g., 4 states could be [0.0, 0.33, 0.66, 1.0])
        hw_weight = (restored_w * 2.0) - 1.0

        """2. DEVICE AWARE NOISE"""
        # We only add read noise during training. During inference (testing), 
        # the weights settle to their expected values.
        if self.training and self.read_noise_std > 0:
            noise = torch.randn_like(hw_weight) * self.read_noise_std
            hw_weight = hw_weight + noise

        """3. HARDWARE COMPUTATION"""
        # Perform standard matrix multiplication using the degraded MTJ weights
        return F.linear(input, hw_weight, self.bias)


"""
By writing it this way, the neural network thinks it is updating highly precise decimal weights, 
but every time it tries to use them to make a prediction, it is forced to use the noisy, 
quantized MTJ versions. The AI will naturally learn to become "robust" to the hardware flaws!
"""