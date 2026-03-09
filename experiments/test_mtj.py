import sys
import os
import numpy as np

# Add the parent directory to the system path to import mtj_model
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from device.mtj_model import SOT_MTJ

def test_mtj():
    # Create some ideal continuous weights in the range [-1, 1]
    ideal_weights = np.array([-0.95, -0.4, 0.0, 0.5, 0.88])
    print("Ideal Weights:", ideal_weights)

    # Initialize the MTJ with 4 states, but zero noise (test quantization only)
    mtj_perfect = SOT_MTJ(num_states=4, dispersion_std=0.0, read_noise_std=0.0)
    quantized_only = mtj_perfect.quantize(ideal_weights)
    print("Quantized Weights (no noise):", quantized_only)

    # Initialize a realistic MTJ with 4 states with manufacturing dispersion and thermal noise
    mtj_realistic = SOT_MTJ(num_states=4, dispersion_std=0.02, read_noise_std=0.05)
    realistic_weights = mtj_realistic.apply(ideal_weights)
    print("Realistic Weights (with noise):", realistic_weights)

if __name__ == "__main__":
    test_mtj()