import numpy as np

class SOT_MTJ:
    """
    Simulates a Spin-Orbit-Torque Magnetic Tunnel Junction (SOT-MTJ) array.
    Maps continuous neural network weights to the physical constraints of MTJ devices.
    """
    def __init__(self, num_states=4, dispersion_std=0.02, read_noise_std=0.05):
        """
        Args:
            num_states (int): Number of stable conductance levels the MTJ can hold.
            dispersion_std (float): Standard deviation representing manufacturing defects (static).
            read_noise_std (float): Standard deviation representing thermal read noise (dynamic).
        """
        self.num_states = num_states
        self.dispersion_std = dispersion_std
        self.read_noise_std = read_noise_std

    def quantize(self, weights):
        """
        Snaps continuous weights (assumed to be in range [-1.0, 1.0]) 
        to the nearest discrete MTJ hardware state.
        """
        # Normalize weights from [-1, 1] to [0, 1]
        normalized_w = (weights + 1.0) / 2.0

        # Scale to the numver of available intervals
        intervals = self.num_states - 1
        scaled_w = normalized_w * intervals

        # Round to nearest state
        quantized_w = np.round(scaled_w)

        # Scale back to [0, 1] and then denormalize back to [-1, 1]
        restored_w = quantized_w / intervals
        hardware_weights = (restored_w * 2.0) - 1.0

        return hardware_weights

    def apply_dispersion(self, weights):
        """
        Simulates state dispersion (device-to-device variation due to manufacturing).
        This is a permanent physical offset for each MTJ.
        """
        dispersion_noise = np.random.normal(loc=0.0, scale=self.dispersion_std, size=weights.shape)
        return weights + dispersion_noise

    def apply_read_noise(self, weights):
        """
        Simulates dynamic thermal read noise. 
        This changes slightly every single time the MTJ is read.
        """
        read_noise = np.random.normal(loc=0.0, scale=self.read_noise_std, size=weights.shape)
        return weights + read_noise

    def apply(self, ideal_weights):
        """
        The full forward pass: takes ideal continuous weights and returns 
        the realistic, degraded weights as read from the MTJ hardware.
        """
        # Snap to limited hardware states
        quantized_weights = self.quantize(ideal_weights)

        # Add manufacturing imperfections (static dispersion)
        dispersed_weights = self.apply_dispersion(quantized_weights)

        # Add thermal read noise (dynamic)
        final_weights = self.apply_read_noise(dispersed_weights)

        return np.clip(final_weights, -1.2, 1.2)

"""
What's happening here?
If your AI wants a perfect weight of "0.4", but your MTJ only supports exactly "0.33" or "0.66" 
(because num_states=4), the quantize function forces it to "0.33". Then, apply_dispersion might 
shift it permanently to "0.34" because the magnet was manufactured slightly imperfectly. 
Finally, apply_read_noise might make the computer temporarily read it as "0.31" due to thermal fluctuations."""