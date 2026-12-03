import numpy as np

class LoRALinear:
    def __init__(self, W0: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float):
        """
        W0: frozen base weight, shape (d_out, d_in)
        A:  trainable low-rank factor, shape (r, d_in)
        B:  trainable low-rank factor, shape (d_out, r)
        alpha: scaling factor for the low-rank update
        """
        self.W0 = W0
        self.A = A
        self.B = B
        self.alpha = alpha
        self.r, _ = A.shape
        self.d_out, self.d_in = W0.shape

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.W0 @ x + self.alpha / self.r * self.B @ self.A @ x

    def num_trainable_params(self) -> int:
        return self.r * (self.d_in + self.d_out)

    def merged_weight(self) -> np.ndarray:
        return self.W0 + self.alpha / self.r * self.B @ self.A 

    def switch_task(self, A_new: np.ndarray, B_new: np.ndarray) -> None:
        self.A = A_new
        self.B = B_new
        self.r, _ = A_new.shape
