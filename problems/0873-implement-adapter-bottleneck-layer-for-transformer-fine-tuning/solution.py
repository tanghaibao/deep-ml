import numpy as np

def relu(x):
    return (x + np.abs(x)) / 2

def adapter_forward(x: np.ndarray, W_down: np.ndarray, b_down: np.ndarray, W_up: np.ndarray, b_up: np.ndarray) -> list:
    """
    Forward pass for an adapter bottleneck layer with a residual connection.

    Args:
        x: input activations of shape (batch_size, d_model)
        W_down: down-projection weights of shape (d_model, r)
        b_down: down-projection bias of shape (r,)
        W_up: up-projection weights of shape (r, d_model)
        b_up: up-projection bias of shape (d_model,)

    Returns:
        A nested Python list with shape (batch_size, d_model).
    """
    # Your code here
    z = relu(x @ W_down + b_down) # (batch_size, r)
    x = z @ W_up + b_up + x
    return x.tolist()
