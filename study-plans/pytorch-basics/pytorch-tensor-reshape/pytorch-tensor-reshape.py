import torch

def reshape_tensor(x: torch.Tensor, op: str) -> torch.Tensor:
    """
    Returns the reshaped float32 tensor, including a scalar tensor after a complete squeeze.
    """
    ans = None

    if op == "flatten":
        ans = x.flatten()
    elif op == "squeeze":
        ans = x.squeeze();
    elif op == "transpose":
        ans = x.T

    return ans
