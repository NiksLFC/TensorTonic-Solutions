import torch

def compute_gradient(values: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 gradient tensor with the same shape as values.
    """
    values.requires_grad_(True)
    y = torch.sum(torch.pow(values, 3)+ (values * 2))
    y.backward()
    return values.grad
