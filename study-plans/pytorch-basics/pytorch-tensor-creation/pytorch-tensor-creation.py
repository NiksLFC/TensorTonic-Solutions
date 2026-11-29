import torch

def create_tensor(method: str, shape: list, value: float = 0.0) -> torch.Tensor:
    """
    Returns a float32 tensor with the requested shape.
    """
    ans = None
    if method == "zeros":
        ans = torch.zeros(shape, dtype=torch.float32)
    elif method == "ones":
        ans = torch.ones(shape, dtype=torch.float32)
    elif method == "full":
        ans = torch.full(shape, value, dtype=torch.float32)
    elif method == "eye":
        ans = torch.eye(shape[0], dtype=torch.float32)
    elif method == "arange":
        ans = torch.arange(shape[0])
    elif method == "linspace":
        ans = torch.linspace(0, 1, shape[0])

    return ans
        
