import torch

def activate(x: torch.Tensor, op: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    ans = None

    if op == "relu":
        ans = torch.where(x > 0, x, 0)
    elif op == "sigmoid":
        ans = 1.0/(1.0 + torch.exp(-x))
    elif op == "tanh":
        sig = 1.0/(1.0 + torch.exp(-x * 2))
        ans = 2 * sig - 1
    elif op == "leaky_relu":
        ans = torch.where(x > 0, x.to(torch.float32), 0.01 * x.to(torch.float32))

    return ans
        
