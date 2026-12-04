import torch

def compute_loss(pred: torch.Tensor, target: torch.Tensor, method: str, delta: float = 1.0) -> float:
    """
    Returns the mean loss as a Python float.
    """
    ans = None
    if method == "mse":
         ans = torch.mean((target - pred) ** 2).item()
    elif method == "cross_entropy":
        shifted_logits = pred - torch.max(pred, dim=1, keepdims=True).values
        log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=1, keepdims=True))
        log_probs = shifted_logits - log_sum_exp
        num_samples = pred.shape[0]
        loss = -torch.mean(log_probs[torch.arange(num_samples, device=log_probs.device),  target])
        ans = loss.item()
    elif method == "huber":
        a = torch.abs(pred - target)
        loss = torch.where(a<=delta, 0.5 * (a ** 2), delta * (a - 0.5 * delta))
        ans = loss.mean().item()

    return ans
    
        
