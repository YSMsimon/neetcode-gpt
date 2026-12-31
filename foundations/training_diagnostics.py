import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        stats = []
        with torch.no_grad():
            out = x
            for layer in model:
                out = layer(out)
                if isinstance(layer, nn.Linear):
                    dead = (out <= 0).all(dim=0).float().mean().item()
                    stats.append({
                            'mean': round(out.mean().item(), 4),
                            'std': round(out.std().item(), 4),
                            'dead_fraction': round(dead, 4),
                        })
        return stats

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        model.zero_grad()
        loss = nn.MSELoss()(model(x), y)
        loss.backward()
        stats = []
        for layer in model:
            if isinstance(layer, nn.Linear):
                g = layer.weight.grad
                stats.append({
                    'mean': round(g.mean().item(), 4),
                    'std': round(g.std().item(), 4),
                    'norm': round(torch.norm(g).item(), 4),
                })
        return stats



    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        if any(s['dead_fraction'] > 0.5 for s in activation_stats):
            return 'dead_neurons'
        if any(s['norm'] > 1000 for s in gradient_stats):
            return 'exploding_gradients'
        if gradient_stats[-1]['norm'] < 1e-5:
            return 'vanishing_gradients'
        if any(s['std'] < 0.1 for s in activation_stats):
            return 'vanishing_gradients'
        if any(s['std'] > 10.0 for s in activation_stats):
            return 'exploding_gradients'
        return 'healthy'
