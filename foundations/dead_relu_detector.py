import torch
import torch.nn as nn
from typing import List


class Solution:

    def detect_dead_neurons(self, model: nn.Module, x: torch.Tensor) -> List[float]:
        fractions = []
        with torch.no_grad():
            out = x
            for layer in model:
                out = layer(out)
                if isinstance(layer, nn.ReLU):
                    dead = (out == 0).all(dim=0).float().mean().item()
                    fractions.append(round(dead, 4))
        return fractions

    def suggest_fix(self, dead_fractions: List[float]) -> str:
        # Given dead fractions per ReLU layer, suggest a fix.
        # Check in this order:
        # 1. 'use_leaky_relu' if any layer has dead fraction > 0.5
        # 2. 'reinitialize' if the first layer has dead fraction > 0.3
        # 3. 'reduce_learning_rate' if dead fraction strictly increases
        #    with depth AND the last layer's fraction > 0.1
        # 4. 'healthy' if max dead fraction < 0.1
        # 5. 'healthy' otherwise
        if any(f > 0.5 for f in dead_fractions):
            return 'use_leaky_relu'
        if dead_fractions[0] > 0.3:
            return 'reinitialize'
        increasing = all(dead_fractions[i] < dead_fractions[i + 1]
                         for i in range(len(dead_fractions) - 1))
        if len(dead_fractions) >= 2 and increasing and dead_fractions[-1] > 0.1:
            return 'reduce_learning_rate'
        return 'healthy'