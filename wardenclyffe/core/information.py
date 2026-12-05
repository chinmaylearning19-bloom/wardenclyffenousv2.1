import math
import numpy as np

SNAPSHOT_INFO_BOUND = math.pi**2 / math.log(2)  # ~14.23 bits

def step_information(state_before, state_after) -> float:
    changes = []
    for b_before, b_after in zip(state_before.bodies, state_after.bodies):
        pos_diff = b_after.position - b_before.position
        vel_diff = b_after.velocity - b_before.velocity
        mag = pos_diff.norm() + vel_diff.norm()
        changes.append(mag)
        
    total_change = sum(changes)
    if total_change == 0:
        return 0.0
        
    info = 0.0
    for p in changes:
        prob = p / total_change
        if prob > 0:
            info -= prob * math.log2(prob)
            
    return info

def needs_subdivision(state_before, state_after) -> bool:
    return step_information(state_before, state_after) > SNAPSHOT_INFO_BOUND

def dimensionless_action(energy: float, dt: float, alpha: float) -> float:
    return (energy * dt) / alpha
