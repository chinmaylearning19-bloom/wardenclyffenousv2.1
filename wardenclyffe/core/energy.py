import math

def kinetic_energy(state) -> float:
    return sum(b.kinetic_energy() for b in state.bodies)

def potential_energy(state, forces) -> float:
    return sum(f.potential_energy(state) for f in forces)

def total_energy(state, forces) -> float:
    return kinetic_energy(state) + potential_energy(state, forces)

def effective_energy(state, forces) -> float:
    e_tot = abs(total_energy(state, forces))
    return max(e_tot, 1e-20)

def per_body_energy(state, forces) -> dict:
    energies = {}
    total_pot = potential_energy(state, forces)
    n_bodies = len(state.bodies)
    avg_pot = total_pot / n_bodies if n_bodies > 0 else 0
    for b in state.bodies:
        energies[b.id] = b.kinetic_energy() + avg_pot
    return energies

def snapshot_duration(e_eff: float, alpha: float) -> float:
    return alpha * math.pi / (2.0 * e_eff)
