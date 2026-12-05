from wardenclyffe.core.state import Vec3

class ConservationChecker:
    def __init__(self, tolerance=1e-10):
        self.tolerance = tolerance
        self.violations = {}

    def check_energy(self, state, forces, initial_energy) -> tuple:
        from wardenclyffe.core.energy import total_energy
        current_energy = total_energy(state, forces)
        violation = abs(current_energy - initial_energy)
        return (violation > self.tolerance, current_energy - initial_energy)

    def check_momentum(self, state, initial_momentum) -> tuple:
        current_momentum = state.total_momentum()
        violation_vec = current_momentum - initial_momentum
        violation_mag = violation_vec.norm()
        return (violation_mag > self.tolerance, violation_vec)

    def project_energy(self, state, forces, target_energy):
        from wardenclyffe.core.energy import total_energy, kinetic_energy
        current_ke = kinetic_energy(state)
        current_pe = total_energy(state, forces) - current_ke
        target_ke = target_energy - current_pe
        
        if target_ke <= 0 or current_ke <= 0:
            return state
            
        scale_factor = (target_ke / current_ke) ** 0.5
        for b in state.bodies:
            if not b.fixed:
                b.velocity = b.velocity * scale_factor
        return state

    def project_momentum(self, state, target_momentum):
        current_momentum = state.total_momentum()
        diff = target_momentum - current_momentum
        
        total_mass = sum(b.mass for b in state.bodies if not b.fixed)
        if total_mass > 0:
            dv = diff / total_mass
            for b in state.bodies:
                if not b.fixed:
                    b.velocity = b.velocity + dv
        return state

    def report(self):
        return self.violations
