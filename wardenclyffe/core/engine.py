from wardenclyffe.core.state import PhysicsState
from wardenclyffe.core.integrator import verlet_step
from wardenclyffe.core.energy import effective_energy, snapshot_duration, total_energy
from wardenclyffe.core.information import needs_subdivision, step_information, dimensionless_action
from wardenclyffe.core.constraints import ConservationChecker

class SnapshotEngine:
    def __init__(self, alpha=1.0, dt_max=0.05, dt_min=1e-6, conservation_tolerance=1e-8, enable_conservation_projection=True):
        self.alpha = alpha
        self.dt_max = dt_max
        self.dt_min = dt_min
        self.enable_conservation_projection = enable_conservation_projection
        self.checker = ConservationChecker(tolerance=conservation_tolerance)
        self.state = None
        self.forces = []
        self.initial_energy = 0.0
        self.initial_momentum = None

    def setup(self, state: PhysicsState, forces: list):
        self.state = state.clone()
        self.forces = forces
        self.initial_energy = total_energy(self.state, self.forces)
        self.initial_momentum = self.state.total_momentum()

    def step(self):
        e_eff = effective_energy(self.state, self.forces)
        dt = snapshot_duration(e_eff, self.alpha)
        dt = max(self.dt_min, min(dt, self.dt_max))
        
        proposed_state = verlet_step(self.state, self.forces, dt)
        info = step_information(self.state, proposed_state)
        
        while info > 14.23 and dt > self.dt_min:
            dt /= 2
            proposed_state = verlet_step(self.state, self.forces, dt)
            info = step_information(self.state, proposed_state)
            
        e_viol_flag, e_viol_amt = self.checker.check_energy(proposed_state, self.forces, self.initial_energy)
        m_viol_flag, m_viol_vec = self.checker.check_momentum(proposed_state, self.initial_momentum)
        
        if self.enable_conservation_projection:
            if m_viol_flag:
                proposed_state = self.checker.project_momentum(proposed_state, self.initial_momentum)
            if e_viol_flag:
                proposed_state = self.checker.project_energy(proposed_state, self.forces, self.initial_energy)
                
        self.state = proposed_state
        
        telemetry = {
            "dt": dt,
            "xi": dimensionless_action(e_eff, dt, self.alpha),
            "energy": e_eff,
            "info_bits": info,
            "energy_violation": e_viol_amt,
            "momentum_violation": m_viol_vec.norm()
        }
        self.state.snapshot_history.append(telemetry)
        if len(self.state.snapshot_history) > 100:
            self.state.snapshot_history.pop(0)
            
        return telemetry

    def run(self, n_steps=None, duration=None):
        results = []
        if n_steps is not None:
            for _ in range(n_steps):
                results.append(self.step())
        elif duration is not None:
            start_time = self.state.time
            while self.state.time - start_time < duration:
                results.append(self.step())
        return results

    def get_telemetry(self):
        return self.state.snapshot_history

    def get_state(self):
        return self.state
