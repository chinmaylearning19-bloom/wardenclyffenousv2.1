from wardenclyffe.core.state import Vec3

class UniformGravity:
    def __init__(self, g=9.81, direction=Vec3(0, -1, 0)):
        self.g = g
        self.direction = direction.normalize()
        
    def compute_force(self, state):
        return {b.id: self.direction * (self.g * b.mass) for b in state.bodies if not b.fixed}
        
    def potential_energy(self, state):
        return sum(-b.mass * self.g * b.position.dot(self.direction) for b in state.bodies)

class NewtonianGravity:
    def __init__(self, G=6.674e-11):
        self.G = G
        
    def compute_force(self, state):
        forces = {b.id: Vec3(0,0,0) for b in state.bodies}
        for i, b1 in enumerate(state.bodies):
            for j, b2 in enumerate(state.bodies):
                if i >= j: continue
                r_vec = b2.position - b1.position
                r_mag = r_vec.norm()
                if r_mag > 1e-5:
                    f_mag = self.G * b1.mass * b2.mass / (r_mag**2)
                    f_vec = r_vec.normalize() * f_mag
                    forces[b1.id] = forces[b1.id] + f_vec
                    forces[b2.id] = forces[b2.id] - f_vec
        return forces
        
    def potential_energy(self, state):
        pe = 0
        for i, b1 in enumerate(state.bodies):
            for j, b2 in enumerate(state.bodies):
                if i >= j: continue
                r_mag = (b2.position - b1.position).norm()
                if r_mag > 1e-5:
                    pe -= self.G * b1.mass * b2.mass / r_mag
        return pe

class Spring:
    def __init__(self, b1_id, b2_id, k=10.0, rest_length=1.0):
        self.b1_id = b1_id
        self.b2_id = b2_id
        self.k = k
        self.rest_length = rest_length
        
    def compute_force(self, state):
        b1 = next(b for b in state.bodies if b.id == self.b1_id)
        b2 = next(b for b in state.bodies if b.id == self.b2_id)
        
        r_vec = b2.position - b1.position
        r_mag = r_vec.norm()
        
        if r_mag > 1e-5:
            f_mag = self.k * (r_mag - self.rest_length)
            f_vec = r_vec.normalize() * f_mag
            return {self.b1_id: f_vec, self.b2_id: f_vec * -1}
        return {}
        
    def potential_energy(self, state):
        b1 = next(b for b in state.bodies if b.id == self.b1_id)
        b2 = next(b for b in state.bodies if b.id == self.b2_id)
        r_mag = (b2.position - b1.position).norm()
        return 0.5 * self.k * (r_mag - self.rest_length)**2

class Damping:
    def __init__(self, coefficient=0.1):
        self.c = coefficient
        
    def compute_force(self, state):
        return {b.id: b.velocity * -self.c for b in state.bodies if not b.fixed}
        
    def potential_energy(self, state):
        return 0.0

class CoulombForce:
    def __init__(self, k_e=8.99e9):
        self.k_e = k_e
        
    def compute_force(self, state):
        forces = {b.id: Vec3(0,0,0) for b in state.bodies}
        for i, b1 in enumerate(state.bodies):
            for j, b2 in enumerate(state.bodies):
                if i >= j or b1.charge == 0 or b2.charge == 0: continue
                r_vec = b2.position - b1.position
                r_mag = r_vec.norm()
                if r_mag > 1e-5:
                    f_mag = -self.k_e * b1.charge * b2.charge / (r_mag**2)
                    f_vec = r_vec.normalize() * f_mag
                    forces[b1.id] = forces[b1.id] + f_vec
                    forces[b2.id] = forces[b2.id] - f_vec
        return forces
        
    def potential_energy(self, state):
        pe = 0
        for i, b1 in enumerate(state.bodies):
            for j, b2 in enumerate(state.bodies):
                if i >= j or b1.charge == 0 or b2.charge == 0: continue
                r_mag = (b2.position - b1.position).norm()
                if r_mag > 1e-5:
                    pe += self.k_e * b1.charge * b2.charge / r_mag
        return pe
