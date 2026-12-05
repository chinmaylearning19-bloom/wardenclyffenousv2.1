import numpy as np
import copy

class Vec3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        if isinstance(x, np.ndarray):
            self.data = x
        elif isinstance(x, list) or isinstance(x, tuple):
            self.data = np.array(x, dtype=np.float64)
        else:
            self.data = np.array([x, y, z], dtype=np.float64)

    @property
    def x(self): return self.data[0]
    @property
    def y(self): return self.data[1]
    @property
    def z(self): return self.data[2]

    def __add__(self, other):
        return Vec3(self.data + other.data)

    def __sub__(self, other):
        return Vec3(self.data - other.data)

    def __mul__(self, scalar):
        return Vec3(self.data * scalar)

    def __rmul__(self, scalar):
        return self.__mul__(scalar)

    def __truediv__(self, scalar):
        return Vec3(self.data / scalar)

    def dot(self, other):
        return np.dot(self.data, other.data)

    def cross(self, other):
        return Vec3(np.cross(self.data, other.data))

    def norm(self):
        return np.linalg.norm(self.data)
        
    def norm_sq(self):
        return np.sum(self.data**2)

    def normalize(self):
        n = self.norm()
        if n > 0:
            return Vec3(self.data / n)
        return Vec3(0, 0, 0)
        
    def to_list(self):
        return self.data.tolist()

    def __repr__(self):
        return f"Vec3({self.x:.3g}, {self.y:.3g}, {self.z:.3g})"

class Body:
    def __init__(self, id: str, name: str, mass: float, position: Vec3, velocity: Vec3,
                 charge: float = 0.0, radius: float = 0.1, fixed: bool = False, color: tuple = (255, 255, 255)):
        self.id = id
        self.name = name
        self.mass = mass
        self.position = position if isinstance(position, Vec3) else Vec3(*position)
        self.velocity = velocity if isinstance(velocity, Vec3) else Vec3(*velocity)
        self.charge = charge
        self.radius = radius
        self.fixed = fixed
        self.color = color

    def kinetic_energy(self) -> float:
        if self.fixed: return 0.0
        return 0.5 * self.mass * self.velocity.norm_sq()

    def momentum(self) -> Vec3:
        if self.fixed: return Vec3(0,0,0)
        return self.mass * self.velocity
        
    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "mass": self.mass,
            "position": self.position.to_list(),
            "velocity": self.velocity.to_list(),
            "charge": self.charge,
            "radius": self.radius,
            "fixed": self.fixed,
            "color": self.color
        }
        
    @classmethod
    def from_dict(cls, data):
        return cls(
            id=data["id"],
            name=data["name"],
            mass=data["mass"],
            position=Vec3(*data["position"]),
            velocity=Vec3(*data["velocity"]),
            charge=data.get("charge", 0.0),
            radius=data.get("radius", 0.1),
            fixed=data.get("fixed", False),
            color=tuple(data.get("color", (255, 255, 255)))
        )

class PhysicsState:
    def __init__(self, bodies=None, time=0.0, snapshot_count=0):
        self.bodies = bodies if bodies is not None else []
        self.time = time
        self.snapshot_count = snapshot_count
        self.snapshot_history = []

    def total_kinetic_energy(self) -> float:
        return sum(b.kinetic_energy() for b in self.bodies)

    def total_momentum(self) -> Vec3:
        p = Vec3(0, 0, 0)
        for b in self.bodies:
            p = p + b.momentum()
        return p

    def center_of_mass(self) -> Vec3:
        total_mass = sum(b.mass for b in self.bodies)
        if total_mass == 0: return Vec3(0,0,0)
        com = Vec3(0,0,0)
        for b in self.bodies:
            com = com + (b.position * b.mass)
        return com / total_mass
        
    def to_dict(self):
        return {
            "bodies": [b.to_dict() for b in self.bodies],
            "time": self.time,
            "snapshot_count": self.snapshot_count
        }

    @classmethod
    def from_dict(cls, data):
        state = cls(time=data["time"], snapshot_count=data["snapshot_count"])
        state.bodies = [Body.from_dict(b) for b in data["bodies"]]
        return state

    def clone(self):
        new_state = PhysicsState(time=self.time, snapshot_count=self.snapshot_count)
        new_state.bodies = [copy.deepcopy(b) for b in self.bodies]
        new_state.snapshot_history = list(self.snapshot_history)
        return new_state
