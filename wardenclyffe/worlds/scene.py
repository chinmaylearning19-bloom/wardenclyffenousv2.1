from wardenclyffe.core.state import PhysicsState, Body, Vec3
from wardenclyffe.core.engine import SnapshotEngine
from wardenclyffe.worlds.forces import UniformGravity, NewtonianGravity, Spring

class Scene:
    def __init__(self, alpha=1.0):
        self.state = PhysicsState()
        self.forces = []
        self.alpha = alpha

    def add_body(self, body):
        self.state.bodies.append(body)

    def add_force(self, force):
        self.forces.append(force)

    def build_engine(self):
        engine = SnapshotEngine(alpha=self.alpha, dt_max=0.5, dt_min=1e-5)
        engine.setup(self.state, self.forces)
        return engine

def create_kepler_scene():
    scene = Scene(alpha=0.1)
    # Sun
    scene.add_body(Body("sun", "Sun", 1.0, Vec3(0,0,0), Vec3(0,0,0), fixed=True, radius=0.2, color=(255, 200, 0)))
    # Planet
    v_orbit = (1.0 / 1.0)**0.5 # sqrt(G*M/r) where G=1, M=1, r=1
    scene.add_body(Body("planet", "Earth", 0.001, Vec3(1,0,0), Vec3(0, v_orbit, 0), radius=0.05, color=(0, 100, 255)))
    scene.add_force(NewtonianGravity(G=1.0))
    return scene

def create_pendulum_scene():
    scene = Scene(alpha=1.0)
    scene.add_body(Body("pivot", "Pivot", 1000.0, Vec3(0, 5, 0), Vec3(0,0,0), fixed=True, radius=0.1))
    scene.add_body(Body("bob", "Bob", 1.0, Vec3(2, 2, 0), Vec3(0,0,0), radius=0.2))
    scene.add_force(UniformGravity(g=9.81))
    scene.add_force(Spring("pivot", "bob", k=20.0, rest_length=3.0))
    return scene

def create_collision_scene():
    import random
    scene = Scene(alpha=0.5)
    scene.add_body(Body("sun", "Sun", 10.0, Vec3(0,0,0), Vec3(0,0,0), fixed=True, radius=0.5))
    for i in range(5):
        r = random.uniform(1.0, 3.0)
        theta = random.uniform(0, 2*3.1415)
        pos = Vec3(r*math.cos(theta), r*math.sin(theta), 0)
        v = Vec3(-pos.y, pos.x, 0).normalize() * random.uniform(0.5, 2.0)
        scene.add_body(Body(f"b{i}", f"Body{i}", 0.1, pos, v, radius=0.1))
    scene.add_force(NewtonianGravity(G=1.0))
    return scene

def create_projectile_scene():
    scene = Scene(alpha=1.0)
    scene.add_body(Body("proj", "Projectile", 1.0, Vec3(-5, 0, 0), Vec3(5, 10, 0), radius=0.2))
    scene.add_force(UniformGravity(g=9.81))
    return scene

def create_solar_system_scene():
    scene = Scene(alpha=0.01)
    scene.add_body(Body("sun", "Sun", 1.0, Vec3(0,0,0), Vec3(0,0,0), fixed=True, radius=0.1, color=(255,255,0)))
    # Mercury, Venus, Earth, Mars (scaled)
    data = [
        ("mercury", 0.387, 1.607, 0.055, (150, 150, 150)),
        ("venus", 0.723, 1.174, 0.815, (255, 200, 150)),
        ("earth", 1.0, 1.0, 1.0, (50, 100, 255)),
        ("mars", 1.524, 0.802, 0.107, (255, 50, 50))
    ]
    for name, r, v, m, c in data:
        scene.add_body(Body(name, name.title(), m*3e-6, Vec3(r,0,0), Vec3(0,v,0), radius=0.03, color=c))
    scene.add_force(NewtonianGravity(G=1.0))
    return scene
import math
