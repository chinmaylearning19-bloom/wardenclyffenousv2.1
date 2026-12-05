from wardenclyffe.worlds.scene import create_collision_scene
from wardenclyffe.worlds.collisions import resolve_collisions

def main():
    scene = create_collision_scene()
    engine = scene.build_engine()
    
    for _ in range(500):
        engine.step()
        engine.state = resolve_collisions(engine.state, restitution=0.9)
        
    tel = engine.get_telemetry()
    print(f"Momentum Violation: {tel[-1]['momentum_violation']:.2e}")
    print(f"Energy Violation: {tel[-1]['energy_violation']:.2e}")

if __name__ == "__main__":
    main()
