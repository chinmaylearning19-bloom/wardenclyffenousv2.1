from wardenclyffe.worlds.scene import create_kepler_scene

def main():
    scene = create_kepler_scene()
    engine = scene.build_engine()
    print(f"Initial Energy: {engine.initial_energy:.6f}")
    
    print("Running 1000 snapshots...")
    engine.run(n_steps=1000)
    
    tel = engine.get_telemetry()
    dts = [t["dt"] for t in tel]
    xis = [t["xi"] for t in tel]
    
    print(f"Snapshot Δt: min={min(dts):.5f}, max={max(dts):.5f}, mean={sum(dts)/len(dts):.5f}")
    print(f"Snapshot ξ: mean={sum(xis)/len(xis):.5f}")
    print(f"Final Energy Violation: {tel[-1]['energy_violation']:.2e}")

if __name__ == "__main__":
    main()
