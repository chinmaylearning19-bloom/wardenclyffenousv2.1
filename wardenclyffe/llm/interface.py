from wardenclyffe.worlds.scene import Scene, create_kepler_scene, create_pendulum_scene, create_collision_scene, create_projectile_scene, create_solar_system_scene
from wardenclyffe.core.state import Body, Vec3
from wardenclyffe.core.energy import effective_energy, per_body_energy

class WardenclyffeLLM:
    def __init__(self):
        self.current_scene = None
        self.engine = None
        
    def execute_tool(self, tool_name: str, arguments: dict):
        handlers = {
            "create_scene": self._handle_create_scene,
            "add_body": self._handle_add_body,
            "simulate": self._handle_simulate,
            "get_state": self._handle_get_state,
            "get_energy": self._handle_get_energy,
            "explain": self._handle_explain
        }
        if tool_name in handlers:
            return handlers[tool_name](arguments)
        return {"error": f"Unknown tool: {tool_name}"}

    def _handle_create_scene(self, args):
        preset = args.get("preset")
        alpha = args.get("alpha", 1.0)
        presets = {
            "kepler": create_kepler_scene,
            "pendulum": create_pendulum_scene,
            "collision": create_collision_scene,
            "projectile": create_projectile_scene,
            "solar_system": create_solar_system_scene
        }
        if preset in presets:
            self.current_scene = presets[preset]()
            self.current_scene.alpha = alpha
            self.engine = self.current_scene.build_engine()
            return {"status": "success", "message": f"Scene {preset} created."}
        return {"error": "Invalid preset"}

    def _handle_add_body(self, args):
        if not self.current_scene: return {"error": "No scene created"}
        b = Body(
            id=args["name"].lower(), name=args["name"], mass=args["mass"],
            position=args["position"], velocity=args["velocity"],
            radius=args.get("radius", 0.1), fixed=args.get("fixed", False)
        )
        self.current_scene.add_body(b)
        self.engine = self.current_scene.build_engine()
        return {"status": "success"}

    def _handle_simulate(self, args):
        if not self.engine: return {"error": "Engine not initialized"}
        n = args.get("n_steps")
        d = args.get("duration")
        if n: self.engine.run(n_steps=n)
        elif d: self.engine.run(duration=d)
        else: self.engine.step()
        return {"status": "success", "time": self.engine.state.time, "snapshots": self.engine.state.snapshot_count}

    def _handle_get_state(self, args):
        if not self.engine: return {"error": "Engine not initialized"}
        return self.engine.get_state().to_dict()

    def _handle_get_energy(self, args):
        if not self.engine: return {"error": "Engine not initialized"}
        return per_body_energy(self.engine.state, self.engine.forces)

    def _handle_explain(self, args):
        if not self.engine: return {"explanation": "No physics engine running."}
        s = self.engine.state
        e = effective_energy(s, self.engine.forces)
        tels = self.engine.get_telemetry()
        dt_str = f"avg dt = {sum(t['dt'] for t in tels[-10:])/len(tels[-10:]):.4f}" if tels else "N/A"
        
        expl = [f"The system is at t={s.time:.3f} after {s.snapshot_count} snapshots."]
        expl.append(f"Effective energy is {e:.3f}. The engine is adapting time steps: {dt_str}.")
        for b in s.bodies:
            expl.append(f"Body '{b.name}' is at ({b.position.x:.2f}, {b.position.y:.2f}, {b.position.z:.2f}) with velocity ({b.velocity.x:.2f}, {b.velocity.y:.2f}, {b.velocity.z:.2f}).")
        return {"explanation": " ".join(expl)}
