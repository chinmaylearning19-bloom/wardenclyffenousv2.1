from wardenclyffe.core.state import PhysicsState, Vec3

def compute_forces(state, forces):
    total_forces = {b.id: Vec3(0, 0, 0) for b in state.bodies}
    for f in forces:
        f_contrib = f.compute_force(state)
        for b_id, force_vec in f_contrib.items():
            if b_id in total_forces:
                total_forces[b_id] = total_forces[b_id] + force_vec
    return total_forces

def verlet_step(state: PhysicsState, forces, dt: float) -> PhysicsState:
    new_state = state.clone()
    
    # 1. Compute initial forces
    current_forces = compute_forces(new_state, forces)
    
    # 2. First half-step for velocity and full step for position
    for b in new_state.bodies:
        if b.fixed: continue
        accel = current_forces[b.id] / b.mass
        b.velocity = b.velocity + accel * (dt / 2.0)
        b.position = b.position + b.velocity * dt
        
    # 3. Compute new forces
    new_forces_dict = compute_forces(new_state, forces)
    
    # 4. Second half-step for velocity
    for b in new_state.bodies:
        if b.fixed: continue
        new_accel = new_forces_dict[b.id] / b.mass
        b.velocity = b.velocity + new_accel * (dt / 2.0)
        
    new_state.time += dt
    new_state.snapshot_count += 1
    return new_state
