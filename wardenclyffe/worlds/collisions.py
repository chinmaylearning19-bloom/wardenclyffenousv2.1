from wardenclyffe.core.state import Vec3

def detect_collisions(state):
    collisions = []
    for i, b1 in enumerate(state.bodies):
        for j, b2 in enumerate(state.bodies):
            if i >= j: continue
            r_vec = b1.position - b2.position
            dist = r_vec.norm()
            min_dist = b1.radius + b2.radius
            if dist < min_dist:
                normal = r_vec.normalize()
                overlap = min_dist - dist
                collisions.append((b1.id, b2.id, overlap, normal))
    return collisions

def resolve_collisions(state, restitution=1.0):
    collisions = detect_collisions(state)
    for b1_id, b2_id, overlap, normal in collisions:
        b1 = next(b for b in state.bodies if b.id == b1_id)
        b2 = next(b for b in state.bodies if b.id == b2_id)
        
        # Positional correction
        total_mass = b1.mass + b2.mass
        if not b1.fixed: b1.position = b1.position + normal * (overlap * (b2.mass / total_mass))
        if not b2.fixed: b2.position = b2.position - normal * (overlap * (b1.mass / total_mass))
        
        # Velocity resolution
        v_rel = b1.velocity - b2.velocity
        v_rel_n = v_rel.dot(normal)
        if v_rel_n > 0: continue
        
        j = -(1 + restitution) * v_rel_n
        inv_m1 = 0 if b1.fixed else 1/b1.mass
        inv_m2 = 0 if b2.fixed else 1/b2.mass
        j /= (inv_m1 + inv_m2)
        
        impulse = normal * j
        if not b1.fixed: b1.velocity = b1.velocity + impulse * inv_m1
        if not b2.fixed: b2.velocity = b2.velocity - impulse * inv_m2
    return state

def detect_plane_collisions(state, plane_y=0.0):
    collisions = []
    for b in state.bodies:
        if b.position.y - b.radius < plane_y:
            collisions.append((b.id, plane_y - (b.position.y - b.radius), Vec3(0, 1, 0)))
    return collisions

def resolve_plane_collisions(state, plane_y=0.0, restitution=0.9):
    collisions = detect_plane_collisions(state, plane_y)
    for b_id, overlap, normal in collisions:
        b = next(b for b in state.bodies if b.id == b_id)
        if b.fixed: continue
        
        b.position = b.position + normal * overlap
        v_n = b.velocity.dot(normal)
        if v_n < 0:
            b.velocity = b.velocity - normal * (v_n * (1 + restitution))
    return state
