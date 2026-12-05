WARDENCLYFFE_TOOLS = [
    {
        "name": "create_scene",
        "description": "Create a preset physics scene.",
        "parameters": {
            "type": "object",
            "properties": {
                "preset": {"type": "string", "enum": ["kepler", "pendulum", "collision", "projectile", "solar_system"]},
                "alpha": {"type": "number", "default": 1.0}
            },
            "required": ["preset"]
        }
    },
    {
        "name": "add_body",
        "description": "Add a body to the scene.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "mass": {"type": "number"},
                "position": {"type": "array", "items": {"type": "number"}},
                "velocity": {"type": "array", "items": {"type": "number"}},
                "radius": {"type": "number", "default": 0.1},
                "fixed": {"type": "boolean", "default": False}
            },
            "required": ["name", "mass", "position", "velocity"]
        }
    },
    {
        "name": "simulate",
        "description": "Run simulation.",
        "parameters": {
            "type": "object",
            "properties": {
                "n_steps": {"type": "integer"},
                "duration": {"type": "number"}
            }
        }
    },
    {
        "name": "get_state",
        "description": "Get current state.",
        "parameters": {
            "type": "object",
            "properties": {
                "body_name": {"type": "string"}
            }
        }
    },
    {
        "name": "get_energy",
        "description": "Get energy breakdown.",
        "parameters": {"type": "object", "properties": {}}
    },
    {
        "name": "explain",
        "description": "Get natural language explanation of current physics.",
        "parameters": {"type": "object", "properties": {}}
    }
]
