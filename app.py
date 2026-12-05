"""
app.py — Wardenclyffe NOUS v2.1 Flask Server

Dual-Track, Physics-Grounded Conversational Reasoning Architecture
  - Four-Plane Orchestration Topology
  - Gemini 4 Hydrogen (`gemini-4-hydrogen`) Adapter with thinking_level
  - Isolated Scientific & Generalised Thompson Sampling Routers
  - Preserved 14 Immutable Theorems + 9-Step Snapshot Engine + SessionKG
"""
from __future__ import annotations

import os
import sys
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

load_dotenv(os.path.join(ROOT_DIR, ".env"))

from nous_v21.conversation_manager import WardenclyffeOrchestrator
from nous_v21.layer1_theorems import LAYER1_STORE, SYMBOLIC_FACTS


app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "wardenclyffe-nous-v21-dev")

STATE_DIR = "/tmp/wardenclyffe_v21_state" if os.getenv("VERCEL") else os.path.join(ROOT_DIR, "runtime_state")
_orchestrator = WardenclyffeOrchestrator(state_dir=STATE_DIR)


def get_orchestrator() -> WardenclyffeOrchestrator:
    return _orchestrator


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    body = request.get_json(force=True, silent=True) or {}
    query = str(body.get("message", "")).strip()
    if not query:
        return jsonify({"error": "empty query"}), 400
    feynman_level = body.get("feynman_level")
    if feynman_level is not None:
        try:
            feynman_level = int(feynman_level)
        except (TypeError, ValueError):
            feynman_level = None
    result = _orchestrator.handle_request(query=query, requested_feynman_level=feynman_level)
    return jsonify(result)


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    body = request.get_json(force=True, silent=True) or {}
    response_id = str(body.get("response_id", "")).strip()
    if not response_id:
        return jsonify({"error": "response_id is required"}), 400
    try:
        rec = _orchestrator.feedback.record_feedback(
            response_id=response_id,
            originality=body.get("originality"),
            articulation=body.get("articulation"),
            perceived_accuracy=body.get("perceived_accuracy"),
        )
        return jsonify({
            "status": "ok",
            "quality": rec.to_dict(),
            "route_stats": _orchestrator.router.get_all_stats(),
        })
    except KeyError as e:
        return jsonify({"error": str(e)}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/simulate", methods=["POST"])
def run_simulation():
    body = request.get_json(force=True, silent=True) or {}
    preset = str(body.get("preset", "kepler")).strip()
    n_steps = min(max(int(body.get("n_steps", 50)), 1), 1000)
    alpha = float(body.get("alpha", 1.0))
    res = _orchestrator.physics_adapter.run_simulation_preset(preset=preset, n_steps=n_steps, alpha=alpha)
    if "error" in res:
        return jsonify(res), 400
    return jsonify(res)


@app.route("/api/knowledge", methods=["GET"])
def get_knowledge():
    return jsonify({
        "curation": _orchestrator.curation.get_snapshot(),
        "session_kg": _orchestrator.session_kg.snapshot(),
        "scientific_memory": _orchestrator.sci_memory.retrieve_context(),
        "generalised_memory": _orchestrator.gen_memory.retrieve_context(),
    })


@app.route("/api/knowledge/verify", methods=["POST"])
def verify_pending_knowledge():
    body = request.get_json(force=True, silent=True) or {}
    fact_id = str(body.get("fact_id", "")).strip()
    verifier_id = str(body.get("verifier_id", "independent_scientific_reviewer")).strip()
    passed = bool(body.get("passed", True))
    notes = str(body.get("notes", "Verified independently against scope, units, and derivation.")).strip()
    if not fact_id:
        return jsonify({"error": "fact_id is required"}), 400
    try:
        updated = _orchestrator.curation.verify_pending_scientific_fact(
            fact_id=fact_id,
            verifier_id=verifier_id,
            passed=passed,
            verification_notes=notes,
        )
        return jsonify({"status": "ok", "fact": updated})
    except KeyError as e:
        return jsonify({"error": str(e)}), 404


@app.route("/api/knowledge/rollback", methods=["POST"])
def rollback_knowledge():
    body = request.get_json(force=True, silent=True) or {}
    fact_id = str(body.get("fact_id", "")).strip()
    reason = str(body.get("reason", "Operator rollback")).strip()
    if not fact_id:
        return jsonify({"error": "fact_id is required"}), 400
    try:
        updated = _orchestrator.curation.rollback_promotion(fact_id=fact_id, reason=reason)
        return jsonify({"status": "ok", "fact": updated})
    except KeyError as e:
        return jsonify({"error": str(e)}), 404


@app.route("/api/facts", methods=["GET"])
def list_layer1_facts():
    return jsonify({
        "integrity": LAYER1_STORE.verify_integrity(),
        "theorems": {
            fid: {
                "id": f.id,
                "name": f.name,
                "statement": f.statement,
                "equation_latex": f.equation_latex,
                "domain": f.domain,
                "confidence": f.confidence,
                "lifecycle_status": f.lifecycle_status,
            }
            for fid, f in SYMBOLIC_FACTS.items()
        },
    })


@app.route("/api/telemetry", methods=["GET"])
def get_telemetry():
    return jsonify({
        "version": "wardenclyffe-nous-v2.1",
        "session_id": _orchestrator.session_id,
        "model": {
            "active_model_id": _orchestrator.hydrogen.active_model_id,
            "use_hydrogen_adapter": _orchestrator.hydrogen.config.use_hydrogen_adapter,
            "rollback_model_id": _orchestrator.hydrogen.config.rollback_model_id,
        },
        "route_stats": _orchestrator.router.get_all_stats(),
        "layer1_integrity": LAYER1_STORE.verify_integrity(),
        "kg_stats": _orchestrator.session_kg.metrics(),
        "audit_events": _orchestrator.audit_logger.list_events(limit=30),
    })


@app.route("/api/reset", methods=["POST"])
def reset_session():
    global _orchestrator
    _orchestrator = WardenclyffeOrchestrator(state_dir=STATE_DIR)
    return jsonify({"status": "ok", "session_id": _orchestrator.session_id})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5070"))
    print("============================================================")
    print("  WARDENCLYFFE NOUS v2.1  --  Four-Plane Dual-Track AI")
    print(f"  http://127.0.0.1:{port}")
    print("============================================================")
    app.run(debug=False, port=port)
