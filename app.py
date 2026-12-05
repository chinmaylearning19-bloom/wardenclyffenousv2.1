"""
app.py — Wardenclyffe NOUS v2.1 Flask Server (Simplified Dual-Track Architecture)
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

from nous_v21.orchestrator import WardenclyffeOrchestrator
from nous_v21.symbolic_facts import SYMBOLIC_FACTS


app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "wardenclyffe-nous-v21-dev")

STATE_DIR = "/tmp/wardenclyffe_v21_state" if os.getenv("VERCEL") else os.path.join(ROOT_DIR, "runtime_state")
_orchestrator = WardenclyffeOrchestrator(state_dir=STATE_DIR)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET", "POST"])
def health():
    override_key = (request.headers.get("X-Gemini-Api-Key") or "").strip() or None
    if request.method == "POST":
        body = request.get_json(force=True, silent=True) or {}
        override_key = (body.get("api_key") or override_key or "").strip() or None
    status = _orchestrator.hydrogen.check_connection(override_key=override_key)
    return jsonify(status)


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
    override_key = (request.headers.get("X-Gemini-Api-Key") or "").strip() or None
    result = _orchestrator.handle_request(
        query=query,
        requested_feynman_level=feynman_level,
        api_key_override=override_key,
    )
    return jsonify(result)


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    body = request.get_json(force=True, silent=True) or {}
    response_id = str(body.get("response_id", "")).strip()
    if not response_id:
        return jsonify({"error": "response_id is required"}), 400
    try:
        tq = _orchestrator.record_feedback(
            response_id=response_id,
            originality=body.get("originality"),
            articulation=body.get("articulation"),
            perceived_accuracy=body.get("perceived_accuracy"),
        )
        return jsonify({
            "status": "ok",
            "quality": tq.to_dict(),
            "route_stats": _orchestrator.router.get_all_stats(),
        })
    except KeyError as e:
        return jsonify({"error": str(e)}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/facts", methods=["GET"])
def list_facts():
    return jsonify({
        "count": len(SYMBOLIC_FACTS),
        "theorems": {
            fid: {
                "id": f.id,
                "name": f.name,
                "statement": f.statement,
                "equation_latex": f.equation_latex,
                "domain": f.domain,
            }
            for fid, f in SYMBOLIC_FACTS.items()
        },
    })


@app.route("/api/telemetry", methods=["GET"])
def get_telemetry():
    return jsonify({
        "version": "wardenclyffe-nous-v2.1",
        "session_id": _orchestrator.session_id,
        "model_id": _orchestrator.hydrogen.active_model_id,
        "has_server_api_key": _orchestrator.hydrogen.has_api_key(),
        "route_stats": _orchestrator.router.get_all_stats(),
        "theorem_count": len(SYMBOLIC_FACTS),
    })


@app.route("/api/reset", methods=["POST"])
def reset_session():
    global _orchestrator
    _orchestrator = WardenclyffeOrchestrator(state_dir=STATE_DIR)
    return jsonify({"status": "ok", "session_id": _orchestrator.session_id})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5070"))
    print("============================================================")
    print("  WARDENCLYFFE NOUS v2.1  --  Dual-Track Physics Chatbot")
    print(f"  http://127.0.0.1:{port}")
    print("============================================================")
    app.run(debug=False, port=port)
