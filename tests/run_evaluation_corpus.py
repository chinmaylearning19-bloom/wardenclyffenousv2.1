"""
run_evaluation_corpus.py — Offline Routing & Classification Evaluation
"""
from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from nous_v21.orchestrator import WardenclyffeOrchestrator


def main():
    orch = WardenclyffeOrchestrator()
    cases = [
        ("SCIENTIFIC", "What is the Margolus-Levitin bound?"),
        ("SCIENTIFIC", "Compute the Margolus-Levitin bound for 1.5e-18 J."),
        ("GENERALISED", "Draft 3 bullet points for a project update email."),
        ("MIXED", "Compare the physics of battery energy density with the market implications."),
        ("UNCERTAIN", "Explain the bound"),
    ]
    passed = 0
    for expected, q in cases:
        res = orch.handle_request(q)
        got = res["classification"]["domain"]
        ok = got == expected
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] expected={expected:11s} got={got:11s} path={res['policy_path']} feynman={res['feynman_applies']}")
    print(f"Total: {passed}/{len(cases)}")


if __name__ == "__main__":
    main()
