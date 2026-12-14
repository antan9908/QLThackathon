# Qubit Research Circuit API

Backend and a small local inspection UI for the circuit generation workflow:

**Plan → Generate Circuit → Simulate / Execute → Analyze Noise / Depth → Refine**

The local Qwen2.5 planner interprets natural-language circuit objectives and returns a gate plan; Gemini is the automatic fallback when the local model is unavailable or returns an invalid plan. The backend validates the plan, checks proposed refinements for unitary equivalence, then uses Qiskit to route and simulate it with ideal and noisy Qiskit Aer runs. Generated circuits support H, X, Y, Z, S, T, RX, RY, RZ, CX, CZ, CP, SWAP, CCX, MCX, and MCP, with circuits limited to eight qubits and 256 operations. The planner can identify an answer register so ancilla measurements do not obscure algorithm output. Artifacts include rotatable 3D circuit models with gate blocks, interactive 3D Bloch spheres, gate counts, SWAPs, CNOT-equivalent cost, depth, and downloads for Qiskit Python, OpenQASM 3, and JSON. The Streamlit page also includes a drag-and-drop wire grid with basic, rotation, and controlled-gate palettes.

## Run the UI

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

To run the API separately, use `uvicorn backend:app --reload` and open `/docs`. The planner tries the local `qwen2.5:3b` model through Ollama first, asks it once to repair a malformed or unbuildable plan, and then uses Gemini (`gemini-3.8-flash`) if local planning still fails. Keep the Ollama app/service running and pull the model with `ollama pull qwen2.5:3b`. Gemini credentials are loaded from `.streamlit/secrets.toml` or the `GEMINI_API_KEY` environment variable. Gemini requests are limited to one at a time and at least five seconds apart; a Gemini 429 response triggers a cooldown based on `Retry-After` (or 60 seconds if none is provided). Set `OLLAMA_MODEL` to choose another local model, or `OLLAMA_BASE_URL` for a non-default local Ollama server. Noise results are simulator estimates, not hardware measurements.

Explicit gate instructions are checked against the generated plan for gate, qubit, order, and numeric angle consistency. Gemini responses are validated against Qiskit and the prompt before use; one compact repair request is allowed if validation fails. Gemini does not generate a second copy of the circuit for refinement, which keeps responses smaller. Local planning, including a repair attempt, has a 20-second default time limit; a timeout moves directly to Gemini when configured. Gemini calls have a 20-second default timeout. Set `OLLAMA_TIMEOUT_SECONDS` or `GEMINI_TIMEOUT_SECONDS` to change these limits. Successful plans are cached in process memory by prompt and planner configuration (up to 128 prompts), so changing shots, noise, or seed reuses the plan. Routed measurement counts are mapped back to logical qubit order, and the UI can report only the answer register when a plan specifies output qubits. The experiment view reports planner, equivalence, routing, simulation, and total timings. Run `python benchmarks/prompt_benchmark.py` to test the bundled algorithm and state-preparation prompts end to end.
