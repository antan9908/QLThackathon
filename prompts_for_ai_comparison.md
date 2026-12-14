# Project prompt history for AI comparison

This file collects the project instructions and follow-up requests in chronological order so another AI can review the same direction and requirements.

> **Credential omitted:** An API key was provided during the conversation. It is intentionally not copied into this file. Configure credentials separately through a local secrets file or environment variable.

## 1. Project context

> for context we will be building the quantum circuit generator and simulations for this project

## 2. Product scope and circuit-routing requirements

> ok use qiskit llibraries to make it and we are only making the quantum circuit generator and simulations for the answers and make sure it follows these
>
> - Visually map the agentic loop: Plan → Generate Circuit → Simulate/Execute → Analyze Noise/Depth → Refine.
> - Show an LLM/RL agent taking a natural-language prompt (e.g. “Create a 3-qubit GHZ state optimized for linear hardware connectivity”).
> - Show it inserting SWAP gates to match a hardware coupling map and reducing CNOT count visually.

## 3. Backend-only implementation

> just do the backend code for now well think about deploying later

## 4. Reference project

> use this for reference [https://github.com/MainakVerse/Yajur-QCG](https://github.com/MainakVerse/Yajur-QCG)

## 5. Add a simple inspection UI

> ok give it a simple ui that can be for checking how it works

## 6. Run the app locally

> just make it run on local host now

## 7. Fix the coupling-map error

> running the examle prompt gives this error Only a single input coupling map can be used with transpile() if you need to target different coupling maps for different circuits you must call transpile() multiple times

## 8. Use Gemini for natural-language circuit planning

> i need a general prompt uderstanding model that understand even natura language requests instead of just a hard coded

The user also supplied a Gemini API key and requested that it be used. The credential itself is omitted above and must be loaded separately from local configuration.

## 9. Fix duplicate artifact download keys

> streamlit.errors.StreamlitDuplicateElementKey: There are multiple elements with the same `key='py_1ca4165acc'`. To fix this, please make sure that the `key` argument is unique for each element you create.
>
> File `C:\Users\ANTAN\Desktop\QLT\app.py`, line 194, in `<module>`:
>
> `_show_circuit_artifact("Refined GHZ Circuit", result["circuits"]["refined"], result["simulations"]["refined"])`
>
> File `C:\Users\ANTAN\Desktop\QLT\app.py`, line 134, in `_show_circuit_artifact`:
>
> `_artifact_controls(title.lower().replace(" ", "_"), summary)`
>
> File `C:\Users\ANTAN\Desktop\QLT\app.py`, line 71, in `_artifact_controls`:
>
> `d1.download_button("Download Python", python_source, file_name=f"{title}.py", mime="text/x-python", key=f"py_{artifact_id}", width="stretch")`
>
> this error appears in the circuit builder fix it

## 10. Add Bloch-sphere views

> so for a circuit can i show the bloch sphere representations for each qubit if yes add that in the project

## 11. Explain the circuit and simulation concepts

> ok everything seems good so far now teach me what every part means from the shots to noise to swap and cnot equivalent things and the graph

## 12. Make the circuit builder drag-and-drop

> make the circuit builder so that its like a drag and drop like scratch

## 13. This prompt-history export

> make a md file for all the prompts i have given so i can feed it to other ai for comparison

## Project boundaries to preserve

- Build the quantum circuit generator and simulations; deployment is a later decision.
- Use Qiskit for circuit creation, transpilation, and simulation.
- Interpret natural-language circuit requests with Gemini and validate generated gate plans before execution.
- Keep the agent loop visible: plan, generate, simulate/execute, analyze noise/depth, refine.
- Show hardware connectivity, routing SWAPs, and CNOT-equivalent costs.
- Provide circuit artifacts and a Scratch-like drag-and-drop builder with simple gates separated into menus.
- Show a Bloch sphere for each qubit and explain ideal-versus-noisy measurement results.
