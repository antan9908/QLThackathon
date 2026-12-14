export default function (component) {
  const { parentElement, data, setStateValue } = component;
  const builder = parentElement.querySelector("#builder");
  const undoButton = parentElement.querySelector("#undo");
  const addStepButton = parentElement.querySelector("#add-step");
  const clearButton = parentElement.querySelector("#clear");

  let operations = structuredClone(data?.operations ?? []);
  let columns = Math.max(5, Number(data?.columns ?? 5));
  let activeDrag = null;

  function publish() {
    operations.sort((a, b) => a.column - b.column || a.order - b.order);
    setStateValue("operations", operations);
    setStateValue("columns", columns);
    render();
  }

  function removeOperation(id) {
    operations = operations.filter((op) => op.id !== id);
    publish();
  }

  function render() {
    const qubits = Number(data?.num_qubits ?? 3);
    builder.replaceChildren();
    const palette = document.createElement("aside");
    palette.className = "palette";
    const gridScroll = document.createElement("main");
    gridScroll.className = "grid-scroll";
    const note = document.createElement("p");
    note.className = "grid-note";
    note.textContent = "Drop gates into a step. Drag blocks to move them; hover and click × to remove.";
    gridScroll.append(note);
    builder.append(palette, gridScroll);

    const categories = [
      { title: "Basic gates", gates: ["H", "X", "Y", "Z", "S", "T"] },
      { title: "Rotations", gates: ["RX", "RY", "RZ"] },
      { title: "Controlled gates", gates: ["CX", "CZ", "CP", "SWAP"] },
    ];
    for (const category of categories) {
      const section = document.createElement("section");
      section.className = "category";
      const heading = document.createElement("div");
      heading.className = "category-title";
      heading.textContent = category.title;
      const list = document.createElement("div");
      list.className = "gate-list";
      for (const gate of category.gates) {
        const chip = document.createElement("div");
        chip.className = "gate-chip";
        chip.textContent = gate;
        chip.draggable = true;
        chip.addEventListener("dragstart", (event) => {
          activeDrag = { kind: "new", gate: gate.toLowerCase() };
          event.dataTransfer.effectAllowed = "copyMove";
          event.dataTransfer.setData("text/plain", JSON.stringify(activeDrag));
        });
        list.append(chip);
      }
      section.append(heading, list);
      palette.append(section);
    }

    const table = document.createElement("table");
    table.className = "circuit";
    const header = document.createElement("tr");
    const wireHead = document.createElement("th");
    wireHead.className = "wire-label";
    wireHead.textContent = "Wire";
    header.append(wireHead);
    for (let col = 0; col < columns; col++) {
      const th = document.createElement("th");
      th.textContent = `STEP ${String(col + 1).padStart(2, "0")}`;
      header.append(th);
    }
    table.append(header);

    for (let wire = 0; wire < qubits; wire++) {
      const row = document.createElement("tr");
      const labelCell = document.createElement("th");
      labelCell.className = "wire-label";
      const label = document.createElement("span");
      label.className = "wire-tag";
      label.textContent = `q${wire}`;
      labelCell.append(label);
      row.append(labelCell);
      for (let col = 0; col < columns; col++) {
        const td = document.createElement("td");
        const cell = document.createElement("div");
        cell.className = "cell";
        cell.tabIndex = 0;
        cell.setAttribute("aria-label", `Drop a gate on q${wire}, step ${col + 1}`);
        cell.addEventListener("dragover", (event) => {
          event.preventDefault();
          cell.classList.add("drop-over");
        });
        cell.addEventListener("dragleave", () => cell.classList.remove("drop-over"));
        cell.addEventListener("drop", (event) => {
          event.preventDefault();
          cell.classList.remove("drop-over");
          let payload = activeDrag;
          try { payload = JSON.parse(event.dataTransfer.getData("text/plain")) || payload; } catch (_) {}
          if (!payload) return;
          if (payload.kind === "move") {
            const moving = operations.find((op) => op.id === payload.id);
            if (!moving) return;
            const offset = wire - moving.qubits[0];
            const nextWires = moving.qubits.map((q) => q + offset);
            if (nextWires.some((q) => q < 0 || q >= qubits)) return;
            const otherAtStep = operations.filter((op) => op.id !== moving.id && op.column === col);
            if (otherAtStep.some((op) => op.qubits.some((q) => nextWires.includes(q)))) return;
            moving.qubits = nextWires;
            moving.column = col;
            publish();
            return;
          }
          const twoQubit = ["cx", "cz", "cp", "swap"].includes(payload.gate);
          const partner = wire + 1 < qubits ? wire + 1 : wire - 1;
          if (twoQubit && partner < 0) return;
          const wires = twoQubit ? [wire, partner] : [wire];
          const occupied = operations.some((op) => op.column === col && op.qubits.some((q) => wires.includes(q)));
          if (occupied) {
            note.textContent = "Those wire slots are already occupied in this step. Drop the gate in another step.";
            return;
          }
          const id = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
          operations.push({ id, gate: payload.gate, qubits: wires, column: col, order: operations.length, angle: Math.PI / 2 });
          activeDrag = null;
          publish();
        });

        const placedOps = operations.filter((op) => op.qubits.includes(wire) && op.column === col);
        if (!placedOps.length) {
          const empty = document.createElement("span");
          empty.className = "empty";
          empty.textContent = "+";
          cell.append(empty);
        }
        for (const op of placedOps) {
          const gateBlock = document.createElement("div");
          gateBlock.className = `placed ${op.qubits.length === 2 ? "multi" : ""}`;
          gateBlock.draggable = true;
          gateBlock.textContent = op.qubits.length === 2 && op.gate === "cx"
            ? (wire === op.qubits[0] ? "●" : "⊕")
            : op.qubits.length === 2 && op.gate === "cz"
              ? "●"
              : op.qubits.length === 2 && op.gate === "cp"
                ? (wire === op.qubits[0] ? "●" : "P")
              : op.qubits.length === 2
                ? "×"
                : op.gate.toUpperCase();
          if (["rx", "ry", "rz", "cp"].includes(op.gate)) gateBlock.title = `${op.gate.toUpperCase()}(${Number(op.angle).toFixed(2)} rad)`;
          gateBlock.addEventListener("dragstart", (event) => {
            activeDrag = { kind: "move", id: op.id };
            event.dataTransfer.effectAllowed = "move";
            event.dataTransfer.setData("text/plain", JSON.stringify(activeDrag));
          });
          const remove = document.createElement("button");
          remove.type = "button";
          remove.className = "remove";
          remove.textContent = "×";
          remove.title = "Remove gate";
          remove.addEventListener("click", (event) => { event.stopPropagation(); removeOperation(op.id); });
          gateBlock.append(remove);
          cell.append(gateBlock);
        }
        td.append(cell);
        row.append(td);
      }
      table.append(row);
    }
    gridScroll.append(table);
    const footer = document.createElement("div");
    footer.className = "footer-hint";
    footer.textContent = "CX, CZ, CP, and SWAP drop onto a wire and connect to the neighboring wire. Drag a placed gate to another step or wire.";
    gridScroll.append(footer);
    undoButton.disabled = operations.length === 0;
  }

  undoButton.onclick = () => { operations.pop(); publish(); };
  addStepButton.onclick = () => { columns += 1; publish(); };
  clearButton.onclick = () => { operations = []; columns = 5; publish(); };
  render();
}
