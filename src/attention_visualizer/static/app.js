/* =========================================================================
   TRANSFORMER ATTENTION VISUALIZER - FRONTEND ENGINE
   ========================================================================= */

const state = {
    text: "The bank of the river was covered in green moss.",
    modelType: "qwen",
    layerIdx: 0,
    numLayers: 24,
    numHeads: 14,
    headDim: 64,
    activeHeads: [0, 1, 2, 3],
    selectedSingleHead: 0,
    temperature: 1.0,
    topK: 50,
    topP: 0.90,

    // API Data
    tokens: [],
    attentions: [], // Shape: [heads, seq, seq]
    device: "cpu",
    mode: "transformers",
    modelId: "",
    modelLoaded: false,
    candidates: [],

    // UI
    activeTab: "heatmap-tab"
};

const API_URL = "";
let branchDebounceTimer = null;
let branchAbortController = null;
let branchSeq = 0;
let analyzeAbortController = null;
let analyzeSeq = 0;
let connectionsRafId = null;
let resizeTimer = null;

function formatErrorDetail(detail, fallback = "Server rejected request.") {
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail)) {
        const msgs = detail
            .map(item => (item && typeof item.msg === "string" ? item.msg : JSON.stringify(item)))
            .filter(Boolean);
        if (msgs.length > 0) return msgs.join("; ");
    }
    if (detail && typeof detail === "object") return JSON.stringify(detail);
    return fallback;
}

function escapeHtml(value) {
    return String(value)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function logConsole(message, type = "info") {
    const consoleBox = document.getElementById("console-logs");
    if (!consoleBox) return;

    const logItem = document.createElement("div");
    const timestamp = new Date().toLocaleTimeString();

    if (type === "success") logItem.className = "log-success";
    else if (type === "warning") logItem.className = "log-warning";
    else if (type === "error") logItem.className = "log-error";

    logItem.textContent = `[${timestamp}] ${message}`;
    consoleBox.appendChild(logItem);
    consoleBox.scrollTop = consoleBox.scrollHeight;
}

function syncLayerControls() {
    const layerGroup = document.getElementById("layer-selector-group");
    const layerSelect = document.getElementById("layer-select");
    const layerVal = document.getElementById("layer-val");
    const layerMaxLabel = document.getElementById("layer-max-label");
    const helpText = document.getElementById("model-help");

    const maxLayer = Math.max(0, state.numLayers - 1);
    if (layerSelect) {
        layerSelect.max = String(maxLayer);
        if (state.layerIdx > maxLayer) {
            state.layerIdx = maxLayer;
            layerSelect.value = String(maxLayer);
        }
        layerSelect.disabled = state.modelType === "custom";
    }
    if (layerVal) {
        layerVal.textContent = state.modelType === "custom" ? "N/A" : String(state.layerIdx);
    }
    if (layerMaxLabel) {
        layerMaxLabel.textContent = `Layer ${maxLayer} (Output)`;
    }
    if (layerGroup) {
        layerGroup.classList.toggle("control-disabled", state.modelType === "custom");
    }
    if (helpText) {
        helpText.textContent = state.modelType === "custom"
            ? "Single-layer custom PyTorch Multihead Attention over input embeddings."
            : `Contextual causal attention weights (${state.modelId || "Transformer"}).`;
    }
}

async function checkDeviceStatus() {
    const badge = document.getElementById("device-status");
    try {
        const res = await fetch(`${API_URL}/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();

        state.device = data.device || "cpu";
        state.mode = data.mode || "transformers";
        state.modelId = data.model_id || "";
        state.modelLoaded = Boolean(data.loaded);
        if (Number.isInteger(data.num_layers) && data.num_layers > 0) {
            state.numLayers = data.num_layers;
        }
        if (Number.isInteger(data.num_heads) && data.num_heads > 0) {
            state.numHeads = data.num_heads;
            state.activeHeads = state.activeHeads.filter(h => h < state.numHeads);
            if (state.activeHeads.length === 0) {
                state.activeHeads = Array.from({ length: Math.min(4, state.numHeads) }, (_, i) => i);
            }
        }
        if (Number.isInteger(data.head_dim) && data.head_dim > 0) {
            state.headDim = data.head_dim;
        }

        if (badge) {
            const safeDeviceClass = /^[a-z0-9-]+$/i.test(state.device) ? state.device.toLowerCase() : "cpu";
            const modeTag = state.mode === "demo" ? " (DEMO)" : "";
            badge.className = `status-badge ${safeDeviceClass}-active`;
            badge.innerHTML = `<span class="indicator"></span> Device: ${escapeHtml(state.device.toUpperCase())}${modeTag}`;
        }

        syncLayerControls();
        initHeadSelector(state.numHeads);
        logConsole(
            `Connected to FastAPI backend on ${state.device.toUpperCase()} [${state.mode}: ${state.modelId}].`,
            "success"
        );
        return true;
    } catch (_err) {
        logConsole("FastAPI backend offline. Please ensure the backend server is running.", "error");
        if (badge) {
            badge.className = "status-badge";
            badge.innerHTML = `<span class="indicator"></span> Backend: Offline`;
        }
        return false;
    }
}

function initHeadSelector(numHeads = state.numHeads) {
    const container = document.getElementById("head-grid-container");
    if (!container) return;
    state.numHeads = numHeads;
    container.innerHTML = "";

    for (let i = 0; i < numHeads; i++) {
        const label = document.createElement("label");
        label.className = "head-check-container";

        const input = document.createElement("input");
        input.type = "checkbox";
        input.dataset.head = String(i);
        input.checked = state.activeHeads.includes(i);

        const tile = document.createElement("span");
        tile.className = "head-tile";
        tile.textContent = `H${i}`;

        label.appendChild(input);
        label.appendChild(tile);
        container.appendChild(label);

        input.addEventListener("change", (e) => {
            const headIdx = parseInt(e.target.dataset.head, 10);
            if (e.target.checked) {
                if (!state.activeHeads.includes(headIdx)) state.activeHeads.push(headIdx);
                state.selectedSingleHead = headIdx;
            } else {
                state.activeHeads = state.activeHeads.filter(h => h !== headIdx);
                if (state.selectedSingleHead === headIdx && state.activeHeads.length > 0) {
                    state.selectedSingleHead = state.activeHeads[0];
                }
            }
            updateViews();
        });
    }
}

function renderHeatmap() {
    const grid = document.getElementById("attention-heatmap-grid");
    const yLabels = document.getElementById("heatmap-y-labels");
    const xLabels = document.getElementById("heatmap-x-labels");
    const tooltip = document.getElementById("heatmap-cell-tooltip");

    if (!grid || !yLabels || !xLabels) return;

    grid.innerHTML = "";
    yLabels.innerHTML = "";
    xLabels.innerHTML = "";

    const seqLen = state.tokens.length;
    if (seqLen === 0) {
        grid.textContent = "No prompt analyzed yet. Enter text and click Run Analysis.";
        return;
    }
    if (state.activeHeads.length === 0) {
        grid.textContent = "Select at least one attention head to display the heatmap.";
        return;
    }

    const avgMatrix = getAverageAttentionMatrix();
    grid.style.gridTemplateColumns = `repeat(${seqLen}, 32px)`;
    grid.style.gridTemplateRows = `repeat(${seqLen}, 32px)`;
    xLabels.style.gridTemplateColumns = `repeat(${seqLen}, 32px)`;
    yLabels.style.gridTemplateRows = `repeat(${seqLen}, 32px)`;

    state.tokens.forEach((tok) => {
        const yDiv = document.createElement("div");
        yDiv.style.height = "32px";
        yDiv.style.lineHeight = "32px";
        yDiv.textContent = tok;
        yLabels.appendChild(yDiv);

        const xDiv = document.createElement("div");
        xDiv.style.width = "32px";
        xDiv.textContent = tok;
        xLabels.appendChild(xDiv);
    });

    for (let q = 0; q < seqLen; q++) {
        for (let k = 0; k < seqLen; k++) {
            const cell = document.createElement("div");
            cell.className = "heatmap-cell";
            const weight = avgMatrix[q]?.[k] ?? 0;

            let bgStyle;
            if (weight < 0.05) {
                bgStyle = `hsla(230, 20%, 15%, ${0.1 + weight * 2})`;
            } else if (weight < 0.5) {
                const hue = 235 + (weight * 2 * 30);
                bgStyle = `hsla(${hue}, 80%, 55%, ${0.3 + weight * 1.2})`;
            } else {
                const hue = 265 - ((weight - 0.5) * 2 * 230);
                bgStyle = `hsla(${hue}, 95%, 55%, ${0.8 + (weight - 0.5) * 0.4})`;
            }

            cell.style.backgroundColor = bgStyle;
            cell.style.width = "32px";
            cell.style.height = "32px";

            cell.addEventListener("mouseenter", () => {
                cell.style.borderColor = "var(--text-primary)";
                cell.style.borderWidth = "1.5px";
                if (tooltip) {
                    const qEsc = escapeHtml(state.tokens[q]);
                    const kEsc = escapeHtml(state.tokens[k]);
                    tooltip.innerHTML = `Query: "<strong>${qEsc}</strong>" ➔ Key: "<strong>${kEsc}</strong>" | weight: <strong>${weight.toFixed(4)}</strong>`;
                }
            });

            cell.addEventListener("mouseleave", () => {
                cell.style.borderColor = "transparent";
                if (tooltip) {
                    tooltip.textContent = "Click any cell to inspect attention statistics and per-head weights.";
                }
            });

            cell.addEventListener("click", () => {
                openMathDrawer(q, k, weight, avgMatrix);
            });

            grid.appendChild(cell);
        }
    }
}

function renderConnections() {
    const srcCol = document.getElementById("source-tokens-column");
    const tgtCol = document.getElementById("target-tokens-column");
    const svg = document.getElementById("connections-svg");

    if (!srcCol || !tgtCol || !svg) return;

    srcCol.innerHTML = "";
    tgtCol.innerHTML = "";
    svg.innerHTML = "";

    if (connectionsRafId !== null) {
        cancelAnimationFrame(connectionsRafId);
        connectionsRafId = null;
    }

    const seqLen = state.tokens.length;
    if (seqLen === 0) return;
    if (state.activeHeads.length === 0) {
        const notice = document.createElement("div");
        notice.style.color = "var(--text-muted)";
        notice.style.fontSize = "0.8rem";
        notice.textContent = "Select at least one attention head to draw connections.";
        srcCol.appendChild(notice);
        return;
    }

    state.tokens.forEach((tok, idx) => {
        const srcNode = document.createElement("div");
        srcNode.className = "token-node";
        srcNode.textContent = tok;
        srcNode.dataset.idx = String(idx);
        srcCol.appendChild(srcNode);

        const tgtNode = document.createElement("div");
        tgtNode.className = "token-node";
        tgtNode.textContent = tok;
        tgtNode.dataset.idx = String(idx);
        tgtCol.appendChild(tgtNode);
    });

    connectionsRafId = requestAnimationFrame(() => {
        connectionsRafId = null;
        if (!svg.isConnected) return;
        const svgRect = svg.getBoundingClientRect();
        if (svgRect.width <= 0) return;
        const srcNodes = srcCol.querySelectorAll(".token-node");
        const tgtNodes = tgtCol.querySelectorAll(".token-node");
        const count = Math.min(seqLen, srcNodes.length, tgtNodes.length);
        const headsToRender = state.activeHeads;

        for (let q = 0; q < count; q++) {
            const srcRect = srcNodes[q].getBoundingClientRect();
            const y1 = (srcRect.top + srcRect.height / 2) - svgRect.top;

            for (let k = 0; k < count; k++) {
                const tgtRect = tgtNodes[k].getBoundingClientRect();
                const y2 = (tgtRect.top + tgtRect.height / 2) - svgRect.top;

                headsToRender.forEach(headIdx => {
                    const weight = state.attentions[headIdx]?.[q]?.[k] ?? 0;
                    if (weight > 0.02) {
                        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
                        const x1 = 0;
                        const x2 = svgRect.width;
                        const cp1x = x1 + (x2 - x1) * 0.45;
                        const cp2x = x2 - (x2 - x1) * 0.45;

                        path.setAttribute("d", `M ${x1},${y1} C ${cp1x},${y1} ${cp2x},${y2} ${x2},${y2}`);
                        path.setAttribute("stroke-width", String(1 + weight * 12));

                        const headHue = (headIdx * 25) % 360;
                        path.setAttribute("stroke", `hsla(${headHue}, 85%, 60%, ${0.1 + weight * 0.85})`);
                        path.dataset.query = String(q);
                        path.dataset.key = String(k);
                        path.dataset.weight = String(weight);
                        svg.appendChild(path);
                    }
                });
            }
        }

        const paths = svg.querySelectorAll("path");
        srcNodes.forEach(node => {
            node.addEventListener("mouseenter", () => {
                const idx = parseInt(node.dataset.idx, 10);
                srcNodes.forEach(n => {
                    if (parseInt(n.dataset.idx, 10) !== idx) n.classList.add("dimmed");
                });
                paths.forEach(p => {
                    if (parseInt(p.dataset.query, 10) === idx) {
                        p.setAttribute("stroke-opacity", "1");
                        p.setAttribute("stroke-width", String((1 + parseFloat(p.dataset.weight) * 12) * 1.5));
                    } else {
                        p.setAttribute("opacity", "0.08");
                    }
                });
            });
            node.addEventListener("mouseleave", () => {
                srcNodes.forEach(n => { n.className = "token-node"; });
                paths.forEach(p => {
                    p.removeAttribute("opacity");
                    p.removeAttribute("stroke-opacity");
                    p.setAttribute("stroke-width", String(1 + parseFloat(p.dataset.weight) * 12));
                });
            });
        });

        tgtNodes.forEach(node => {
            node.addEventListener("mouseenter", () => {
                const idx = parseInt(node.dataset.idx, 10);
                tgtNodes.forEach(n => {
                    if (parseInt(n.dataset.idx, 10) !== idx) n.classList.add("dimmed");
                });
                paths.forEach(p => {
                    if (parseInt(p.dataset.key, 10) === idx) {
                        p.setAttribute("stroke-opacity", "1");
                        p.setAttribute("stroke-width", String((1 + parseFloat(p.dataset.weight) * 12) * 1.5));
                    } else {
                        p.setAttribute("opacity", "0.08");
                    }
                });
            });
            node.addEventListener("mouseleave", () => {
                tgtNodes.forEach(n => { n.className = "token-node"; });
                paths.forEach(p => {
                    p.removeAttribute("opacity");
                    p.removeAttribute("stroke-opacity");
                    p.setAttribute("stroke-width", String(1 + parseFloat(p.dataset.weight) * 12));
                });
            });
        });
    });
}

function renderMultiheadGrid() {
    const container = document.getElementById("multihead-grid-container-view");
    const subtitle = document.getElementById("multihead-subtitle");
    if (!container) return;
    container.innerHTML = "";

    const numHeads = state.attentions.length;
    const seqLen = state.tokens.length;

    if (subtitle && numHeads > 0) {
        subtitle.textContent = `Scan and compare attention weight signatures across all ${numHeads} heads simultaneously.`;
    }

    if (numHeads === 0 || seqLen === 0) {
        container.textContent = "No data analyzed yet.";
        return;
    }

    for (let h = 0; h < numHeads; h++) {
        const card = document.createElement("div");
        card.className = `multihead-card ${state.activeHeads.includes(h) ? "active-head" : ""}`;

        const title = document.createElement("div");
        title.className = "multihead-title";
        title.textContent = `Head ${h}`;
        card.appendChild(title);

        const miniGrid = document.createElement("div");
        miniGrid.className = "multihead-mini-grid";
        miniGrid.style.gridTemplateColumns = `repeat(${seqLen}, 6px)`;

        for (let q = 0; q < seqLen; q++) {
            for (let k = 0; k < seqLen; k++) {
                const cell = document.createElement("div");
                cell.className = "mini-cell";
                const w = state.attentions[h]?.[q]?.[k] ?? 0;

                let bg;
                if (w < 0.05) bg = "hsla(230, 20%, 20%, 0.4)";
                else if (w < 0.4) bg = "var(--accent-indigo)";
                else bg = "var(--accent-amber)";

                cell.style.backgroundColor = bg;
                miniGrid.appendChild(cell);
            }
        }

        card.appendChild(miniGrid);

        card.addEventListener("click", () => {
            if (state.activeHeads.includes(h)) {
                state.activeHeads = state.activeHeads.filter(head => head !== h);
            } else {
                state.activeHeads.push(h);
            }
            initHeadSelector(numHeads);
            renderMultiheadGrid();
            logConsole(`Toggled visualization parameters for Head ${h}.`);
        });

        container.appendChild(card);
    }
}

function renderD3Tree() {
    const canvas = document.getElementById("d3-tree-canvas");
    if (!canvas) return;
    canvas.innerHTML = "";

    if (state.candidates.length === 0) {
        const empty = document.createElement("div");
        empty.style.color = "var(--text-muted)";
        empty.style.fontSize = "0.8rem";
        empty.style.padding = "20px";
        empty.textContent = "No branch paths loaded. Click Run Analysis first.";
        canvas.appendChild(empty);
        return;
    }

    if (typeof d3 === "undefined") {
        const fallback = document.createElement("div");
        fallback.style.color = "var(--text-muted)";
        fallback.style.fontSize = "0.8rem";
        fallback.style.padding = "20px";
        fallback.textContent = "D3.js failed to load (offline mode). Next-token candidates: "
            + state.candidates.map(c => `"${c.token}" (${(c.prob * 100).toFixed(1)}%)`).join(", ");
        canvas.appendChild(fallback);
        return;
    }

    const treeData = {
        name: state.tokens[state.tokens.length - 1] || "Context",
        children: state.candidates.map(cand => ({
            name: cand.token,
            prob: cand.prob
        }))
    };

    const width = canvas.clientWidth || 700;
    const height = 360;

    const svg = d3.select("#d3-tree-canvas")
        .append("svg")
        .attr("width", "100%")
        .attr("height", height)
        .append("g")
        .attr("transform", "translate(120, 20)");

    const treeLayout = d3.tree().size([height - 60, Math.max(120, width - 280)]);
    const root = d3.hierarchy(treeData);
    treeLayout(root);

    svg.selectAll(".link")
        .data(root.links())
        .enter()
        .append("path")
        .attr("class", d => `link ${Number.isFinite(d.target.data.prob) && d.target.data.prob > 0.4 ? "high-probability" : ""}`)
        .attr("d", d3.linkHorizontal()
            .x(d => d.y)
            .y(d => d.x))
        .attr("stroke-width", d => Number.isFinite(d.target.data.prob) ? 1.5 + d.target.data.prob * 10 : 2);

    const node = svg.selectAll(".node")
        .data(root.descendants())
        .enter()
        .append("g")
        .attr("class", d => `node ${d.children ? "parent" : "leaf"}`)
        .attr("transform", d => `translate(${d.y},${d.x})`);

    node.append("circle")
        .attr("r", d => Number.isFinite(d.data.prob) ? 6 + d.data.prob * 8 : 8)
        .on("click", (_event, d) => {
            if (!d.children) {
                const cleanToken = d.data.name;
                state.text += cleanToken;
                const inputField = document.getElementById("playground-input");
                if (inputField) inputField.value = state.text;
                logConsole(`Branched token sequence ➔ appended "${cleanToken.trim()}"`);
                runFullAnalysis();
            }
        });

    node.append("text")
        .attr("dy", ".35em")
        .attr("x", d => d.children ? -12 : 12)
        .style("text-anchor", d => d.children ? "end" : "start")
        .text(d => Number.isFinite(d.data.prob) ? `"${d.data.name}" (${(d.data.prob * 100).toFixed(1)}%)` : d.data.name);
}

function getAverageAttentionMatrix() {
    const seqLen = state.tokens.length;
    if (seqLen === 0 || state.attentions.length === 0 || state.activeHeads.length === 0) return [];

    const validHeads = state.activeHeads.filter(headIdx => Boolean(state.attentions[headIdx]));
    if (validHeads.length === 0) return [];
    const avgMatrix = Array.from({ length: seqLen }, () => Array(seqLen).fill(0));

    for (let q = 0; q < seqLen; q++) {
        for (let k = 0; k < seqLen; k++) {
            let sum = 0;
            validHeads.forEach(headIdx => {
                sum += state.attentions[headIdx]?.[q]?.[k] ?? 0;
            });
            avgMatrix[q][k] = sum / validHeads.length;
        }
    }
    return avgMatrix;
}

function openMathDrawer(qIdx, kIdx, weight, avgMatrix) {
    const drawer = document.getElementById("math-details-drawer");
    const body = document.getElementById("math-details-body");
    if (!drawer || !body) return;

    const qToken = escapeHtml(state.tokens[qIdx]);
    const kToken = escapeHtml(state.tokens[kIdx]);
    const headDim = state.headDim || 64;
    const scale = Math.sqrt(headDim).toFixed(2);
    const activeHeads = state.activeHeads;

    const row = avgMatrix[qIdx] || [];
    let entropy = 0;
    for (const p of row) {
        if (p > 1e-12) entropy -= p * Math.log2(p);
    }
    const maxSupport = state.modelType === "custom" ? row.length : Math.min(row.length, qIdx + 1);
    const maxEntropy = maxSupport > 1 ? Math.log2(maxSupport) : 0;
    const headCountLabel = `${activeHeads.length} active ${activeHeads.length === 1 ? "head" : "heads"}`;

    const topKeys = row
        .map((p, idx) => ({ idx, token: state.tokens[idx], prob: p }))
        .sort((a, b) => b.prob - a.prob)
        .slice(0, 5);

    const perHeadRows = state.attentions
        .map((headMatrix, h) => {
            const w = headMatrix?.[qIdx]?.[kIdx] ?? 0;
            const activeBadge = activeHeads.includes(h) ? "active" : "";
            return `<div class="head-stat-row ${activeBadge}"><span>H${h}</span><span>${(w * 100).toFixed(2)}%</span></div>`;
        })
        .join("");

    const topKeyRows = topKeys
        .map(item => `<div class="head-stat-row"><span>[${item.idx}] "${escapeHtml(item.token)}"</span><span>${(item.prob * 100).toFixed(2)}%</span></div>`)
        .join("");

    body.innerHTML = `
        <div class="math-section">
            <h4>Selected Token Pair</h4>
            <div>Query (Row ${qIdx}): <strong>"${qToken}"</strong></div>
            <div>Key (Column ${kIdx}): <strong>"${kToken}"</strong></div>
        </div>

        <div class="math-section">
            <h4>1. Scaled Dot-Product Attention</h4>
            <div class="math-formula">Attention(Q, K, V) = softmax(Q K<sup>T</sup> / &radic;${headDim}) V</div>
            <div style="margin-top:8px;">Head dimension <i>d<sub>k</sub></i> = ${headDim}, scale factor &radic;<i>d<sub>k</sub></i> = ${scale}</div>
            <div class="math-formula" style="margin-top:8px;">Mean Weight (${headCountLabel}) = ${weight.toFixed(5)}</div>
        </div>

        <div class="math-section">
            <h4>2. Query Row Distribution Entropy</h4>
            <div class="math-formula">H(q<sub>${qIdx}</sub>) = ${entropy.toFixed(3)} bits / ${maxEntropy.toFixed(3)} max</div>
            <div style="margin-top:8px;">Top attended keys for "${qToken}":</div>
            <div class="head-stats-list">${topKeyRows}</div>
        </div>

        <div class="math-section">
            <h4>3. Exact Per-Head Weights at (${qIdx}, ${kIdx})</h4>
            <div class="head-stats-list">${perHeadRows}</div>
        </div>
    `;

    drawer.classList.add("open");
}

function closeMathDrawer() {
    document.getElementById("math-details-drawer")?.classList.remove("open");
}

function updateViews() {
    if (state.activeTab === "heatmap-tab") renderHeatmap();
    else if (state.activeTab === "connections-tab") renderConnections();
    else if (state.activeTab === "multihead-tab") renderMultiheadGrid();
    else if (state.activeTab === "branching-tab") renderD3Tree();
}

async function fetchBranchCandidates() {
    if (!state.text.trim()) return;
    if (branchAbortController) branchAbortController.abort();
    const controller = new AbortController();
    branchAbortController = controller;
    const reqSeq = ++branchSeq;

    try {
        const branchRes = await fetch(`${API_URL}/branch`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: controller.signal,
            body: JSON.stringify({
                text: state.text,
                temperature: state.temperature,
                top_k: state.topK,
                top_p: state.topP
            })
        });
        if (reqSeq !== branchSeq) return;
        if (branchRes.ok) {
            const branchData = await branchRes.json();
            if (reqSeq !== branchSeq) return;
            state.candidates = branchData.candidates || [];
            if (state.activeTab === "branching-tab") renderD3Tree();
        } else {
            const errData = await branchRes.json().catch(() => ({}));
            logConsole(`Branch refresh failed: ${formatErrorDetail(errData.detail, `HTTP ${branchRes.status}`)}`, "warning");
        }
    } catch (err) {
        if (err && err.name === "AbortError") return;
        if (reqSeq !== branchSeq) return;
        logConsole("Failed to refresh next-token branch candidates.", "warning");
    }
}

function scheduleBranchRefresh() {
    if (branchDebounceTimer) clearTimeout(branchDebounceTimer);
    branchDebounceTimer = setTimeout(() => {
        fetchBranchCandidates();
    }, 180);
}

async function runFullAnalysis() {
    const inputField = document.getElementById("playground-input");
    const runBtn = document.getElementById("run-btn");

    if (!inputField || !runBtn) return;
    const text = inputField.value.trim();
    if (!text) return;

    if (branchDebounceTimer) {
        clearTimeout(branchDebounceTimer);
        branchDebounceTimer = null;
    }
    if (analyzeAbortController) analyzeAbortController.abort();
    const controller = new AbortController();
    analyzeAbortController = controller;
    const reqSeq = ++analyzeSeq;

    state.text = text;
    runBtn.disabled = true;
    runBtn.textContent = "Processing...";

    const startTime = performance.now();

    try {
        logConsole("Querying FastAPI server (/analyze)...");
        const res = await fetch(`${API_URL}/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: controller.signal,
            body: JSON.stringify({
                text: state.text,
                model_type: state.modelType,
                layer_idx: state.layerIdx
            })
        });
        if (reqSeq !== analyzeSeq) return;

        if (res.ok) {
            const data = await res.json();
            if (reqSeq !== analyzeSeq) return;
            state.tokens = data.tokens;
            state.attentions = data.attentions;
            if (Number.isInteger(data.num_heads) && data.num_heads > 0) {
                state.numHeads = data.num_heads;
                state.activeHeads = state.activeHeads.filter(h => h < state.numHeads);
                if (state.activeHeads.length === 0) state.activeHeads = [0];
            }
            if (Number.isInteger(data.head_dim) && data.head_dim > 0) {
                state.headDim = data.head_dim;
            }

            if (!state.modelLoaded) {
                await checkDeviceStatus();
                if (reqSeq !== analyzeSeq) return;
            }

            const duration = ((performance.now() - startTime) / 1000).toFixed(2);
            logConsole(`Backend analysis completed in ${duration}s. Seq length: ${data.tokens.length} tokens.`, "success");

            initHeadSelector(state.numHeads);
            updateViews();
            fetchBranchCandidates();
        } else {
            const errData = await res.json().catch(() => ({}));
            logConsole(`Error: ${formatErrorDetail(errData.detail)}`, "error");
        }
    } catch (err) {
        if (err && err.name === "AbortError") return;
        if (reqSeq !== analyzeSeq) return;
        logConsole("Inference network error: Failed to connect to FastAPI endpoint.", "error");
    } finally {
        if (reqSeq === analyzeSeq) {
            runBtn.disabled = false;
            runBtn.textContent = "Run Analysis";
        }
    }
}

function initSliders() {
    const layerSelect = document.getElementById("layer-select");
    const layerVal = document.getElementById("layer-val");
    if (layerSelect && layerVal) {
        layerSelect.addEventListener("input", (e) => {
            state.layerIdx = parseInt(e.target.value, 10);
            layerVal.textContent = String(state.layerIdx);
        });
        layerSelect.addEventListener("change", () => {
            logConsole(`Layer index updated ➔ Layer ${state.layerIdx}`);
            runFullAnalysis();
        });
    }

    document.querySelectorAll("input[name='model_type']").forEach(radio => {
        radio.addEventListener("change", (e) => {
            state.modelType = e.target.value;
            syncLayerControls();
            runFullAnalysis();
        });
    });

    const tempSelect = document.getElementById("temp-select");
    const tempVal = document.getElementById("temp-val");
    if (tempSelect && tempVal) {
        tempSelect.addEventListener("input", (e) => {
            state.temperature = parseFloat(e.target.value);
            tempVal.textContent = state.temperature.toFixed(1);
            scheduleBranchRefresh();
        });
    }

    const topkSelect = document.getElementById("topk-select");
    const topkVal = document.getElementById("topk-val");
    if (topkSelect && topkVal) {
        topkSelect.addEventListener("input", (e) => {
            state.topK = parseInt(e.target.value, 10);
            topkVal.textContent = state.topK === 0 ? "Off" : String(state.topK);
            scheduleBranchRefresh();
        });
    }

    const toppSelect = document.getElementById("topp-select");
    const toppVal = document.getElementById("topp-val");
    if (toppSelect && toppVal) {
        toppSelect.addEventListener("input", (e) => {
            state.topP = parseFloat(e.target.value);
            toppVal.textContent = state.topP.toFixed(2);
            scheduleBranchRefresh();
        });
    }

    document.getElementById("head-select-all")?.addEventListener("click", () => {
        state.activeHeads = Array.from({ length: state.numHeads }, (_, i) => i);
        initHeadSelector(state.numHeads);
        updateViews();
    });

    document.getElementById("head-select-none")?.addEventListener("click", () => {
        state.activeHeads = [];
        initHeadSelector(state.numHeads);
        updateViews();
    });

    document.getElementById("close-math-btn")?.addEventListener("click", closeMathDrawer);
}

function initTabs() {
    document.querySelectorAll(".tab-btn").forEach(btn => {
        btn.addEventListener("click", (e) => {
            document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
            document.querySelectorAll(".view-panel").forEach(p => p.classList.remove("active"));

            e.currentTarget.classList.add("active");
            const tabId = e.currentTarget.dataset.tab;
            document.getElementById(tabId)?.classList.add("active");
            state.activeTab = tabId;
            updateViews();
        });
    });
}

function initConsoleInput() {
    const input = document.getElementById("playground-input");
    const runBtn = document.getElementById("run-btn");

    if (input && runBtn) {
        input.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                runFullAnalysis();
            }
        });
        runBtn.addEventListener("click", runFullAnalysis);
    }
}

function initPresets() {
    document.querySelectorAll(".preset-btn").forEach(btn => {
        btn.addEventListener("click", (e) => {
            const text = e.currentTarget.dataset.text;
            const input = document.getElementById("playground-input");
            if (input) input.value = text;
            state.text = text;
            runFullAnalysis();
        });
    });
}

window.addEventListener("resize", () => {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
        resizeTimer = null;
        if (state.activeTab === "connections-tab") renderConnections();
    }, 100);
});

document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeMathDrawer();
});

async function main() {
    initHeadSelector(state.numHeads);
    initPresets();
    initTabs();
    initSliders();
    initConsoleInput();

    const online = await checkDeviceStatus();
    if (online) runFullAnalysis();
}

document.addEventListener("DOMContentLoaded", main);
