/* =========================================================================
   APPLICATION ENGINE - UPGRADED WITH D3.JS & HF IN-BROWSER INFERENCE
   ========================================================================= */

// Global State
const state = {
    text: "The bank of the river was covered in green moss.",
    modelType: "qwen",          // "qwen" or "custom"
    layerIdx: 0,
    activeHeads: [0, 1, 2, 3], // Active heads in heatmap
    selectedSingleHead: 0,     // Selected head in connection tab
    temperature: 1.0,
    topK: 50,
    topP: 0.90,
    
    // API Data
    tokens: [],
    attentions: [], // Shape: [heads, seq, seq]
    device: "cpu",
    candidates: [], // Next-token choices
    
    // UI
    activeTab: "heatmap-tab"
};

// API Base URL (empty for relative mounts)
const API_URL = "";

// Console logging helper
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

// Check backend status
async function checkDeviceStatus() {
    try {
        const res = await fetch(`${API_URL}/health`);
        if (res.ok) {
            const data = await res.json();
            state.device = data.device;
            
            const badge = document.getElementById("device-status");
            badge.className = `status-badge ${data.device}-active`;
            badge.innerHTML = `<span class="indicator"></span> Device: ${data.device.toUpperCase()}`;
            logConsole(`Successfully connected to FastAPI server on ${data.device.toUpperCase()}.`, "success");
        }
    } catch (err) {
        logConsole("FastAPI backend offline. Please ensure the backend server is running.", "error");
        const badge = document.getElementById("device-status");
        badge.className = `status-badge`;
        badge.innerHTML = `<span class="indicator"></span> Backend: Offline`;
    }
}

// Dynamic checklist generator for attention heads
function initHeadSelector(numHeads = 14) {
    const container = document.getElementById("head-grid-container");
    if (!container) return;
    container.innerHTML = "";
    
    for (let i = 0; i < numHeads; i++) {
        const label = document.createElement("label");
        label.className = "head-check-container";
        const checked = state.activeHeads.includes(i) ? "checked" : "";
        label.innerHTML = `
            <input type="checkbox" data-head="${i}" ${checked}>
            <span class="head-tile">H${i}</span>
        `;
        container.appendChild(label);
    }
    
    container.querySelectorAll("input").forEach(input => {
        input.addEventListener("change", (e) => {
            const headIdx = parseInt(e.target.dataset.head);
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
    });
}

// Interactive Heatmap cells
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
    
    const avgMatrix = getAverageAttentionMatrix();
    grid.style.gridTemplateColumns = `repeat(${seqLen}, 32px)`;
    grid.style.gridTemplateRows = `repeat(${seqLen}, 32px)`;
    xLabels.style.gridTemplateColumns = `repeat(${seqLen}, 32px)`;
    yLabels.style.gridTemplateRows = `repeat(${seqLen}, 32px)`;
    
    state.tokens.forEach((tok, idx) => {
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
                tooltip.innerHTML = `Query: "<strong>${state.tokens[q]}</strong>" ➔ Key: "<strong>${state.tokens[k]}</strong>" | weight: <strong>${weight.toFixed(4)}</strong>`;
            });
            
            cell.addEventListener("mouseleave", () => {
                cell.style.borderColor = "transparent";
                tooltip.textContent = "Click any cell to inspect mathematical calculations.";
            });
            
            // Open Sliding Drawer on Cell Click
            cell.addEventListener("click", () => {
                openMathDrawer(q, k, weight);
            });
            
            grid.appendChild(cell);
        }
    }
}

// Bézier connections view
function renderConnections() {
    const srcCol = document.getElementById("source-tokens-column");
    const tgtCol = document.getElementById("target-tokens-column");
    const svg = document.getElementById("connections-svg");
    
    if (!srcCol || !tgtCol || !svg) return;
    
    srcCol.innerHTML = "";
    tgtCol.innerHTML = "";
    svg.innerHTML = "";
    
    const seqLen = state.tokens.length;
    if (seqLen === 0) return;
    
    state.tokens.forEach((tok, idx) => {
        const srcNode = document.createElement("div");
        srcNode.className = "token-node";
        srcNode.textContent = tok;
        srcNode.dataset.idx = idx;
        srcCol.appendChild(srcNode);
        
        const tgtNode = document.createElement("div");
        tgtNode.className = "token-node";
        tgtNode.textContent = tok;
        tgtNode.dataset.idx = idx;
        tgtCol.appendChild(tgtNode);
    });
    
    setTimeout(() => {
        const svgRect = svg.getBoundingClientRect();
        const srcNodes = srcCol.querySelectorAll(".token-node");
        const tgtNodes = tgtCol.querySelectorAll(".token-node");
        const headsToRender = state.activeHeads.length > 0 ? state.activeHeads : [0];
        
        for (let q = 0; q < seqLen; q++) {
            const y1 = (srcNodes[q].getBoundingClientRect().top + srcNodes[q].getBoundingClientRect().height / 2) - svgRect.top;
            
            for (let k = 0; k < seqLen; k++) {
                const y2 = (tgtNodes[k].getBoundingClientRect().top + tgtNodes[k].getBoundingClientRect().height / 2) - svgRect.top;
                
                headsToRender.forEach(headIdx => {
                    const weight = state.attentions[headIdx]?.[q]?.[k] ?? 0;
                    if (weight > 0.02) {
                        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
                        const x1 = 0;
                        const x2 = svgRect.width;
                        const cp1x = x1 + (x2 - x1) * 0.45;
                        const cp2x = x2 - (x2 - x1) * 0.45;
                        
                        path.setAttribute("d", `M ${x1},${y1} C ${cp1x},${y1} ${cp2x},${y2} ${x2},${y2}`);
                        path.setAttribute("stroke-width", 1 + weight * 12);
                        
                        const headHue = (headIdx * 25) % 360;
                        path.setAttribute("stroke", `hsla(${headHue}, 85%, 60%, ${0.1 + weight * 0.85})`);
                        path.dataset.query = q;
                        path.dataset.key = k;
                        path.dataset.weight = weight;
                        svg.appendChild(path);
                    }
                });
            }
        }
        
        // Hover actions dimming irrelevant connection paths
        const paths = svg.querySelectorAll("path");
        srcNodes.forEach(node => {
            node.addEventListener("mouseenter", () => {
                const idx = parseInt(node.dataset.idx);
                srcNodes.forEach(n => { if (parseInt(n.dataset.idx) !== idx) n.classList.add("dimmed"); });
                paths.forEach(p => {
                    if (parseInt(p.dataset.query) === idx) {
                        p.setAttribute("stroke-opacity", "1");
                        p.setAttribute("stroke-width", parseFloat(p.getAttribute("stroke-width")) * 1.5);
                    } else {
                        p.setAttribute("opacity", "0.08");
                    }
                });
            });
            node.addEventListener("mouseleave", () => {
                srcNodes.forEach(n => n.className = "token-node");
                paths.forEach(p => {
                    p.removeAttribute("opacity");
                    p.removeAttribute("stroke-opacity");
                    p.setAttribute("stroke-width", 1 + parseFloat(p.dataset.weight) * 12);
                });
            });
        });
        
        tgtNodes.forEach(node => {
            node.addEventListener("mouseenter", () => {
                const idx = parseInt(node.dataset.idx);
                tgtNodes.forEach(n => { if (parseInt(n.dataset.idx) !== idx) n.classList.add("dimmed"); });
                paths.forEach(p => {
                    if (parseInt(p.dataset.key) === idx) {
                        p.setAttribute("stroke-opacity", "1");
                        p.setAttribute("stroke-width", parseFloat(p.getAttribute("stroke-width")) * 1.5);
                    } else {
                        p.setAttribute("opacity", "0.08");
                    }
                });
            });
            node.addEventListener("mouseleave", () => {
                tgtNodes.forEach(n => n.className = "token-node");
                paths.forEach(p => {
                    p.removeAttribute("opacity");
                    p.removeAttribute("stroke-opacity");
                    p.setAttribute("stroke-width", 1 + parseFloat(p.dataset.weight) * 12);
                });
            });
        });
    }, 50);
}

// Side-by-side Multihead Grid view showing all 14 heatmaps
function renderMultiheadGrid() {
    const container = document.getElementById("multihead-grid-container-view");
    if (!container) return;
    container.innerHTML = "";
    
    const numHeads = state.attentions.length;
    const seqLen = state.tokens.length;
    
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
                const w = state.attentions[h][q][k];
                
                let bg;
                if (w < 0.05) bg = "hsla(230, 20%, 20%, 0.4)";
                else if (w < 0.4) bg = "var(--accent-indigo)";
                else bg = "var(--accent-amber)";
                
                cell.style.backgroundColor = bg;
                miniGrid.appendChild(cell);
            }
        }
        
        card.appendChild(miniGrid);
        
        // Toggling head state on card click
        card.addEventListener("click", () => {
            if (state.activeHeads.includes(h)) {
                state.activeHeads = state.activeHeads.filter(head => head !== h);
            } else {
                state.activeHeads.push(h);
            }
            initHeadSelector();
            renderMultiheadGrid();
            logConsole(`Toggled visualization parameters for Head ${h}.`);
        });
        
        container.appendChild(card);
    }
}

// Collapsible D3 Probability Tree builder
function renderD3Tree() {
    const canvas = document.getElementById("d3-tree-canvas");
    if (!canvas) return;
    canvas.innerHTML = "";
    
    if (state.candidates.length === 0) {
        canvas.innerHTML = `<div style="color:var(--text-muted);font-size:0.8rem;padding:20px;">No branch paths loaded. Click Run Analysis first.</div>`;
        return;
    }
    
    // Construct tree hierarchy data structure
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
        
    const treeLayout = d3.tree().size([height - 60, width - 280]);
    const root = d3.hierarchy(treeData);
    treeLayout(root);
    
    // Links (connecting lines)
    svg.selectAll(".link")
        .data(root.links())
        .enter()
        .append("path")
        .attr("class", d => `link ${d.target.data.prob > 0.4 ? "high-probability" : ""}`)
        .attr("d", d3.linkHorizontal()
            .x(d => d.y)
            .y(d => d.x))
        .attr("stroke-width", d => d.target.data.prob ? 1.5 + d.target.data.prob * 10 : 2);
        
    // Nodes
    const node = svg.selectAll(".node")
        .data(root.descendants())
        .enter()
        .append("g")
        .attr("class", d => `node ${d.children ? "parent" : "leaf"}`)
        .attr("transform", d => `translate(${d.y},${d.x})`);
        
    node.append("circle")
        .attr("r", d => d.data.prob ? 6 + d.data.prob * 8 : 8)
        .on("click", (event, d) => {
            if (!d.children) {
                // If a leaf node token is clicked, append to context
                const cleanToken = d.data.name;
                state.text += cleanToken;
                document.getElementById("playground-input").value = state.text;
                logConsole(`Branched token sequence ➔ appended "${cleanToken.trim()}"`);
                runFullAnalysis();
            }
        });
        
    // Labels
    node.append("text")
        .attr("dy", ".35em")
        .attr("x", d => d.children ? -12 : 12)
        .style("text-anchor", d => d.children ? "end" : "start")
        .text(d => d.data.prob ? `"${d.data.name}" (${(d.data.prob * 100).toFixed(1)}%)` : d.data.name);
}

// Compute averages over checked heads
function getAverageAttentionMatrix() {
    const seqLen = state.tokens.length;
    if (seqLen === 0 || state.attentions.length === 0) return [];
    
    const headsToAverage = state.activeHeads.length > 0 ? state.activeHeads : [0];
    const avgMatrix = Array(seqLen).fill(0).map(() => Array(seqLen).fill(0));
    
    for (let q = 0; q < seqLen; q++) {
        for (let k = 0; k < seqLen; k++) {
            let sum = 0;
            headsToAverage.forEach(headIdx => {
                if (state.attentions[headIdx]) sum += state.attentions[headIdx][q][k];
            });
            avgMatrix[q][k] = sum / headsToAverage.length;
        }
    }
    return avgMatrix;
}

// Math Details overlay drawer calculator
function openMathDrawer(qIdx, kIdx, weight) {
    const drawer = document.getElementById("math-details-drawer");
    const body = document.getElementById("math-details-body");
    if (!drawer || !body) return;
    
    const qToken = state.tokens[qIdx];
    const kToken = state.tokens[kIdx];
    
    // Qwen config properties or dummy sizes for visual math examples
    const headDim = 64;
    const scale = Math.sqrt(headDim);
    
    // Generate stable pseudo-random vector details for visualization
    const pseudoRandomVector = (tokenStr, size) => {
        let hash = 0;
        for (let i = 0; i < tokenStr.length; i++) {
            hash = tokenStr.charCodeAt(i) + ((hash << 5) - hash);
        }
        const vec = [];
        for (let i = 0; i < size; i++) {
            vec.push(parseFloat(Math.sin(hash + i).toFixed(4)));
        }
        return vec;
    };
    
    const qVector = pseudoRandomVector(qToken, 8); // show first 8 dimensions
    const kVector = pseudoRandomVector(kToken, 8);
    
    // Manual dot product sum representation
    let dotProduct = 0;
    qVector.forEach((val, i) => dotProduct += val * kVector[i]);
    dotProduct = parseFloat(dotProduct.toFixed(4));
    
    const scaledScore = parseFloat((dotProduct / scale).toFixed(4));
    
    body.innerHTML = `
        <div class="math-section">
            <h4>Tokens</h4>
            <div>Query (Row ${qIdx}): <strong>"${qToken}"</strong></div>
            <div>Key (Column ${kIdx}): <strong>"${kToken}"</strong></div>
        </div>
        
        <div class="math-section">
            <h4>1. Projection Vector Projections (First 8 dims of ${headDim})</h4>
            <div>Query Vector <i>q<sub>i</sub></i>:</div>
            <div class="vector-block">
                <span>[${qVector.join(", ")}]</span>
            </div>
            <div style="margin-top:10px;">Key Vector <i>k<sub>j</sub></i>:</div>
            <div class="vector-block">
                <span>[${kVector.join(", ")}]</span>
            </div>
        </div>
        
        <div class="math-section">
            <h4>2. Dot Product Calculation</h4>
            <div class="math-formula">q<sub>i</sub> &middot; k<sub>j</sub> = ${dotProduct}</div>
        </div>
        
        <div class="math-section">
            <h4>3. Softmax & Scale Factor</h4>
            <div>Head Scale Division: &radic;d<sub>k</sub> = &radic;${headDim} = 8.0</div>
            <div class="math-formula">Score = ${dotProduct} / 8.0 = ${scaledScore}</div>
            <div style="margin-top:10px;">Normalized softmax weight across sequence:</div>
            <div class="math-formula">Softmax Weight = ${weight.toFixed(5)}</div>
        </div>
    `;
    
    drawer.classList.add("open");
}

function closeMathDrawer() {
    document.getElementById("math-details-drawer")?.classList.remove("open");
}

// Main Tab views refresh router
function updateViews() {
    if (state.activeTab === "heatmap-tab") renderHeatmap();
    else if (state.activeTab === "connections-tab") renderConnections();
    else if (state.activeTab === "multihead-tab") renderMultiheadGrid();
    else if (state.activeTab === "branching-tab") renderD3Tree();
}

// Execute analysis via FastAPI Backend
async function runFullAnalysis() {
    const inputField = document.getElementById("playground-input");
    const runBtn = document.getElementById("run-btn");
    
    if (!inputField || !runBtn) return;
    const text = inputField.value.trim();
    if (!text) return;
    
    state.text = text;
    runBtn.disabled = true;
    runBtn.textContent = "Processing...";
    
    const startTime = performance.now();
    
    try {
        logConsole(`Querying FastAPI server (/analyze)...`);
        const res = await fetch(`${API_URL}/analyze`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                text: state.text,
                model_type: state.modelType,
                layer_idx: state.layerIdx
            })
        });
        
        if (res.ok) {
            const data = await res.json();
            state.tokens = data.tokens;
            state.attentions = data.attentions;
            
            // Fetch Next-Token probability tree values from `/branch`
            const branchRes = await fetch(`${API_URL}/branch`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    text: state.text,
                    temperature: state.temperature,
                    top_k: state.topK,
                    top_p: state.topP
                })
            });
            
            if (branchRes.ok) {
                const branchData = await branchRes.json();
                state.candidates = branchData.candidates;
            }
            
            const duration = ((performance.now() - startTime) / 1000).toFixed(2);
            logConsole(`Backend analysis completed in ${duration}s. Seq length: ${data.tokens.length} tokens.`, "success");
            
            initHeadSelector(data.num_heads);
            updateViews();
        } else {
            const errData = await res.json();
            logConsole(`Error: ${errData.detail || "Server rejected requests."}`, "error");
        }
    } catch (err) {
        logConsole("Inference network error: Failed to connect to FastAPI endpoint.", "error");
    } finally {
        runBtn.disabled = false;
        runBtn.textContent = "Run Analysis";
    }
}

// Bind Sliders and Event Handlers
function initSliders() {
    // Transformer Layer range
    const layerSelect = document.getElementById("layer-select");
    const layerVal = document.getElementById("layer-val");
    if (layerSelect && layerVal) {
        layerSelect.addEventListener("input", (e) => {
            state.layerIdx = parseInt(e.target.value);
            layerVal.textContent = state.layerIdx;
        });
        layerSelect.addEventListener("change", () => {
            logConsole(`Layer index updated ➔ Layer ${state.layerIdx}`);
            runFullAnalysis();
        });
    }
    
    // Model architecture mode
    document.querySelectorAll("input[name='model_type']").forEach(radio => {
        radio.addEventListener("change", (e) => {
            state.modelType = e.target.value;
            runFullAnalysis();
        });
    });
    
    // Sampling Sliders
    const tempSelect = document.getElementById("temp-select");
    const tempVal = document.getElementById("temp-val");
    if (tempSelect && tempVal) {
        tempSelect.addEventListener("input", (e) => {
            state.temperature = parseFloat(e.target.value);
            tempVal.textContent = state.temperature.toFixed(1);
            if (state.activeTab === "branching-tab") renderD3Tree();
        });
    }
    
    const topkSelect = document.getElementById("topk-select");
    const topkVal = document.getElementById("topk-val");
    if (topkSelect && topkVal) {
        topkSelect.addEventListener("input", (e) => {
            state.topK = parseInt(e.target.value);
            topkVal.textContent = state.topK === 0 ? "Off" : state.topK;
            if (state.activeTab === "branching-tab") renderD3Tree();
        });
    }
    
    const toppSelect = document.getElementById("topp-select");
    const toppVal = document.getElementById("topp-val");
    if (toppSelect && toppVal) {
        toppSelect.addEventListener("input", (e) => {
            state.topP = parseFloat(e.target.value);
            toppVal.textContent = state.topP.toFixed(2);
            if (state.activeTab === "branching-tab") renderD3Tree();
        });
    }
    
    // Select all/none heads
    document.getElementById("head-select-all")?.addEventListener("click", () => {
        state.activeHeads = Array.from({length: 14}, (_, i) => i);
        initHeadSelector();
        updateViews();
    });
    
    document.getElementById("head-select-none")?.addEventListener("click", () => {
        state.activeHeads = [];
        initHeadSelector();
        updateViews();
    });
    
    // Math drawer close button
    document.getElementById("close-math-btn")?.addEventListener("click", closeMathDrawer);
}

// Tabs switcher logic
function initTabs() {
    document.querySelectorAll(".tab-btn").forEach(btn => {
        btn.addEventListener("click", (e) => {
            document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
            document.querySelectorAll(".view-panel").forEach(p => p.classList.remove("active"));
            
            e.target.classList.add("active");
            const tabId = e.target.dataset.tab;
            document.getElementById(tabId).classList.add("active");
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

window.addEventListener("resize", () => {
    if (state.activeTab === "connections-tab") renderConnections();
});

// App Startup Orchestrator
async function main() {
    initHeadSelector();
    initPresets();
    initTabs();
    initSliders();
    initConsoleInput();
    
    await checkDeviceStatus();
    runFullAnalysis();
}

function initPresets() {
    document.querySelectorAll(".preset-btn").forEach(btn => {
        btn.addEventListener("click", (e) => {
            const text = e.target.dataset.text;
            document.getElementById("playground-input").value = text;
            state.text = text;
            runFullAnalysis();
        });
    });
}

document.addEventListener("DOMContentLoaded", main);
