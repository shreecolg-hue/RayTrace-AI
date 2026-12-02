import os
import shutil
import base64
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from predict_and_cut import load_trained_model, analyze_solar_panel

app = FastAPI(title="RayTrace AI - Solar Panel Inspection & Laser Cut Optimizer")

# Load ML model once at startup
model, class_names, device = load_trained_model("best_solar_classifier.pth")

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RayTrace AI | Photonics & Solar Recovery Studio</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #060b14;
            --bg-surface: rgba(15, 23, 42, 0.82);
            --bg-elevated: rgba(30, 41, 59, 0.72);
            --border-subtle: rgba(148, 163, 184, 0.14);
            --border-accent: rgba(56, 189, 248, 0.45);
            --accent-cyan: #38bdf8;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-rose: #f43f5e;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
        }

        * { box-sizing: border-box; }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: var(--bg-base);
            background-image:
                radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.14), transparent 35%),
                radial-gradient(circle at 85% 90%, rgba(16, 185, 129, 0.10), transparent 35%),
                linear-gradient(rgba(148, 163, 184, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(148, 163, 184, 0.03) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
            color: var(--text-primary);
            margin: 0;
            padding: 28px 20px 64px;
            min-height: 100vh;
        }

        .container { max-width: 1240px; margin: 0 auto; }

        /* Top Header */
        .topbar {
            display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
            gap: 16px; padding-bottom: 22px; border-bottom: 1px solid var(--border-subtle);
            margin-bottom: 24px;
        }
        .brand { display: flex; align-items: center; gap: 14px; }
        .brand-icon {
            width: 44px; height: 44px; border-radius: 12px;
            background: linear-gradient(135deg, #0284c7, #38bdf8);
            display: grid; place-items: center;
            box-shadow: 0 0 24px rgba(56, 189, 248, 0.35);
        }
        .brand h1 {
            margin: 0; font-size: 24px; font-weight: 700; letter-spacing: -0.02em;
            background: linear-gradient(to right, #ffffff, #7dd3fc);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .brand p { margin: 2px 0 0; font-size: 13px; color: var(--text-secondary); }

        .model-pills { display: flex; gap: 10px; flex-wrap: wrap; }
        .model-pill {
            display: flex; align-items: center; gap: 8px;
            background: var(--bg-surface); border: 1px solid var(--border-subtle);
            padding: 7px 13px; border-radius: 999px; font-size: 12px; color: var(--text-secondary);
        }
        .dot-live {
            width: 8px; height: 8px; border-radius: 50%;
            background: var(--accent-emerald); box-shadow: 0 0 8px var(--accent-emerald);
        }

        /* Stage 1: Upload Zone with Laser Sweep */
        .upload-card {
            background: var(--bg-surface); border: 1.5px dashed var(--border-accent);
            border-radius: 16px; padding: 30px 24px; text-align: center;
            backdrop-filter: blur(16px); transition: all 0.25s ease; cursor: pointer;
            position: relative; overflow: hidden;
        }
        .upload-card:hover, .upload-card.dragover {
            border-color: var(--accent-cyan);
            box-shadow: 0 12px 40px rgba(2, 132, 199, 0.18);
        }
        .laser-sweep {
            display: none; position: absolute; left: 0; right: 0; height: 3px;
            background: linear-gradient(90deg, transparent, #38bdf8, #4ade80, transparent);
            box-shadow: 0 0 18px #38bdf8;
            animation: sweepDown 1.6s linear infinite;
            pointer-events: none;
        }
        .upload-card.scanning .laser-sweep { display: block; }
        @keyframes sweepDown {
            0% { top: 0%; opacity: 0.2; }
            50% { opacity: 1; }
            100% { top: 100%; opacity: 0.2; }
        }

        .upload-title { font-size: 16px; font-weight: 600; margin: 10px 0 4px; }
        .upload-hint { font-size: 13px; color: var(--text-secondary); margin: 0 0 16px; }
        #imageInput { display: none; }

        .file-preview-chip {
            display: none; align-items: center; gap: 12px; margin: 0 auto 16px;
            background: var(--bg-elevated); border: 1px solid var(--border-subtle);
            padding: 8px 14px; border-radius: 10px; width: fit-content;
        }
        .file-preview-chip img { width: 38px; height: 38px; object-fit: cover; border-radius: 6px; }

        .btn-primary {
            background: linear-gradient(135deg, #0284c7, #0ea5e9);
            color: white; border: none; padding: 12px 26px; border-radius: 10px;
            font-size: 15px; font-weight: 600; cursor: pointer;
            box-shadow: 0 4px 20px rgba(14, 165, 233, 0.35);
            transition: transform 0.15s ease;
        }
        .btn-primary:hover { transform: translateY(-1px); }
        .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }

        .stage-status {
            display: none; margin-top: 14px; font-size: 13px; color: var(--accent-cyan);
            font-family: 'JetBrains Mono', monospace;
        }

        /* Dashboard */
        .dashboard { display: none; margin-top: 28px; animation: fadeUp 0.4s ease; }
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .stage-banner {
            display: flex; align-items: center; justify-content: space-between; gap: 12px;
            margin: 22px 0 12px; padding-bottom: 6px; border-bottom: 1px solid var(--border-subtle);
        }
        .stage-banner h2 { margin: 0; font-size: 15px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--accent-cyan); }
        .stage-banner span { font-size: 12px; color: var(--text-secondary); }

        /* Stage 2: Vision Ring + Triage Strip */
        .vision-grid {
            display: grid; grid-template-columns: 320px 1fr; gap: 18px; margin-bottom: 16px;
        }
        @media (max-width: 860px) { .vision-grid { grid-template-columns: 1fr; } }

        .card {
            background: var(--bg-surface); border: 1px solid var(--border-subtle);
            border-radius: 14px; padding: 18px 20px; backdrop-filter: blur(12px);
        }

        .ring-wrap { display: flex; align-items: center; gap: 16px; }
        .ring-svg { width: 84px; height: 84px; transform: rotate(-90deg); flex-shrink: 0; }
        .ring-bg { fill: none; stroke: rgba(148, 163, 184, 0.16); stroke-width: 7; }
        .ring-fg {
            fill: none; stroke: var(--accent-cyan); stroke-width: 7; stroke-linecap: round;
            stroke-dasharray: 220; stroke-dashoffset: 220; transition: stroke-dashoffset 0.7s ease;
        }
        .ring-label { font-family: 'JetBrains Mono', monospace; font-size: 14px; font-weight: 700; color: var(--text-primary); }

        .badge {
            display: inline-block; padding: 6px 14px; border-radius: 999px;
            font-weight: 700; text-transform: uppercase; font-size: 12.5px; margin-bottom: 8px;
        }
        .badge.good { background: rgba(16, 185, 129, 0.16); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.35); }
        .badge.electric { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }
        .badge.physical { background: rgba(244, 63, 94, 0.16); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.35); }

        .triage-strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
        @media (max-width: 720px) { .triage-strip { grid-template-columns: 1fr; } }
        .triage-node {
            background: rgba(15, 23, 42, 0.55); border: 1px solid var(--border-subtle);
            border-radius: 11px; padding: 12px 14px; opacity: 0.45; transition: all 0.25s ease;
        }
        .triage-node.active-good { opacity: 1; border-color: var(--accent-emerald); background: rgba(16, 185, 129, 0.1); }
        .triage-node.active-electric { opacity: 1; border-color: var(--accent-amber); background: rgba(245, 158, 11, 0.1); }
        .triage-node.active-physical { opacity: 1; border-color: var(--accent-rose); background: rgba(244, 63, 94, 0.1); }
        .triage-node strong { display: block; font-size: 13px; margin-bottom: 3px; }
        .triage-node span { font-size: 12px; color: var(--text-secondary); }

        /* Stage 3: Recovery & Laser KPIs */
        .kpi-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 14px; margin-bottom: 16px;
        }
        .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-secondary); font-weight: 600; }
        .kpi-value { font-size: 25px; font-weight: 700; margin-top: 6px; }
        .kpi-sub { font-size: 12.5px; color: var(--text-secondary); margin-top: 4px; }

        .split-bar {
            height: 10px; width: 100%; border-radius: 999px; overflow: hidden;
            background: rgba(244, 63, 94, 0.28); display: flex; margin-top: 10px;
        }
        .split-recovered { height: 100%; background: linear-gradient(90deg, #10b981, #38bdf8); transition: width 0.6s ease; }

        .protocol-card { border-left: 4px solid var(--accent-cyan); margin-bottom: 18px; }
        .protocol-card h3 { margin: 0 0 10px; font-size: 15px; }
        .step-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }
        .step-list li {
            background: rgba(15, 23, 42, 0.55); padding: 9px 12px; border-radius: 8px;
            font-size: 13.5px; color: #e2e8f0;
        }

        /* Viewports: Trajectory Overlay + Recovery Economics */
        .viewport-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 18px; }
        @media (max-width: 860px) { .viewport-grid { grid-template-columns: 1fr; } }
        .viewport-card { padding: 0; overflow: hidden; display: flex; flex-direction: column; }
        .viewport-header {
            padding: 12px 16px; border-bottom: 1px solid var(--border-subtle);
            display: flex; justify-content: space-between; align-items: center;
            background: rgba(15, 23, 42, 0.65);
        }
        .viewport-header h4 { margin: 0; font-size: 14px; }
        .viewport-body {
            padding: 16px; min-height: 290px; flex: 1;
            display: flex; align-items: center; justify-content: center;
            background: #040810;
        }
        .viewport-body img { max-width: 100%; max-height: 410px; border-radius: 8px; }

        .econ-body {
            flex-direction: column; align-items: stretch; justify-content: space-between;
            gap: 14px; background: rgba(15, 23, 42, 0.55);
        }
        .econ-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
        .econ-box {
            background: #07101f; border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px; padding: 12px;
        }
        .econ-box.highlight { border-color: rgba(16, 185, 129, 0.35); }
        .econ-val { font-size: 20px; font-weight: 700; margin-top: 4px; }

        .mix-track {
            height: 12px; border-radius: 999px; overflow: hidden;
            display: flex; background: rgba(148, 163, 184, 0.14);
        }
        .mix-legend {
            display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px;
            font-size: 12px; color: #cbd5e1;
        }
        .pitch-callout {
            font-size: 12.5px; color: #e2e8f0; background: #07101f;
            border-left: 3px solid var(--accent-cyan); padding: 10px 12px;
            border-radius: 8px; line-height: 1.45;
        }

        .btn-mini {
            background: var(--bg-elevated); color: var(--text-primary);
            border: 1px solid var(--border-subtle); padding: 6px 12px;
            border-radius: 7px; font-size: 12px; cursor: pointer;
        }
        .btn-mini:hover { border-color: var(--accent-cyan); color: var(--accent-cyan); }

        .coords-box {
            font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #7dd3fc;
            background: #040810; padding: 12px; border-radius: 8px;
            border: 1px solid rgba(56, 189, 248, 0.15); max-height: 105px; overflow-y: auto;
            word-break: break-all; margin-top: 8px;
        }
    </style>
</head>
<body>
<div class="container">
    <header class="topbar">
        <div class="brand">
            <div class="brand-icon">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2">
                    <rect x="3" y="3" width="18" height="18" rx="2"/>
                    <line x1="3" y1="9" x2="21" y2="9"/><line x1="3" y1="15" x2="21" y2="15"/>
                    <line x1="9" y1="3" x2="9" y2="21"/><line x1="15" y1="3" x2="15" y2="21"/>
                </svg>
            </div>
            <div>
                <h1>RayTrace AI</h1>
                <p>Dual-Model Solar Defect Triage &amp; Laser Recovery Studio</p>
            </div>
        </div>
        <div class="model-pills">
            <div class="model-pill"><span class="dot-live"></span> Stage 2: ResNet50 CNN</div>
            <div class="model-pill"><span class="dot-live"></span> Stage 3: Random Forest Yield</div>
        </div>
    </header>

    <!-- STAGE 1: INGEST & AUTO-CROP -->
    <div class="upload-card" id="dropZone" onclick="document.getElementById('imageInput').click()">
        <div class="laser-sweep"></div>
        <input type="file" id="imageInput" accept="image/*" onchange="handleFileSelect(event)" />
        <div class="upload-title">Stage 1 &bull; Drop Solar Panel Image or Click to Upload</div>
        <p class="upload-hint">Auto-frames module &rarr; runs vision triage &rarr; plans recovery &amp; laser cut path</p>

        <div class="file-preview-chip" id="previewChip" onclick="event.stopPropagation()">
            <img id="thumbImg" src="" alt="Preview" />
            <span id="fileNameText">panel.jpg</span>
        </div>

        <button class="btn-primary" id="analyzeBtn" onclick="event.stopPropagation(); analyzeImage();">
            Run Pipeline Demo
        </button>
        <div class="stage-status" id="stageStatus"></div>
    </div>

    <main class="dashboard" id="resultCard">
        <!-- STAGE 2: VISION TRIAGE -->
        <div class="stage-banner">
            <h2>Stage 2 &bull; Defect Triage (ResNet50)</h2>
            <span>Condition Classification &amp; Recycling Route</span>
        </div>

        <div class="vision-grid">
            <div class="card ring-wrap">
                <svg class="ring-svg" viewBox="0 0 84 84">
                    <circle class="ring-bg" cx="42" cy="42" r="35" />
                    <circle class="ring-fg" id="confRing" cx="42" cy="42" r="35" />
                </svg>
                <div>
                    <span id="classBadge" class="badge good">GOOD CONDITION</span>
                    <div class="ring-label" id="confidenceText">--% Conf.</div>
                    <div class="kpi-sub">ResNet50 Vision Output</div>
                </div>
            </div>

            <div class="card">
                <div class="triage-strip">
                    <div class="triage-node" id="nodeGood">
                        <strong>Path A: Full Retention</strong>
                        <span>Clean module &rarr; Full laser cut (Glass + Si + Metals)</span>
                    </div>
                    <div class="triage-node" id="nodeElectric">
                        <strong>Path B: Glass-Only Cut</strong>
                        <span>Electric fault &rarr; Perimeter glass cut; damaged cells excluded</span>
                    </div>
                    <div class="triage-node" id="nodePhysical">
                        <strong>Path C: Thermal + Crush</strong>
                        <span>Physical damage &rarr; Skip laser; heat EVA &amp; crush cullet</span>
                    </div>
                </div>
            </div>
        </div>

        <!-- STAGE 3: RECOVERY YIELD & LASER TRAJECTORY -->
        <div class="stage-banner">
            <h2>Stage 3 &bull; Recovery Yield &amp; Laser Trajectory</h2>
            <span>Random Forest Yield Prediction + Recovery Economics</span>
        </div>

        <div class="kpi-grid">
            <div class="card">
                <div class="kpi-label">Predicted Recovery Yield</div>
                <div class="kpi-value" id="yieldValue" style="color: #4ade80;">--%</div>
                <div class="split-bar"><div class="split-recovered" id="yieldBar" style="width: 0%;"></div></div>
                <div class="kpi-sub" id="estValueSub">Est. Recovery Value (~₹1,200/panel ref): ₹--</div>
            </div>

            <div class="card">
                <div class="kpi-label">Estimated Defect Area</div>
                <div class="kpi-value" id="defectValue" style="color: #fbbf24;">--%</div>
                <div class="kpi-sub">Feeds yield &amp; cut safety margins</div>
            </div>

            <div class="card">
                <div class="kpi-label">Laser Cut Path</div>
                <div class="kpi-value" id="cutLengthValue" style="color: #38bdf8;">-- mm</div>
                <div class="kpi-sub" id="segmentsSub">0 Cut Segments</div>
            </div>

            <div class="card">
                <div class="kpi-label">Laser Power &amp; Mode</div>
                <div class="kpi-value" id="laserPowerValue">-- W</div>
                <div class="kpi-sub" id="routingSub">Standby</div>
            </div>
        </div>

        <div class="card protocol-card" id="strategyBox">
            <h3 id="strategyTitle">Recovery Protocol</h3>
            <ul class="step-list" id="stepsList"></ul>
        </div>

        <div class="viewport-grid">
            <div class="card viewport-card">
                <div class="viewport-header">
                    <h4>Input Panel &amp; Trajectory Overlay</h4>
                    <span class="kpi-sub" id="outputTag">OUTPUT</span>
                </div>
                <div class="viewport-body">
                    <img id="cutImg" src="" alt="Laser Trajectory Output" />
                </div>
            </div>

            <div class="card viewport-card">
                <div class="viewport-header">
                    <h4>Recovery Economics &amp; Material Mix</h4>
                    <button class="btn-mini" id="copyPitchBtn" onclick="copyPitchSummary()">Copy Pitch Summary</button>
                </div>
                <div class="viewport-body econ-body">
                    <div class="econ-grid">
                        <div class="econ-box">
                            <div class="kpi-label">Static Baseline</div>
                            <div class="econ-val" style="color: #94a3b8;">₹420</div>
                            <div class="kpi-sub">Uniform low-yield processing</div>
                        </div>
                        <div class="econ-box highlight">
                            <div class="kpi-label">RayTrace Dynamic Value</div>
                            <div class="econ-val" id="dynamicValue" style="color: #4ade80;">₹--</div>
                            <div class="kpi-sub" id="upliftSub" style="color: #6ee7b7;">-- vs static</div>
                        </div>
                    </div>

                    <div>
                        <div style="display:flex; justify-content:space-between; font-size:12px; color:#94a3b8; margin-bottom:6px;">
                            <span>Estimated Material Recovery Breakdown</span>
                            <span id="mixSummaryLabel">--% Total Yield</span>
                        </div>
                        <div class="mix-track">
                            <div id="segGlass" style="width:0%; background:#38bdf8; transition:width 0.5s ease;"></div>
                            <div id="segSilicon" style="width:0%; background:#10b981; transition:width 0.5s ease;"></div>
                            <div id="segMetals" style="width:0%; background:#f59e0b; transition:width 0.5s ease;"></div>
                        </div>
                        <div class="mix-legend">
                            <span><strong style="color:#38bdf8;">●</strong> Glass: <span id="pctGlass">0%</span></span>
                            <span><strong style="color:#10b981;">●</strong> Silicon/Cells: <span id="pctSilicon">0%</span></span>
                            <span><strong style="color:#f59e0b;">●</strong> Metals: <span id="pctMetals">0%</span></span>
                        </div>
                    </div>

                    <div class="pitch-callout" id="pitchCallout">
                        Run an analysis to generate live triage economics and talking points.
                    </div>
                </div>
            </div>
        </div>

        <div class="card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span class="kpi-label">CNC Laser Controller Waypoints (X, Y)</span>
                <button class="btn-mini" id="copyBtn" onclick="copyWaypoints()">Copy JSON</button>
            </div>
            <div class="coords-box" id="coordsBox">[]</div>
        </div>
    </main>
</div>

<script>
let latestWaypointsJson = "[]";
let latestPitchText = "";

const dropZone = document.getElementById('dropZone');
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        const input = document.getElementById('imageInput');
        input.files = e.dataTransfer.files;
        handleFileSelect({ target: input });
    }
});

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (!file) return;
    document.getElementById('fileNameText').textContent = file.name;
    document.getElementById('thumbImg').src = URL.createObjectURL(file);
    document.getElementById('previewChip').style.display = 'inline-flex';
}

function setStatus(msg) {
    const el = document.getElementById('stageStatus');
    el.style.display = 'block';
    el.textContent = msg;
}

function updateEconomicsCard(data, yieldPct) {
    const staticBase = 420;
    const maxModuleValue = 1200;
    const dynamicVal = Math.round((yieldPct / 100) * maxModuleValue);
    const delta = dynamicVal - staticBase;

    document.getElementById('dynamicValue').textContent = `₹${dynamicVal.toLocaleString('en-IN')}`;
    const upliftEl = document.getElementById('upliftSub');
    if (delta >= 0) {
        upliftEl.textContent = `+₹${delta.toLocaleString('en-IN')} vs static baseline`;
        upliftEl.style.color = "#4ade80";
    } else {
        upliftEl.textContent = `-₹${Math.abs(delta).toLocaleString('en-IN')} vs static baseline`;
        upliftEl.style.color = "#fda4af";
    }

    let wGlass = 0.55, wSilicon = 0.30, wMetals = 0.15;
    let note = "Full retention cut preserves glass, silicon wafers, and busbar metals.";

    if (data.classification === "electric faulty") {
        wGlass = 0.78; wSilicon = 0.10; wMetals = 0.12;
        note = "Perimeter glass cut prioritizes intact glass while isolating electrically faulty cells.";
    } else if (data.classification === "physical damage") {
        wGlass = 0.65; wSilicon = 0.15; wMetals = 0.20;
        note = "Laser bypassed; thermal EVA release and glass cullet recovery prevent fracture spread.";
    }

    const glassPct = +(yieldPct * wGlass).toFixed(1);
    const siliconPct = +(yieldPct * wSilicon).toFixed(1);
    const metalsPct = +(yieldPct * wMetals).toFixed(1);

    document.getElementById('segGlass').style.width = `${glassPct}%`;
    document.getElementById('segSilicon').style.width = `${siliconPct}%`;
    document.getElementById('segMetals').style.width = `${metalsPct}%`;

    document.getElementById('pctGlass').textContent = `${glassPct}%`;
    document.getElementById('pctSilicon').textContent = `${siliconPct}%`;
    document.getElementById('pctMetals').textContent = `${metalsPct}%`;
    document.getElementById('mixSummaryLabel').textContent = `${yieldPct}% Total Yield`;
    document.getElementById('pitchCallout').textContent = note;

    latestPitchText =
        `Panel classified as '${data.classification}' (${data.confidence_percent}% confidence) with ` +
        `${yieldPct}% predicted recovery yield (~₹${dynamicVal.toLocaleString('en-IN')} vs ₹${staticBase} static baseline). ${note}`;
}

async function analyzeImage() {
    const fileInput = document.getElementById('imageInput');
    if (!fileInput.files.length) {
        alert("Please select or drop a solar panel image first.");
        return;
    }

    const btn = document.getElementById('analyzeBtn');
    btn.disabled = true;
    dropZone.classList.add('scanning');
    setStatus("[Stage 1/3] Framing panel & running ResNet50 + Random Forest inference...");

    try {
        const formData = new FormData();
        formData.append("file", fileInput.files[0]);

        const res = await fetch("/api/analyze", { method: "POST", body: formData });
        const data = await res.json();

        // Stage 2: Triage & Confidence Ring
        document.getElementById('nodeGood').className = 'triage-node';
        document.getElementById('nodeElectric').className = 'triage-node';
        document.getElementById('nodePhysical').className = 'triage-node';

        const badge = document.getElementById('classBadge');
        const strategyBox = document.getElementById('strategyBox');
        badge.textContent = data.classification;

        if (data.classification === "good condition") {
            badge.className = "badge good";
            strategyBox.style.borderLeftColor = "#10b981";
            document.getElementById('nodeGood').classList.add('active-good');
        } else if (data.classification === "electric faulty") {
            badge.className = "badge electric";
            strategyBox.style.borderLeftColor = "#f59e0b";
            document.getElementById('nodeElectric').classList.add('active-electric');
        } else {
            badge.className = "badge physical";
            strategyBox.style.borderLeftColor = "#f43f5e";
            document.getElementById('nodePhysical').classList.add('active-physical');
        }

        const conf = Math.max(0, Math.min(100, Number(data.confidence_percent) || 0));
        const circumference = 2 * Math.PI * 35;
        document.getElementById('confRing').style.strokeDashoffset = circumference * (1 - conf / 100);
        document.getElementById('confidenceText').textContent = `${conf}% Conf.`;

        // Stage 3: Recovery Yield, Cut Stats & Economics
        const yieldPct = Math.max(0, Math.min(100, Number(data.predicted_recovery_yield_pct) || 0));
        document.getElementById('yieldValue').textContent = `${yieldPct}%`;
        document.getElementById('yieldBar').style.width = `${yieldPct}%`;

        const estRupees = Math.round((yieldPct / 100) * 1200);
        document.getElementById('estValueSub').textContent = `Est. Material Value (₹1,200 demo ref): ₹${estRupees.toLocaleString('en-IN')}`;

        const summary = data.cut_summary || {};
        const defectPct = ((Number(summary.defect_area_ratio) || 0) * 100).toFixed(1);
        document.getElementById('defectValue').textContent = `${defectPct}%`;
        document.getElementById('cutLengthValue').textContent = `${summary.total_cut_length_mm ?? 0} mm`;
        document.getElementById('segmentsSub').textContent = `${summary.num_cut_segments ?? 0} Cut Segments`;
        const powerW = Number(summary.laser_power_w ?? 0);
        document.getElementById('laserPowerValue').textContent = `${powerW} W`;
        document.getElementById('routingSub').textContent = powerW > 0 ? "Laser Cut Active" : "Thermal / Crushing Route";

        updateEconomicsCard(data, yieldPct);

        const defaultSteps = data.classification === "good condition"
            ? ["Execute full-module laser separation to recover glass, silicon cells, and conductive metals."]
            : data.classification === "electric faulty"
                ? ["Cut perimeter glass margin while excluding electrically faulty semiconductor zones."]
                : ["Bypass laser cutting; apply thermal delamination and mechanical glass cullet recovery."];

        document.getElementById('strategyTitle').textContent =
            data.recovery_strategy || `Recommended Protocol: ${data.classification.toUpperCase()}`;

        const stepsList = document.getElementById('stepsList');
        stepsList.innerHTML = "";
        (data.process_steps && data.process_steps.length ? data.process_steps : defaultSteps).forEach((s, i) => {
            const li = document.createElement("li");
            li.textContent = `${i + 1}. ${s}`;
            stepsList.appendChild(li);
        });

        document.getElementById('cutImg').src = data.cut_image_b64;
        document.getElementById('outputTag').textContent = data.classification.toUpperCase();

        latestWaypointsJson = JSON.stringify(data.laser_trajectory_points ?? []);
        document.getElementById('coordsBox').textContent = latestWaypointsJson;

        document.getElementById('resultCard').style.display = 'block';
        setStatus("[Done] All pipeline stages complete.");
    } finally {
        btn.disabled = false;
        dropZone.classList.remove('scanning');
    }
}

function copyPitchSummary() {
    if (!latestPitchText) return;
    navigator.clipboard.writeText(latestPitchText);
    const btn = document.getElementById('copyPitchBtn');
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = "Copy Pitch Summary"; }, 1800);
}

function copyWaypoints() {
    navigator.clipboard.writeText(latestWaypointsJson);
    const btn = document.getElementById('copyBtn');
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = "Copy JSON"; }, 1800);
}
</script>
</body>
</html>
"""

def to_base64(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE

@app.post("/api/analyze")
async def analyze_endpoint(file: UploadFile = File(...)):
    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = analyze_solar_panel(temp_path, model, class_names, device)

    return {
        "classification": result["classification"],
        "confidence_percent": result["confidence_percent"],
        "recovery_strategy": result.get("recovery_strategy", ""),
        "process_steps": result.get("process_steps", []),
        "predicted_recovery_yield_pct": result["predicted_recovery_yield_pct"],
        "cut_summary": result["cut_summary"],
        "laser_trajectory_points": result["laser_trajectory_points"],
        "original_image_b64": to_base64(temp_path),
        "cut_image_b64": to_base64(result["output_image"])
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
