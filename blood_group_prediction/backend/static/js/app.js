/**
 * Blood Group Prediction Using Fingerprints - Interactive Client Application
 * Medi-Caps University, Indore (August - December 2026)
 */

document.addEventListener("DOMContentLoaded", () => {
    // State
    let selectedFile = null;
    let selectedSampleUrl = null;

    // Elements
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const dropzoneText = document.getElementById("dropzoneText");
    const sampleChipsContainer = document.getElementById("sampleChips");
    const predictBtn = document.getElementById("predictBtn");
    const modelSelect = document.getElementById("modelSelect");
    const targetSelect = document.getElementById("targetSelect");
    const alertBox = document.getElementById("alertBox");

    // Stage Images
    const rawImg = document.getElementById("rawImg");
    const grayImg = document.getElementById("grayImg");
    const claheImg = document.getElementById("claheImg");
    const rawPlaceholder = document.getElementById("rawPlaceholder");
    const grayPlaceholder = document.getElementById("grayPlaceholder");
    const clahePlaceholder = document.getElementById("clahePlaceholder");

    // Results Elements
    const resultCard = document.getElementById("resultCard");
    const badgeValue = document.getElementById("badgeValue");
    const confidenceValue = document.getElementById("confidenceValue");
    const latencyValue = document.getElementById("latencyValue");
    const modelMetaValue = document.getElementById("modelMetaValue");
    const probList = document.getElementById("probList");

    // Initialize Tabs
    initTabs();
    // Load Samples
    loadSampleGallery();
    // Load Benchmarks and Stats
    loadDatasetStats();
    loadBenchmarks();

    // -------------------------------------------------------------------------
    // Tab Navigation
    // -------------------------------------------------------------------------
    function initTabs() {
        const tabBtns = document.querySelectorAll(".tab-btn");
        tabBtns.forEach(btn => {
            btn.addEventListener("click", () => {
                tabBtns.forEach(b => b.classList.remove("active"));
                document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));

                btn.classList.add("active");
                const targetId = btn.getAttribute("data-tab");
                const targetPane = document.getElementById(targetId);
                if (targetPane) targetPane.classList.add("active");
            });
        });
    }

    // -------------------------------------------------------------------------
    // File Drop & Selection
    // -------------------------------------------------------------------------
    dropzone.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFileSelection(e.target.files[0]);
        }
    });

    ["dragenter", "dragover"].forEach(name => {
        dropzone.addEventListener(name, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("dragover");
        });
    });

    ["dragleave", "drop"].forEach(name => {
        dropzone.addEventListener(name, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("dragover");
        });
    });

    dropzone.addEventListener("drop", (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFileSelection(e.dataTransfer.files[0]);
        }
    });

    function handleFileSelection(file) {
        selectedFile = file;
        selectedSampleUrl = null;
        dropzoneText.innerHTML = `<strong>Selected:</strong> ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        clearSampleChipSelection();
        hideAlert();
        predictBtn.disabled = false;

        // Preview raw
        const reader = new FileReader();
        reader.onload = (ev) => {
            setRawImage(ev.target.result);
        };
        reader.readAsDataURL(file);
    }

    // -------------------------------------------------------------------------
    // Sample Gallery Loading
    // -------------------------------------------------------------------------
    async function loadSampleGallery() {
        try {
            const resp = await fetch("/api/samples?limit_per_class=2");
            if (!resp.ok) return;
            const data = await resp.json();
            const samples = data.samples || [];

            sampleChipsContainer.innerHTML = "";
            samples.forEach((sample, idx) => {
                const chip = document.createElement("button");
                chip.className = "sample-chip";
                chip.type = "button";
                chip.innerText = `${sample.blood_group} sample`;
                chip.title = sample.filename;

                chip.addEventListener("click", () => {
                    selectSample(sample, chip);
                });

                sampleChipsContainer.appendChild(chip);
            });
        } catch (err) {
            console.warn("Could not load samples:", err);
        }
    }

    async function selectSample(sample, chipElement) {
        clearSampleChipSelection();
        chipElement.classList.add("active");
        selectedSampleUrl = sample.url;
        dropzoneText.innerHTML = `<strong>Dataset Sample:</strong> ${sample.blood_group} (${sample.filename})`;
        hideAlert();
        predictBtn.disabled = true;

        try {
            // Fetch blob from API
            const resp = await fetch(sample.url);
            const blob = await resp.blob();
            selectedFile = new File([blob], sample.filename, { type: blob.type || "image/bmp" });
            
            // Preview raw image
            setRawImage(URL.createObjectURL(blob));
            predictBtn.disabled = false;

            // Auto-trigger analysis for snappy UX
            runPrediction();
        } catch (err) {
            showAlert(`Failed to fetch sample image: ${err.message}`, "danger");
            predictBtn.disabled = false;
        }
    }

    function clearSampleChipSelection() {
        document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));
    }

    function setRawImage(src) {
        rawImg.src = src;
        rawImg.style.display = "block";
        if (rawPlaceholder) rawPlaceholder.style.display = "none";
    }

    function setPreprocessedImages(images) {
        if (images.raw_base64) {
            rawImg.src = images.raw_base64;
            rawImg.style.display = "block";
            if (rawPlaceholder) rawPlaceholder.style.display = "none";
        }
        if (images.grayscale_base64) {
            grayImg.src = images.grayscale_base64;
            grayImg.style.display = "block";
            if (grayPlaceholder) grayPlaceholder.style.display = "none";
        }
        if (images.clahe_base64) {
            claheImg.src = images.clahe_base64;
            claheImg.style.display = "block";
            if (clahePlaceholder) clahePlaceholder.style.display = "none";
        }
    }

    // -------------------------------------------------------------------------
    // Prediction Handler
    // -------------------------------------------------------------------------
    predictBtn.addEventListener("click", () => {
        runPrediction();
    });

    async function runPrediction() {
        if (!selectedFile) {
            showAlert("Please upload a fingerprint image or choose a dataset sample first.", "info");
            return;
        }

        hideAlert();
        predictBtn.disabled = true;
        predictBtn.innerHTML = `<span class="spinner"></span> Processing Ridge Patterns...`;

        const formData = new FormData();
        formData.append("file", selectedFile);
        formData.append("model_type", modelSelect.value);
        formData.append("target_type", targetSelect.value);

        try {
            const resp = await fetch("/api/predict", {
                method: "POST",
                body: formData,
            });

            const data = await resp.json();
            if (!resp.ok) {
                throw new Error(data.detail || "Prediction request failed.");
            }

            // Display Preprocessed images
            if (data.images) {
                setPreprocessedImages(data.images);
            }

            // Display Prediction Results
            badgeValue.innerText = data.predicted_class;
            confidenceValue.innerText = `Confidence: ${data.confidence_pct}`;
            latencyValue.innerText = `Inference: ${data.latency_ms} ms`;
            modelMetaValue.innerText = `Model: ${data.model_name} | Mode: ${data.target_type}`;

            // Render Probability Distribution
            renderProbabilityBars(data.probabilities);

            resultCard.classList.add("visible");
            resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });

        } catch (err) {
            showAlert(`Inference Error: ${err.message}`, "danger");
        } finally {
            predictBtn.disabled = false;
            predictBtn.innerHTML = `🚀 Analyze Fingerprint & Predict`;
        }
    }

    function renderProbabilityBars(probabilities) {
        probList.innerHTML = "";
        const sorted = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);

        sorted.forEach(([cls, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const item = document.createElement("div");
            item.className = "prob-item";
            item.innerHTML = `
                <div class="prob-meta">
                    <span>${cls}</span>
                    <span>${pct}%</span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width: ${pct}%"></div>
                </div>
            `;
            probList.appendChild(item);
        });
    }

    // -------------------------------------------------------------------------
    // Dataset Stats Loader
    // -------------------------------------------------------------------------
    async function loadDatasetStats() {
        try {
            const resp = await fetch("/api/dataset/stats");
            if (!resp.ok) return;
            const data = await resp.json();

            const totalEl = document.getElementById("statTotalImages");
            if (totalEl) totalEl.innerText = `${data.total_images.toLocaleString()} images`;

            const tbody8 = document.getElementById("statsTbody8");
            if (tbody8 && data.classes_8) {
                tbody8.innerHTML = Object.entries(data.classes_8)
                    .map(([cls, cnt]) => `<tr><td><strong>${cls}</strong></td><td>${cnt}</td><td>${((cnt / data.total_images) * 100).toFixed(1)}%</td></tr>`)
                    .join("");
            }

            const tbodyAbo = document.getElementById("statsTbodyAbo");
            if (tbodyAbo && data.classes_abo) {
                tbodyAbo.innerHTML = Object.entries(data.classes_abo)
                    .map(([cls, cnt]) => `<tr><td><strong>${cls}</strong></td><td>${cnt}</td><td>${((cnt / data.total_images) * 100).toFixed(1)}%</td></tr>`)
                    .join("");
            }
        } catch (e) {
            console.warn("Could not load stats:", e);
        }
    }

    // -------------------------------------------------------------------------
    // Benchmark Loader
    // -------------------------------------------------------------------------
    async function loadBenchmarks() {
        try {
            const resp = await fetch("/api/benchmarks");
            if (!resp.ok) return;
            const data = await resp.json();

            const tbody = document.getElementById("benchmarkTbody");
            if (!tbody) return;

            let html = "";
            const allRecords = [...(data.abo || []), ...(data["8class"] || [])];

            if (allRecords.length === 0) {
                tbody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--muted);">No benchmark runs saved yet.</td></tr>`;
                return;
            }

            allRecords.forEach(r => {
                html += `
                    <tr>
                        <td><strong>${r.model_name}</strong></td>
                        <td>${r.target_type}</td>
                        <td><span style="color: var(--primary); font-weight: 600;">${r.accuracy}</span></td>
                        <td>${r.balanced_acc}</td>
                        <td>${r.macro_f1}</td>
                        <td>${r.latency}</td>
                    </tr>
                `;
            });
            tbody.innerHTML = html;
        } catch (e) {
            console.warn("Could not load benchmarks:", e);
        }
    }

    // -------------------------------------------------------------------------
    // Alert Helpers
    // -------------------------------------------------------------------------
    function showAlert(msg, type = "info") {
        alertBox.className = `alert alert-${type}`;
        alertBox.innerText = msg;
        alertBox.style.display = "block";
    }

    function hideAlert() {
        alertBox.style.display = "none";
    }
});
