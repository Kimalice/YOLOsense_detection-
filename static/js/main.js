const app = {
    currentFile: null,
    alarmPlaying: false,
    liveFeedInterval: null,
    lastAlarmTime: 0,
    alarmTimeout: null,
    statusPollInterval: null,

    
    // UI Elements
    views: ['landing', 'app', 'dashboard', 'live', 'upload', 'history'],
    alarmAudio: document.getElementById('alarm-audio'),
    
    init() {
        this.loadHistory();
        this.updateDashboardWidgets();
    },

    // ─────────────────────────────────────────────────────────────
    // ROUTING / VIEW SWITCHING
    // ─────────────────────────────────────────────────────────────
    switchView(target) {
        // App vs Landing
        if(target === 'landing') {
            document.getElementById('view-landing').classList.remove('hidden');
            document.getElementById('view-app').classList.add('hidden');
            this.stopLive();
            return;
        } else {
            document.getElementById('view-landing').classList.add('hidden');
            document.getElementById('view-app').classList.remove('hidden');
        }

        // Section Switching
        const sections = ['dashboard', 'live', 'upload', 'history'];
        if(sections.includes(target)) {
            sections.forEach(sec => {
                const el = document.getElementById(`sec-${sec}`);
                if(el) el.classList.add('hidden');
            });
            document.getElementById(`sec-${target}`).classList.remove('hidden');
            
            // Sidebar active state
            document.querySelectorAll('.menu-item').forEach(item => {
                if(item.dataset.target) {
                    item.classList.remove('active');
                    if(item.dataset.target === target) item.classList.add('active');
                }
            });

            // Set Title
            const titles = {
                'dashboard': 'Dashboard',
                'live': 'Live Monitoring',
                'upload': 'Upload Media',
                'history': 'Detection History'
            };
            document.getElementById('page-title').innerText = titles[target];

            // Cleanup / Initialization on switch
            if(target !== 'live') this.stopLive();
            if(target === 'history') this.renderHistoryTable();
            if(target === 'dashboard') this.updateDashboardWidgets();
        }
    },


    // ─────────────────────────────────────────────────────────────
    // LIVE CAMERA
    // ─────────────────────────────────────────────────────────────
    startLive() {
        document.getElementById('live-placeholder').classList.add('hidden');
        const feed = document.getElementById('live-video-feed');
        feed.classList.remove('hidden');
        
        // Since backend handles the processing, we just point the img to the endpoint
        feed.src = "/video_feed";
        
        const statusCard = document.getElementById('live-status-card');
        const statusText = document.getElementById('live-status-text');
        
        statusCard.style.borderColor = "var(--glass-border)";
        statusCard.style.boxShadow = "none";
        statusText.className = "status-indicator status-normal";
        statusText.innerHTML = `<span class="pulse-dot"></span> STATUS: Monitoring`;
        
        // Polling loop for alarm
        if(this.statusPollInterval) clearInterval(this.statusPollInterval);
        this.statusPollInterval = setInterval(async () => {
            try {
                const res = await fetch('/api/status');
                const data = await res.json();
                if(data.alarm) {
                    statusCard.style.borderColor = "var(--accent-red)";
                    statusCard.style.boxShadow = "0 0 20px rgba(214,69,69,0.2)";
                    statusText.className = "status-indicator status-danger";
                    statusText.innerHTML = `🚨 FALL DETECTED`;
                    this.playAlarm();
                    this.updateRiskLevel("fall");
                    
                    // Reset UI to normal after 10s if no new alarm
                    setTimeout(() => {
                        if (!this.alarmPlaying) {
                            statusCard.style.borderColor = "var(--glass-border)";
                            statusCard.style.boxShadow = "none";
                            statusText.className = "status-indicator status-normal";
                            statusText.innerHTML = `<span class="pulse-dot"></span> STATUS: Monitoring`;
                            this.updateRiskLevel("safe");
                        }
                    }, 10000);
                }
            } catch(e) {}
        }, 1000);
    },

    stopLive() {
        if(this.statusPollInterval) {
            clearInterval(this.statusPollInterval);
            this.statusPollInterval = null;
        }
        const feed = document.getElementById('live-video-feed');
        feed.src = "";
        feed.classList.add('hidden');
        document.getElementById('live-placeholder').classList.remove('hidden');
        this.stopAlarm();
    },

    
    // ─────────────────────────────────────────────────────────────
    // UPLOAD LOGIC
    // ─────────────────────────────────────────────────────────────
    handleFileSelect(e) {
        const file = e.target.files[0];
        if(!file) return;
        
        this.currentFile = file;
        document.getElementById('file-name-display').innerText = file.name;
        document.getElementById('upload-error').classList.add('hidden');
        document.getElementById('upload-result-section').classList.add('hidden');
        
        // Preview
        const previewBox = document.getElementById('media-preview-box');
        previewBox.innerHTML = '';
        const url = URL.createObjectURL(file);
        
        if(file.type.startsWith('video/')) {
            previewBox.innerHTML = `<video class="preview-media" src="${url}" controls></video>`;
        } else if(file.type.startsWith('image/')) {
            previewBox.innerHTML = `<img class="preview-media" src="${url}">`;
        }
        
        document.getElementById('preview-section').classList.remove('hidden');
        document.getElementById('drop-zone').classList.add('hidden');
    },

    clearUpload() {
        this.currentFile = null;
        document.getElementById('file-input').value = '';
        document.getElementById('preview-section').classList.add('hidden');
        document.getElementById('drop-zone').classList.remove('hidden');
        document.getElementById('upload-result-section').classList.add('hidden');
    },

    async submitUpload() {
        if(!this.currentFile) return;
        
        const btn = document.getElementById('btn-analyze');
        btn.innerText = "Processing...";
        btn.disabled = true;
        
        const formData = new FormData();
        formData.append('file', this.currentFile);
        
        try {
            const res = await fetch('/process', { method: 'POST', body: formData });
            const data = await res.json();
            
            if(!res.ok || !data.success) throw new Error(data.error || "Unknown error");
            
            this.renderUploadResult(data.result_file, data.stats, this.currentFile.name);
            
        } catch(err) {
            const errDiv = document.getElementById('upload-error');
            errDiv.innerText = err.message;
            errDiv.classList.remove('hidden');
        } finally {
            btn.innerText = "Process Media";
            btn.disabled = false;
        }
    },

    renderUploadResult(resultFile, stats, origName) {
        document.getElementById('upload-result-section').classList.remove('hidden');
        
        const isVideo = resultFile.endsWith('.mp4');
        const vPlayer = document.getElementById('result-video-player');
        const iPlayer = document.getElementById('result-img-player');
        
        if(isVideo) {
            iPlayer.classList.add('hidden');
            vPlayer.src = "/results/" + resultFile;
            vPlayer.classList.remove('hidden');
            vPlayer.play().catch(e=>console.log(e));
        } else {
            vPlayer.classList.add('hidden');
            iPlayer.src = "/results/" + resultFile;
            iPlayer.classList.remove('hidden');
        }
        
        const sCard = document.getElementById('upload-status-card');
        const sText = document.getElementById('upload-status-text');
        
        // Stats
        document.getElementById('upload-stats-details').innerText = 
            `Frames: ${stats.total_frames} | Fall Events: ${stats.fall_frames} | Pre-Falls: ${stats.pre_fall_frames} | Max Conf: ${(stats.max_confidence*100).toFixed(1)}%`;
            
        // Status checks
        let isFall = stats.fall_detected;
        let isPreFall = stats.pre_fall_detected;
        let eventType = "Normal";
        
        if(isFall) {
            sText.className = "status-indicator status-danger";
            sText.innerHTML = `🚨 FALL DETECTED`;
            sCard.style.borderColor = "var(--accent-red)";
            sCard.style.boxShadow = "0 0 20px rgba(214,69,69,0.2)";
            this.playAlarm();
            eventType = "Fall Alert";
            this.updateRiskLevel("fall");
        } else if(isPreFall) {
            sText.className = "status-indicator status-warning";
            sText.innerHTML = `⚠ PRE-FALL WARNING`;
            sCard.style.borderColor = "#FBBF24";
            sCard.style.boxShadow = "0 0 20px rgba(251,191,36,0.2)";
            eventType = "Pre-Fall Risk";
            this.updateRiskLevel("warning");
        } else {
            sText.className = "status-indicator status-normal";
            sText.innerHTML = `✅ Analysis Complete`;
            sCard.style.borderColor = "var(--glass-border)";
            sCard.style.boxShadow = "none";
            this.updateRiskLevel("safe");
        }
        
        // Log to history
        this.saveToHistory({
            date: new Date().toLocaleDateString(),
            time: new Date().toLocaleTimeString(),
            type: eventType,
            conf: (stats.max_confidence*100).toFixed(1),
            file: origName,
            result: resultFile
        });
        
        // Update dashboard counters locally
        let pCount = parseInt(localStorage.getItem('fg_proc')||'0') + 1;
        let aCount = parseInt(localStorage.getItem('fg_alerts')||'0') + (isFall || isPreFall ? 1 : 0);
        let tFrames = parseInt(localStorage.getItem('fg_frames')||'0') + stats.total_frames;
        let tPersons = parseInt(localStorage.getItem('fg_persons')||'0') + stats.persons_detected;
        let tFalls = parseInt(localStorage.getItem('fg_falls')||'0') + stats.fall_frames;
        let tPrefalls = parseInt(localStorage.getItem('fg_prefalls')||'0') + stats.pre_fall_frames;
        
        localStorage.setItem('fg_proc', pCount);
        localStorage.setItem('fg_alerts', aCount);
        localStorage.setItem('fg_frames', tFrames);
        localStorage.setItem('fg_persons', tPersons);
        localStorage.setItem('fg_falls', tFalls);
        localStorage.setItem('fg_prefalls', tPrefalls);

        // Timeline rendering
        if(stats.timeline && stats.timeline.length > 0) {
            document.getElementById('upload-timeline-section').classList.remove('hidden');
            document.getElementById('upload-timeline-list').innerHTML = stats.timeline.map(t => {
                let clr = t.event === "FALL DETECTED" ? "var(--accent-red)" : "#FBBF24";
                return `<div style="margin-bottom: 8px;">
                    <strong style="color: var(--text-muted);">${t.time}</strong> &nbsp;
                    <span style="color: ${clr}; font-weight: bold;">${t.event}</span> &nbsp;
                    <span style="color: var(--text-muted);">(Frame: ${t.frame}, Conf: ${t.confidence}%)</span>
                </div>`;
            }).join('');
        } else {
            document.getElementById('upload-timeline-section').classList.add('hidden');
        }
    },
    
    async submitDemo(demoId) {
        document.getElementById('upload-result-section').classList.add('hidden');
        const btn = document.getElementById(`btn-demo-${demoId}`);
        const oldText = btn.innerText;
        btn.innerText = "Running...";
        btn.disabled = true;
        
        try {
            const res = await fetch(`/process_demo/${demoId}`);
            const data = await res.json();
            if(!res.ok || !data.success) throw new Error(data.error || "Server error");
            this.renderUploadResult(data.result_file, data.stats, `Demo ${demoId}`);
        } catch(err) {
            alert("Demo failed: " + err.message);
        } finally {
            btn.innerText = oldText;
            btn.disabled = false;
        }
    },


    // ─────────────────────────────────────────────────────────────
    // HISTORY & DASHBOARD
    // ─────────────────────────────────────────────────────────────
    saveToHistory(record) {
        let h = JSON.parse(localStorage.getItem('fg_history') || '[]');
        h.unshift(record); // add to top
        if(h.length > 50) h.pop(); // keep last 50
        localStorage.setItem('fg_history', JSON.stringify(h));
    },
    
    loadHistory() {
        return JSON.parse(localStorage.getItem('fg_history') || '[]');
    },
    
    clearHistory() {
        localStorage.removeItem('fg_history');
        localStorage.setItem('fg_alerts', '0');
        localStorage.setItem('fg_proc', '0');
        localStorage.setItem('fg_frames', '0');
        localStorage.setItem('fg_persons', '0');
        localStorage.setItem('fg_falls', '0');
        localStorage.setItem('fg_prefalls', '0');
        this.renderHistoryTable();
        this.updateDashboardWidgets();
    },
    
    renderHistoryTable() {
        const h = this.loadHistory();
        const tbody = document.getElementById('history-tbody');
        const empty = document.getElementById('history-empty');
        const table = document.getElementById('history-tbody').parentElement;
        
        if(h.length === 0) {
            empty.classList.remove('hidden');
            table.classList.add('hidden');
        } else {
            empty.classList.add('hidden');
            table.classList.remove('hidden');
            
            tbody.innerHTML = h.map(r => {
                let badgeClass = '';
                if(r.type === 'Fall Alert') badgeClass = 'badge-red';
                else if(r.type === 'Pre-Fall Risk') badgeClass = 'badge-yellow';
                else badgeClass = '';
                
                let typeHtml = badgeClass ? `<span class="badge ${badgeClass}">${r.type}</span>` : r.type;
                
                return `<tr>
                    <td>${r.date}</td>
                    <td>${r.time}</td>
                    <td>${typeHtml}</td>
                    <td>${r.conf}%</td>
                    <td><a href="/results/${r.result}" target="_blank" style="color: var(--primary-blue);">View Output</a></td>
                </tr>`;
            }).join('');
        }
    },
    
    updateDashboardWidgets() {
        const pCount = localStorage.getItem('fg_proc') || '0';
        const aCount = localStorage.getItem('fg_alerts') || '0';
        const tFrames = localStorage.getItem('fg_frames') || '0';
        const tPersons = localStorage.getItem('fg_persons') || '0';
        const tFalls = localStorage.getItem('fg_falls') || '0';
        const tPrefalls = localStorage.getItem('fg_prefalls') || '0';
        
        const elTotalProc = document.getElementById('dash-total-processed');
        const elTotalAlerts = document.getElementById('dash-total-alerts');
        const elFrames = document.getElementById('dash-frames');
        const elPersons = document.getElementById('dash-persons');
        const elFalls = document.getElementById('dash-falls');
        const elPrefalls = document.getElementById('dash-prefalls');
        
        if(elTotalProc) elTotalProc.innerText = pCount;
        if(elTotalAlerts) elTotalAlerts.innerText = aCount;
        if(elFrames) elFrames.innerText = tFrames;
        if(elPersons) elPersons.innerText = tPersons;
        if(elFalls) elFalls.innerText = tFalls;
        if(elPrefalls) elPrefalls.innerText = tPrefalls;
        
        const h = this.loadHistory().slice(0, 3); // top 3
        const table = document.getElementById('dash-history-table');
        const empty = document.getElementById('dash-empty-history');
        
        if(h.length > 0) {
            empty.classList.add('hidden');
            table.classList.remove('hidden');
            table.querySelector('tbody').innerHTML = h.map(r => 
                `<tr><td style="color: var(--text-muted); font-size: 0.85rem;">${r.time}</td>
                 <td style="font-size: 0.85rem;">${r.type}</td></tr>`
            ).join('');
        } else {
            empty.classList.remove('hidden');
            table.classList.add('hidden');
        }
    },

    // ─────────────────────────────────────────────────────────────
    // ALARMS
    // ─────────────────────────────────────────────────────────────
    playAlarm() {
        const now = Date.now();
        if(now - this.lastAlarmTime < 10000) {
            return; // Cooldown active
        }
        
        if(!this.alarmPlaying) {
            this.alarmAudio.loop = true;
            this.alarmAudio.play().catch(e=>console.log("Audio autoplay blocked", e));
            this.alarmPlaying = true;
            this.lastAlarmTime = now;
            
            // 10 second limit
            if(this.alarmTimeout) clearTimeout(this.alarmTimeout);
            this.alarmTimeout = setTimeout(() => {
                this.stopAlarm();
            }, 10000);
        }
        document.getElementById('btn-stop-alarm').classList.remove('hidden');
    },
    
    stopAlarm() {
        if(this.alarmTimeout) {
            clearTimeout(this.alarmTimeout);
            this.alarmTimeout = null;
        }
        this.alarmAudio.pause();
        this.alarmAudio.currentTime = 0;
        this.alarmPlaying = false;
        document.getElementById('btn-stop-alarm').classList.add('hidden');
    },

    // ─────────────────────────────────────────────────────────────
    // UI UPDATES
    // ─────────────────────────────────────────────────────────────
    updateRiskLevel(status){
        const indicator = document.getElementById("risk-indicator");
        const card = document.getElementById("global-risk-card");
        const text = document.getElementById("risk-status-text");
        
        if(!indicator || !card || !text) return;

        if(status === "safe"){
            indicator.innerText = "LOW";
            indicator.style.color = "#22C55E";
            card.style.borderLeftColor = "#22C55E";
            text.innerText = "System Monitoring Active";
        }

        if(status === "warning"){
            indicator.innerText = "MEDIUM";
            indicator.style.color = "#F59E0B";
            card.style.borderLeftColor = "#F59E0B";
            text.innerText = "Pre-Fall Warning Detected";
        }

        if(status === "fall"){
            indicator.innerText = "HIGH";
            indicator.style.color = "#EF4444";
            card.style.borderLeftColor = "#EF4444";
            text.innerText = "⚠ FALL DETECTED";
        }
    }
};

// Handle drag and drop styling centrally
document.addEventListener("DOMContentLoaded", () => {
    app.init();
    
    const dz = document.getElementById('drop-zone');
    if(dz) {
        dz.addEventListener('dragenter', e => { e.preventDefault(); dz.classList.add('dragover'); });
        dz.addEventListener('dragleave', e => { e.preventDefault(); dz.classList.remove('dragover'); });
        dz.addEventListener('dragover', e => { e.preventDefault(); });
        dz.addEventListener('drop', e => {
            e.preventDefault();
            dz.classList.remove('dragover');
            if(e.dataTransfer.files.length) {
                app.handleFileSelect({ target: { files: e.dataTransfer.files }});
            }
        });
    }
});
