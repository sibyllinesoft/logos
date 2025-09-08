/**
 * Mini-ARC Demo - Backstage Risk Panel
 * Real-time monitoring system for live demo presentations
 */

class BackstagePanel {
    constructor() {
        this.isInitialized = false;
        this.isSilentMode = false;
        this.startTime = Date.now();
        this.demoStartTime = Date.now();
        this.lastUpdateTime = Date.now();
        
        // Data storage
        this.metrics = {
            dominance: {
                value: 0,
                pageSize: 1,
                alertCount: 0,
                lastAlert: null
            },
            performance: {
                forcedExpandRate: 0,
                p95Latency: 0,
                history: []
            },
            memory: {
                pressure: 15,
                p50: 12,
                p95: 28,
                p99: 35,
                distribution: [],
                history: []
            },
            system: {
                cpu: 25,
                memory: 42,
                disk: 'Low',
                network: 'Stable'
            }
        };
        
        // Alert system
        this.alerts = [];
        this.activeAlerts = new Set();
        
        // Charts
        this.charts = {};
        
        // Event log
        this.eventLog = [];
        
        this.init();
    }
    
    init() {
        if (this.isInitialized) return;
        
        this.setupEventListeners();
        this.initializeCharts();
        this.startMonitoring();
        this.updateDisplay();
        
        this.log('INFO', 'Backstage monitoring system initialized');
        this.isInitialized = true;
    }
    
    setupEventListeners() {
        // Keyboard shortcuts
        document.addEventListener('keydown', this.handleKeyboard.bind(this));
        
        // Control buttons
        document.getElementById('silentMode').addEventListener('click', this.toggleSilentMode.bind(this));
        document.getElementById('exportData').addEventListener('click', this.exportData.bind(this));
        document.getElementById('emergencyStop').addEventListener('click', this.emergencyStop.bind(this));
        
        // Alert banner
        document.getElementById('dismissAlert').addEventListener('click', this.dismissAlert.bind(this));
        
        // Log controls
        document.getElementById('clearLog').addEventListener('click', this.clearLog.bind(this));
        document.getElementById('exportLog').addEventListener('click', this.exportLog.bind(this));
        
        // Trend controls
        document.getElementById('trendTimeRange').addEventListener('change', this.updateTrends.bind(this));
        
        // Help system
        document.getElementById('closeHelp').addEventListener('click', this.hideHelp.bind(this));
        
        // Window events
        window.addEventListener('beforeunload', this.handleBeforeUnload.bind(this));
    }
    
    initializeCharts() {
        // Performance correlation chart
        const perfCtx = document.getElementById('performanceChart').getContext('2d');
        this.charts.performance = new Chart(perfCtx, {
            type: 'scatter',
            data: {
                datasets: [{
                    label: 'Forced-Expand vs P95 Latency',
                    data: [],
                    backgroundColor: 'rgba(68, 136, 255, 0.6)',
                    borderColor: 'rgba(68, 136, 255, 1)',
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    }
                },
                scales: {
                    x: {
                        title: {
                            display: true,
                            text: 'Forced-Expand Rate (%)',
                            color: '#cccccc'
                        },
                        grid: {
                            color: 'rgba(255, 255, 255, 0.1)'
                        },
                        ticks: {
                            color: '#cccccc'
                        }
                    },
                    y: {
                        title: {
                            display: true,
                            text: 'P95 Latency (ms)',
                            color: '#cccccc'
                        },
                        grid: {
                            color: 'rgba(255, 255, 255, 0.1)'
                        },
                        ticks: {
                            color: '#cccccc'
                        }
                    }
                }
            }
        });
        
        // Memory CDF chart
        const memoryCtx = document.getElementById('memoryCDFChart').getContext('2d');
        this.charts.memoryCDF = new Chart(memoryCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Memory Pressure CDF',
                    data: [],
                    backgroundColor: 'rgba(0, 255, 136, 0.1)',
                    borderColor: 'rgba(0, 255, 136, 1)',
                    borderWidth: 2,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false
                    }
                },
                scales: {
                    x: {
                        title: {
                            display: true,
                            text: 'Memory Usage (%)',
                            color: '#cccccc'
                        },
                        grid: {
                            color: 'rgba(255, 255, 255, 0.1)'
                        },
                        ticks: {
                            color: '#cccccc'
                        }
                    },
                    y: {
                        title: {
                            display: true,
                            text: 'Cumulative Probability',
                            color: '#cccccc'
                        },
                        grid: {
                            color: 'rgba(255, 255, 255, 0.1)'
                        },
                        ticks: {
                            color: '#cccccc'
                        }
                    }
                }
            }
        });
        
        // Historical trends chart
        const trendsCtx = document.getElementById('trendsChart').getContext('2d');
        this.charts.trends = new Chart(trendsCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Dominance Counter',
                        data: [],
                        borderColor: 'rgba(255, 68, 68, 1)',
                        backgroundColor: 'rgba(255, 68, 68, 0.1)',
                        borderWidth: 2,
                        fill: false,
                        yAxisID: 'y'
                    },
                    {
                        label: 'P95 Latency (ms)',
                        data: [],
                        borderColor: 'rgba(68, 136, 255, 1)',
                        backgroundColor: 'rgba(68, 136, 255, 0.1)',
                        borderWidth: 2,
                        fill: false,
                        yAxisID: 'y1'
                    },
                    {
                        label: 'Memory Pressure (%)',
                        data: [],
                        borderColor: 'rgba(0, 255, 136, 1)',
                        backgroundColor: 'rgba(0, 255, 136, 0.1)',
                        borderWidth: 2,
                        fill: false,
                        yAxisID: 'y2'
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: {
                            color: '#cccccc'
                        }
                    }
                },
                scales: {
                    x: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.1)'
                        },
                        ticks: {
                            color: '#cccccc'
                        }
                    },
                    y: {
                        type: 'linear',
                        display: true,
                        position: 'left',
                        title: {
                            display: true,
                            text: 'Dominance',
                            color: '#cccccc'
                        },
                        grid: {
                            color: 'rgba(255, 255, 255, 0.1)'
                        },
                        ticks: {
                            color: '#cccccc'
                        }
                    },
                    y1: {
                        type: 'linear',
                        display: false,
                        position: 'right',
                        grid: {
                            drawOnChartArea: false
                        }
                    },
                    y2: {
                        type: 'linear',
                        display: false,
                        position: 'right',
                        grid: {
                            drawOnChartArea: false
                        }
                    }
                }
            }
        });
        
        // Generate initial memory CDF data
        this.updateMemoryCDF();
    }
    
    startMonitoring() {
        // Simulate real-time data updates
        setInterval(() => {
            this.updateMetrics();
            this.checkAlerts();
            this.updateDisplay();
            this.updateCharts();
            this.lastUpdateTime = Date.now();
        }, 2000); // Update every 2 seconds
        
        // Update timestamps more frequently
        setInterval(() => {
            this.updateTimestamps();
        }, 1000);
        
        // Simulate periodic data collection
        this.simulateDataCollection();
    }
    
    simulateDataCollection() {
        // This would be replaced with actual API calls in production
        setInterval(() => {
            // Simulate dominance counter changes (rare but critical)
            if (Math.random() < 0.05) { // 5% chance
                this.metrics.dominance.value = Math.random() < 0.1 ? Math.floor(Math.random() * 5) : 0;
            }
            
            // Simulate performance metrics
            this.metrics.performance.forcedExpandRate = Math.max(0, 
                this.metrics.performance.forcedExpandRate + (Math.random() - 0.5) * 5);
            this.metrics.performance.p95Latency = Math.max(10, 
                this.metrics.performance.p95Latency + (Math.random() - 0.5) * 20);
            
            // Simulate memory pressure changes
            this.metrics.memory.pressure = Math.max(5, Math.min(95, 
                this.metrics.memory.pressure + (Math.random() - 0.5) * 10));
            
            // Update system metrics
            this.metrics.system.cpu = Math.max(5, Math.min(95, 
                this.metrics.system.cpu + (Math.random() - 0.5) * 10));
            this.metrics.system.memory = Math.max(10, Math.min(90, 
                this.metrics.system.memory + (Math.random() - 0.5) * 5));
            
            // Add to history
            const now = new Date();
            this.metrics.performance.history.push({
                time: now,
                forcedExpandRate: this.metrics.performance.forcedExpandRate,
                p95Latency: this.metrics.performance.p95Latency
            });
            
            this.metrics.memory.history.push({
                time: now,
                pressure: this.metrics.memory.pressure
            });
            
            // Keep only last 100 data points
            if (this.metrics.performance.history.length > 100) {
                this.metrics.performance.history.shift();
            }
            if (this.metrics.memory.history.length > 100) {
                this.metrics.memory.history.shift();
            }
            
        }, 3000); // Collect data every 3 seconds
    }
    
    updateMetrics() {
        // Update calculated metrics
        this.metrics.memory.p50 = Math.max(5, this.metrics.memory.pressure - 5 + Math.random() * 10);
        this.metrics.memory.p95 = Math.max(this.metrics.memory.pressure, this.metrics.memory.pressure + 10 + Math.random() * 15);
        this.metrics.memory.p99 = Math.max(this.metrics.memory.p95, this.metrics.memory.p95 + 5 + Math.random() * 10);
        
        // Update network and disk status based on system load
        this.metrics.system.disk = this.metrics.system.cpu > 80 ? 'High' : 
                                   this.metrics.system.cpu > 50 ? 'Medium' : 'Low';
        this.metrics.system.network = this.metrics.memory.pressure > 70 ? 'Unstable' : 'Stable';
    }
    
    checkAlerts() {
        const now = Date.now();
        
        // Dominance counter alert (critical)
        if (this.metrics.dominance.value > 0) {
            if (!this.activeAlerts.has('dominance')) {
                this.showAlert('CRITICAL', `Dominance Counter Alert: ${this.metrics.dominance.value} (Expected: 0)`);
                this.activeAlerts.add('dominance');
                this.metrics.dominance.alertCount++;
                this.metrics.dominance.lastAlert = new Date();
                this.log('CRITICAL', `Dominance counter violation: ${this.metrics.dominance.value}`);
            }
        } else {
            this.activeAlerts.delete('dominance');
        }
        
        // Performance correlation alert
        if (this.metrics.performance.forcedExpandRate > 50 && this.metrics.performance.p95Latency > 200) {
            if (!this.activeAlerts.has('performance')) {
                this.showAlert('WARNING', 'High forced-expand rate correlating with increased latency');
                this.activeAlerts.add('performance');
                this.log('WARNING', `Performance correlation alert: ${this.metrics.performance.forcedExpandRate}% expand rate, ${this.metrics.performance.p95Latency}ms latency`);
            }
        } else {
            this.activeAlerts.delete('performance');
        }
        
        // Memory pressure alert
        if (this.metrics.memory.pressure > 80) {
            if (!this.activeAlerts.has('memory')) {
                this.showAlert('HIGH', `High memory pressure: ${this.metrics.memory.pressure}%`);
                this.activeAlerts.add('memory');
                this.log('ERROR', `High memory pressure: ${this.metrics.memory.pressure}%`);
            }
        } else {
            this.activeAlerts.delete('memory');
        }
        
        // System health alerts
        if (this.metrics.system.cpu > 90) {
            if (!this.activeAlerts.has('cpu')) {
                this.showAlert('HIGH', `Critical CPU usage: ${this.metrics.system.cpu}%`);
                this.activeAlerts.add('cpu');
                this.log('ERROR', `Critical CPU usage: ${this.metrics.system.cpu}%`);
            }
        } else {
            this.activeAlerts.delete('cpu');
        }
    }
    
    updateDisplay() {
        // Update dominance counter
        const dominanceEl = document.getElementById('dominanceValue');
        const dominanceRiskEl = document.getElementById('dominanceRisk');
        
        dominanceEl.textContent = this.metrics.dominance.value;
        dominanceEl.className = 'metric-value critical-metric';
        
        if (this.metrics.dominance.value > 0) {
            dominanceEl.classList.add('danger');
            dominanceRiskEl.textContent = 'CRITICAL';
            dominanceRiskEl.className = 'risk-level';
        } else {
            dominanceRiskEl.textContent = 'SAFE';
            dominanceRiskEl.className = 'risk-level';
        }
        
        document.getElementById('pageSize').textContent = this.metrics.dominance.pageSize;
        document.getElementById('lastDominanceAlert').textContent = 
            this.metrics.dominance.lastAlert ? 
            this.metrics.dominance.lastAlert.toLocaleTimeString() : 'Never';
        document.getElementById('dominanceAlertCount').textContent = this.metrics.dominance.alertCount;
        
        // Update performance metrics
        document.getElementById('forcedExpandRate').textContent = 
            `${this.metrics.performance.forcedExpandRate.toFixed(1)}%`;
        document.getElementById('p95Latency').textContent = 
            `${Math.round(this.metrics.performance.p95Latency)}ms`;
            
        const performanceRiskEl = document.getElementById('performanceRisk');
        if (this.metrics.performance.forcedExpandRate > 75 || this.metrics.performance.p95Latency > 300) {
            performanceRiskEl.textContent = 'HIGH';
        } else if (this.metrics.performance.forcedExpandRate > 50 || this.metrics.performance.p95Latency > 200) {
            performanceRiskEl.textContent = 'WARNING';
        } else {
            performanceRiskEl.textContent = 'NORMAL';
        }
        
        // Update memory metrics
        document.getElementById('memoryPressure').textContent = `${Math.round(this.metrics.memory.pressure)}%`;
        document.getElementById('memoryP50').textContent = `${Math.round(this.metrics.memory.p50)}%`;
        document.getElementById('memoryP95').textContent = `${Math.round(this.metrics.memory.p95)}%`;
        document.getElementById('memoryP99').textContent = `${Math.round(this.metrics.memory.p99)}%`;
        
        const memoryRiskEl = document.getElementById('memoryRisk');
        if (this.metrics.memory.pressure > 80) {
            memoryRiskEl.textContent = 'HIGH';
        } else if (this.metrics.memory.pressure > 60) {
            memoryRiskEl.textContent = 'WARNING';
        } else if (this.metrics.memory.pressure > 40) {
            memoryRiskEl.textContent = 'NORMAL';
        } else {
            memoryRiskEl.textContent = 'LOW';
        }
        
        // Update system health
        this.updateHealthIndicator('cpu', this.metrics.system.cpu, `${Math.round(this.metrics.system.cpu)}%`);
        this.updateHealthIndicator('memory', this.metrics.system.memory, `${Math.round(this.metrics.system.memory)}%`);
        document.getElementById('diskValue').textContent = this.metrics.system.disk;
        document.getElementById('networkValue').textContent = this.metrics.system.network;
        
        const systemRiskEl = document.getElementById('systemRisk');
        const maxLoad = Math.max(this.metrics.system.cpu, this.metrics.system.memory);
        if (maxLoad > 90) {
            systemRiskEl.textContent = 'CRITICAL';
        } else if (maxLoad > 75) {
            systemRiskEl.textContent = 'HIGH';
        } else if (maxLoad > 50) {
            systemRiskEl.textContent = 'NORMAL';
        } else {
            systemRiskEl.textContent = 'HEALTHY';
        }
        
        // Update system status
        const hasAlerts = this.activeAlerts.size > 0;
        const statusIndicator = document.getElementById('systemStatus');
        const statusText = document.getElementById('systemStatusText');
        
        if (this.activeAlerts.has('dominance')) {
            statusIndicator.className = 'status-indicator danger';
            statusText.textContent = 'Critical Alert';
        } else if (hasAlerts) {
            statusIndicator.className = 'status-indicator warning';
            statusText.textContent = 'System Warning';
        } else {
            statusIndicator.className = 'status-indicator';
            statusText.textContent = 'System Online';
        }
        
        // Update alert count
        document.getElementById('alertCount').textContent = this.activeAlerts.size;
    }
    
    updateHealthIndicator(type, value, text) {
        const indicator = document.getElementById(`${type}Health`);
        const valueEl = document.getElementById(`${type}Value`);
        
        valueEl.textContent = text;
        
        if (value > 90) {
            indicator.className = 'health-indicator danger';
        } else if (value > 75) {
            indicator.className = 'health-indicator warning';
        } else {
            indicator.className = 'health-indicator';
        }
    }
    
    updateTimestamps() {
        const now = Date.now();
        
        // System uptime
        const uptime = now - this.startTime;
        document.getElementById('systemUptime').textContent = this.formatDuration(uptime);
        
        // Demo duration
        const demoDuration = now - this.demoStartTime;
        document.getElementById('demoDuration').textContent = this.formatDuration(demoDuration);
        
        // Last update
        const lastUpdate = now - this.lastUpdateTime;
        document.getElementById('lastUpdate').textContent = 
            lastUpdate < 60000 ? `${Math.round(lastUpdate / 1000)}s ago` : 'disconnected';
        
        // Update connection status
        const connectionEl = document.getElementById('connectionStatus');
        if (lastUpdate < 10000) {
            connectionEl.textContent = 'Connected';
            connectionEl.className = 'status-value connected';
        } else {
            connectionEl.textContent = 'Disconnected';
            connectionEl.className = 'status-value disconnected';
        }
    }
    
    updateCharts() {
        // Update performance chart
        if (this.metrics.performance.history.length > 1) {
            const data = this.metrics.performance.history.map(h => ({
                x: h.forcedExpandRate,
                y: h.p95Latency
            }));
            this.charts.performance.data.datasets[0].data = data.slice(-20); // Last 20 points
            this.charts.performance.update('none');
        }
        
        // Update trends chart
        const timeRange = document.getElementById('trendTimeRange').value;
        this.updateTrendsChart(timeRange);
        
        // Update memory CDF
        this.updateMemoryCDF();
    }
    
    updateTrendsChart(timeRange) {
        const now = Date.now();
        let cutoffTime;
        
        switch (timeRange) {
            case '1m': cutoffTime = now - 60 * 1000; break;
            case '5m': cutoffTime = now - 5 * 60 * 1000; break;
            case '15m': cutoffTime = now - 15 * 60 * 1000; break;
            case '1h': cutoffTime = now - 60 * 60 * 1000; break;
            default: cutoffTime = now - 5 * 60 * 1000;
        }
        
        // Filter data by time range
        const perfHistory = this.metrics.performance.history.filter(h => h.time.getTime() > cutoffTime);
        const memHistory = this.metrics.memory.history.filter(h => h.time.getTime() > cutoffTime);
        
        if (perfHistory.length === 0) return;
        
        // Create unified timeline
        const labels = perfHistory.map(h => h.time.toLocaleTimeString());
        
        // Add current dominance values (simulated historical data)
        const dominanceData = perfHistory.map(() => this.metrics.dominance.value);
        const latencyData = perfHistory.map(h => h.p95Latency);
        const memoryData = memHistory.length ? memHistory.map(h => h.pressure) : 
                          perfHistory.map(() => this.metrics.memory.pressure);
        
        this.charts.trends.data.labels = labels;
        this.charts.trends.data.datasets[0].data = dominanceData;
        this.charts.trends.data.datasets[1].data = latencyData;
        this.charts.trends.data.datasets[2].data = memoryData;
        
        this.charts.trends.update('none');
    }
    
    updateMemoryCDF() {
        // Generate CDF data points
        const points = [];
        const values = [];
        
        for (let i = 0; i <= 100; i += 5) {
            points.push(i);
            // Simulate CDF with current pressure as median
            const pressure = this.metrics.memory.pressure;
            let prob;
            if (i < pressure) {
                prob = 0.5 * (i / pressure);
            } else {
                prob = 0.5 + 0.5 * ((i - pressure) / (100 - pressure));
            }
            values.push(Math.min(1, Math.max(0, prob)));
        }
        
        this.charts.memoryCDF.data.labels = points;
        this.charts.memoryCDF.data.datasets[0].data = values;
        this.charts.memoryCDF.update('none');
    }
    
    showAlert(level, message) {
        const alert = {
            id: Date.now(),
            level,
            message,
            time: new Date()
        };
        
        this.alerts.push(alert);
        this.log(level, message);
        
        // Show alert banner
        const banner = document.getElementById('alertBanner');
        const messageEl = document.getElementById('alertMessage');
        
        messageEl.textContent = message;
        banner.className = level === 'CRITICAL' ? 'alert-banner critical' : 'alert-banner';
        banner.style.display = 'flex';
        
        // Play audio alert if not in silent mode
        if (!this.isSilentMode && (level === 'CRITICAL' || level === 'HIGH')) {
            this.playAlertSound(level);
        }
    }
    
    dismissAlert() {
        document.getElementById('alertBanner').style.display = 'none';
    }
    
    playAlertSound(level) {
        // Create audio context for alert sounds
        const audioContext = new (window.AudioContext || window.webkitAudioContext)();
        const oscillator = audioContext.createOscillator();
        const gainNode = audioContext.createGain();
        
        oscillator.connect(gainNode);
        gainNode.connect(audioContext.destination);
        
        // Different tones for different alert levels
        if (level === 'CRITICAL') {
            oscillator.frequency.setValueAtTime(800, audioContext.currentTime);
            gainNode.gain.setValueAtTime(0.1, audioContext.currentTime);
            gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.2);
            
            oscillator.start(audioContext.currentTime);
            oscillator.stop(audioContext.currentTime + 0.2);
        } else if (level === 'HIGH') {
            oscillator.frequency.setValueAtTime(600, audioContext.currentTime);
            gainNode.gain.setValueAtTime(0.05, audioContext.currentTime);
            gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.1);
            
            oscillator.start(audioContext.currentTime);
            oscillator.stop(audioContext.currentTime + 0.1);
        }
    }
    
    log(level, message) {
        const entry = {
            time: new Date(),
            level,
            message
        };
        
        this.eventLog.unshift(entry); // Add to beginning
        if (this.eventLog.length > 100) {
            this.eventLog.pop(); // Remove oldest
        }
        
        // Update display
        const logContainer = document.getElementById('eventLog');
        const entryEl = document.createElement('div');
        entryEl.className = `log-entry ${level.toLowerCase()}`;
        
        entryEl.innerHTML = `
            <span class="log-time">${entry.time.toLocaleTimeString()}</span>
            <span class="log-level ${level}">${level}</span>
            <span class="log-message">${message}</span>
        `;
        
        logContainer.insertBefore(entryEl, logContainer.firstChild);
        
        // Keep only last 20 visible entries
        const entries = logContainer.querySelectorAll('.log-entry');
        if (entries.length > 20) {
            logContainer.removeChild(entries[entries.length - 1]);
        }
    }
    
    handleKeyboard(event) {
        switch (event.key) {
            case 's':
            case 'S':
                if (!event.ctrlKey && !event.altKey) {
                    this.toggleSilentMode();
                    event.preventDefault();
                }
                break;
            case 'e':
            case 'E':
                if (!event.ctrlKey && !event.altKey) {
                    this.exportData();
                    event.preventDefault();
                }
                break;
            case 'F1':
                this.emergencyStop();
                event.preventDefault();
                break;
            case '?':
                this.toggleHelp();
                event.preventDefault();
                break;
            case 'Escape':
                this.dismissAlert();
                this.hideHelp();
                break;
        }
    }
    
    toggleSilentMode() {
        this.isSilentMode = !this.isSilentMode;
        const btn = document.getElementById('silentMode');
        
        if (this.isSilentMode) {
            btn.classList.add('active');
            btn.querySelector('.btn-icon').textContent = '🔕';
            this.log('INFO', 'Silent mode enabled');
        } else {
            btn.classList.remove('active');
            btn.querySelector('.btn-icon').textContent = '🔇';
            this.log('INFO', 'Silent mode disabled');
        }
    }
    
    exportData() {
        const exportData = {
            timestamp: new Date().toISOString(),
            session: {
                startTime: new Date(this.startTime).toISOString(),
                demoStartTime: new Date(this.demoStartTime).toISOString(),
                duration: Date.now() - this.startTime
            },
            metrics: this.metrics,
            alerts: this.alerts,
            eventLog: this.eventLog
        };
        
        const blob = new Blob([JSON.stringify(exportData, null, 2)], { 
            type: 'application/json' 
        });
        
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `mini-arc-demo-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        
        this.log('INFO', 'Session data exported');
    }
    
    exportLog() {
        const logText = this.eventLog.map(entry => 
            `${entry.time.toISOString()} [${entry.level}] ${entry.message}`
        ).join('\n');
        
        const blob = new Blob([logText], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `mini-arc-demo-log-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        
        this.log('INFO', 'Event log exported');
    }
    
    clearLog() {
        this.eventLog = [];
        document.getElementById('eventLog').innerHTML = '';
        this.log('INFO', 'Event log cleared');
    }
    
    emergencyStop() {
        this.showAlert('CRITICAL', 'EMERGENCY STOP INITIATED - Failover triggered');
        this.log('CRITICAL', 'Emergency stop button pressed - initiating failover procedures');
        
        // In a real implementation, this would trigger actual failover
        // For now, we'll simulate the process
        setTimeout(() => {
            this.log('INFO', 'Failover procedures initiated');
            this.log('INFO', 'Switching to backup system...');
        }, 1000);
        
        setTimeout(() => {
            this.log('INFO', 'Backup system online');
            this.showAlert('WARNING', 'System running on backup - primary system offline');
        }, 3000);
    }
    
    toggleHelp() {
        const helpEl = document.getElementById('shortcutsHelp');
        helpEl.style.display = helpEl.style.display === 'none' ? 'flex' : 'none';
    }
    
    hideHelp() {
        document.getElementById('shortcutsHelp').style.display = 'none';
    }
    
    updateTrends() {
        const timeRange = document.getElementById('trendTimeRange').value;
        this.updateTrendsChart(timeRange);
    }
    
    formatDuration(ms) {
        const seconds = Math.floor(ms / 1000) % 60;
        const minutes = Math.floor(ms / (1000 * 60)) % 60;
        const hours = Math.floor(ms / (1000 * 60 * 60));
        
        return `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
    }
    
    handleBeforeUnload(event) {
        if (this.activeAlerts.size > 0) {
            event.preventDefault();
            event.returnValue = 'There are active alerts. Are you sure you want to close the monitoring panel?';
        }
    }
}

// Initialize the backstage panel when the page loads
document.addEventListener('DOMContentLoaded', () => {
    window.backstagePanel = new BackstagePanel();
});

// Expose panel for external integration
window.BackstagePanel = BackstagePanel;