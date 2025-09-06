/**
 * Mini-ARC Demo - Monitoring API Server
 * Backend API for collecting and serving real-time system metrics
 */

const http = require('http');
const url = require('url');
const { performance } = require('perf_hooks');
const os = require('os');
const fs = require('fs').promises;
const path = require('path');

class MonitoringAPI {
    constructor(port = 8080) {
        this.port = port;
        this.server = null;
        this.isRunning = false;
        
        // Data storage
        this.metrics = {
            dominance: {
                value: 0,
                pageSize: 1,
                alertCount: 0,
                lastAlert: null,
                history: []
            },
            performance: {
                forcedExpandRate: 0,
                p95Latency: 0,
                avgLatency: 0,
                requests: [],
                history: []
            },
            memory: {
                pressure: 0,
                usage: 0,
                total: 0,
                p50: 0,
                p95: 0,
                p99: 0,
                distribution: [],
                history: []
            },
            system: {
                cpu: 0,
                memory: 0,
                disk: 0,
                network: 'stable',
                uptime: 0,
                loadAvg: []
            }
        };
        
        // Performance tracking
        this.requestTimes = [];
        this.startTime = Date.now();
        
        // Data collection intervals
        this.collectors = [];
        
        this.init();
    }
    
    init() {
        this.setupMetricsCollection();
        this.createServer();
    }
    
    setupMetricsCollection() {
        // System metrics collection (every 2 seconds)
        const systemCollector = setInterval(() => {
            this.collectSystemMetrics();
        }, 2000);
        this.collectors.push(systemCollector);
        
        // Performance metrics collection (every 1 second)
        const perfCollector = setInterval(() => {
            this.collectPerformanceMetrics();
        }, 1000);
        this.collectors.push(perfCollector);
        
        // Memory analysis (every 5 seconds)
        const memoryCollector = setInterval(() => {
            this.collectMemoryMetrics();
        }, 5000);
        this.collectors.push(memoryCollector);
        
        // Dominance counter simulation (every 10 seconds)
        const dominanceCollector = setInterval(() => {
            this.updateDominanceCounter();
        }, 10000);
        this.collectors.push(dominanceCollector);
    }
    
    collectSystemMetrics() {
        const memUsage = process.memoryUsage();
        const systemMem = os.totalmem();
        const freeMem = os.freemem();
        const loadAvg = os.loadavg();
        
        this.metrics.system = {
            cpu: this.calculateCPUUsage(),
            memory: ((systemMem - freeMem) / systemMem) * 100,
            disk: this.estimateDiskUsage(),
            network: this.getNetworkStatus(),
            uptime: process.uptime(),
            loadAvg: loadAvg,
            processMemory: {
                rss: memUsage.rss,
                heapTotal: memUsage.heapTotal,
                heapUsed: memUsage.heapUsed,
                external: memUsage.external
            }
        };
        
        // Update memory pressure based on system metrics
        this.metrics.memory.pressure = Math.max(
            this.metrics.system.memory,
            (memUsage.heapUsed / memUsage.heapTotal) * 100
        );
        
        this.metrics.memory.usage = memUsage.heapUsed;
        this.metrics.memory.total = memUsage.heapTotal;
    }
    
    collectPerformanceMetrics() {
        // Calculate request statistics
        const now = Date.now();
        const recentRequests = this.requestTimes.filter(t => now - t.timestamp < 60000); // Last minute
        
        if (recentRequests.length > 0) {
            const latencies = recentRequests.map(r => r.duration);
            latencies.sort((a, b) => a - b);
            
            this.metrics.performance.avgLatency = latencies.reduce((a, b) => a + b, 0) / latencies.length;
            this.metrics.performance.p95Latency = latencies[Math.floor(latencies.length * 0.95)] || 0;
            
            // Simulate forced-expand rate based on latency
            this.metrics.performance.forcedExpandRate = Math.min(100, 
                Math.max(0, (this.metrics.performance.p95Latency - 50) / 10));
        }
        
        // Add to history
        this.metrics.performance.history.push({
            time: new Date(),
            forcedExpandRate: this.metrics.performance.forcedExpandRate,
            p95Latency: this.metrics.performance.p95Latency,
            avgLatency: this.metrics.performance.avgLatency
        });
        
        // Keep only last 100 data points
        if (this.metrics.performance.history.length > 100) {
            this.metrics.performance.history.shift();
        }
        
        // Clean old request times
        this.requestTimes = recentRequests;
    }
    
    collectMemoryMetrics() {
        const memUsage = process.memoryUsage();
        
        // Calculate memory distribution percentiles
        this.calculateMemoryDistribution();
        
        // Add to history
        this.metrics.memory.history.push({
            time: new Date(),
            pressure: this.metrics.memory.pressure,
            usage: this.metrics.memory.usage,
            p50: this.metrics.memory.p50,
            p95: this.metrics.memory.p95,
            p99: this.metrics.memory.p99
        });
        
        if (this.metrics.memory.history.length > 100) {
            this.metrics.memory.history.shift();
        }
    }
    
    calculateMemoryDistribution() {
        // Simulate memory pressure distribution
        const pressure = this.metrics.memory.pressure;
        const variance = 5; // Standard deviation
        
        // Generate simulated percentiles
        this.metrics.memory.p50 = Math.max(0, pressure + (Math.random() - 0.5) * variance * 2);
        this.metrics.memory.p95 = Math.max(this.metrics.memory.p50, 
            pressure + variance + Math.random() * variance);
        this.metrics.memory.p99 = Math.max(this.metrics.memory.p95, 
            pressure + variance * 2 + Math.random() * variance);
        
        // Generate distribution points
        this.metrics.memory.distribution = [];
        for (let i = 0; i <= 100; i += 5) {
            const prob = this.normalCDF(i, pressure, variance);
            this.metrics.memory.distribution.push({ value: i, probability: prob });
        }
    }
    
    updateDominanceCounter() {
        // Simulate dominance counter behavior
        // In reality, this would be read from the actual Mini-ARC system
        
        const previousValue = this.metrics.dominance.value;
        
        // Simulate rare dominance violations (1% chance)
        if (Math.random() < 0.01) {
            this.metrics.dominance.value = Math.floor(Math.random() * 3) + 1;
            
            if (previousValue === 0 && this.metrics.dominance.value > 0) {
                this.metrics.dominance.alertCount++;
                this.metrics.dominance.lastAlert = new Date();
                
                // Log critical event
                console.log(`CRITICAL: Dominance counter violation: ${this.metrics.dominance.value}`);
            }
        } else {
            // Most of the time, dominance should be 0
            this.metrics.dominance.value = 0;
        }
        
        // Add to history
        this.metrics.dominance.history.push({
            time: new Date(),
            value: this.metrics.dominance.value,
            pageSize: this.metrics.dominance.pageSize
        });
        
        if (this.metrics.dominance.history.length > 100) {
            this.metrics.dominance.history.shift();
        }
    }
    
    calculateCPUUsage() {
        // Simplified CPU usage calculation
        const loadAvg = os.loadavg()[0];
        const cpuCount = os.cpus().length;
        
        return Math.min(100, (loadAvg / cpuCount) * 100);
    }
    
    estimateDiskUsage() {
        // Placeholder for disk I/O monitoring
        // In a real implementation, this would monitor actual disk metrics
        const cpuLoad = this.metrics.system.cpu || 0;
        
        if (cpuLoad > 80) return 'High';
        if (cpuLoad > 50) return 'Medium';
        return 'Low';
    }
    
    getNetworkStatus() {
        // Placeholder for network monitoring
        // In a real implementation, this would monitor network interfaces
        const memoryPressure = this.metrics.memory.pressure || 0;
        
        return memoryPressure > 70 ? 'Unstable' : 'Stable';
    }
    
    normalCDF(x, mean, stdDev) {
        // Approximation of normal cumulative distribution function
        const z = (x - mean) / stdDev;
        const t = 1 / (1 + 0.2316419 * Math.abs(z));
        const d = 0.3989423 * Math.exp(-z * z / 2);
        let prob = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
        
        if (z > 0) prob = 1 - prob;
        return Math.max(0, Math.min(1, prob));
    }
    
    createServer() {
        this.server = http.createServer((req, res) => {
            const startTime = performance.now();
            
            // Enable CORS
            res.setHeader('Access-Control-Allow-Origin', '*');
            res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
            res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
            
            if (req.method === 'OPTIONS') {
                res.writeHead(200);
                res.end();
                return;
            }
            
            const parsedUrl = url.parse(req.url, true);
            const pathname = parsedUrl.pathname;
            
            this.handleRequest(req, res, pathname, parsedUrl.query)
                .finally(() => {
                    const duration = performance.now() - startTime;
                    this.requestTimes.push({
                        timestamp: Date.now(),
                        duration: duration
                    });
                });
        });
        
        this.server.on('error', (error) => {
            console.error('Monitoring API server error:', error);
        });
    }
    
    async handleRequest(req, res, pathname, query) {
        try {
            switch (pathname) {
                case '/api/metrics':
                    await this.handleMetricsRequest(res, query);
                    break;
                    
                case '/api/dominance':
                    await this.handleDominanceRequest(res, query);
                    break;
                    
                case '/api/performance':
                    await this.handlePerformanceRequest(res, query);
                    break;
                    
                case '/api/memory':
                    await this.handleMemoryRequest(res, query);
                    break;
                    
                case '/api/system':
                    await this.handleSystemRequest(res, query);
                    break;
                    
                case '/api/alerts':
                    await this.handleAlertsRequest(res, query);
                    break;
                    
                case '/api/export':
                    await this.handleExportRequest(res, query);
                    break;
                    
                case '/api/health':
                    await this.handleHealthRequest(res);
                    break;
                    
                default:
                    this.send404(res);
            }
        } catch (error) {
            console.error('Request handling error:', error);
            this.send500(res, error.message);
        }
    }
    
    async handleMetricsRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            uptime: Date.now() - this.startTime,
            metrics: this.metrics
        };
        
        this.sendJSON(res, response);
    }
    
    async handleDominanceRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            dominance: this.metrics.dominance
        };
        
        this.sendJSON(res, response);
    }
    
    async handlePerformanceRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            performance: this.metrics.performance
        };
        
        this.sendJSON(res, response);
    }
    
    async handleMemoryRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            memory: this.metrics.memory
        };
        
        this.sendJSON(res, response);
    }
    
    async handleSystemRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            system: this.metrics.system
        };
        
        this.sendJSON(res, response);
    }
    
    async handleAlertsRequest(res, query) {
        // Generate current alerts based on metrics
        const alerts = [];
        
        if (this.metrics.dominance.value > 0) {
            alerts.push({
                level: 'CRITICAL',
                type: 'dominance',
                message: `Dominance counter violation: ${this.metrics.dominance.value}`,
                timestamp: new Date().toISOString()
            });
        }
        
        if (this.metrics.performance.p95Latency > 200 && this.metrics.performance.forcedExpandRate > 50) {
            alerts.push({
                level: 'WARNING',
                type: 'performance',
                message: `High latency with forced expansion: ${this.metrics.performance.p95Latency}ms, ${this.metrics.performance.forcedExpandRate}%`,
                timestamp: new Date().toISOString()
            });
        }
        
        if (this.metrics.memory.pressure > 80) {
            alerts.push({
                level: 'HIGH',
                type: 'memory',
                message: `High memory pressure: ${this.metrics.memory.pressure.toFixed(1)}%`,
                timestamp: new Date().toISOString()
            });
        }
        
        if (this.metrics.system.cpu > 90) {
            alerts.push({
                level: 'HIGH',
                type: 'cpu',
                message: `Critical CPU usage: ${this.metrics.system.cpu.toFixed(1)}%`,
                timestamp: new Date().toISOString()
            });
        }
        
        const response = {
            timestamp: new Date().toISOString(),
            alerts: alerts
        };
        
        this.sendJSON(res, response);
    }
    
    async handleExportRequest(res, query) {
        const exportData = {
            metadata: {
                timestamp: new Date().toISOString(),
                uptime: Date.now() - this.startTime,
                version: '1.0.0',
                server: 'Mini-ARC Monitoring API'
            },
            metrics: this.metrics,
            systemInfo: {
                platform: os.platform(),
                arch: os.arch(),
                nodeVersion: process.version,
                cpus: os.cpus().length,
                totalMemory: os.totalmem(),
                hostname: os.hostname()
            }
        };
        
        res.setHeader('Content-Type', 'application/json');
        res.setHeader('Content-Disposition', 
            `attachment; filename="mini-arc-metrics-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.json"`);
        
        this.sendJSON(res, exportData);
    }
    
    async handleHealthRequest(res) {
        const health = {
            status: 'healthy',
            timestamp: new Date().toISOString(),
            uptime: Date.now() - this.startTime,
            version: '1.0.0',
            checks: {
                api: 'healthy',
                metrics: this.metrics.dominance.value === 0 ? 'healthy' : 'warning',
                memory: this.metrics.memory.pressure < 80 ? 'healthy' : 'warning',
                cpu: this.metrics.system.cpu < 90 ? 'healthy' : 'warning'
            }
        };
        
        // Overall health status
        const hasWarnings = Object.values(health.checks).some(status => status === 'warning');
        health.status = hasWarnings ? 'warning' : 'healthy';
        
        this.sendJSON(res, health);
    }
    
    sendJSON(res, data) {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(data, null, 2));
    }
    
    send404(res) {
        res.writeHead(404, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Endpoint not found' }));
    }
    
    send500(res, message) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Internal server error', message }));
    }
    
    start() {
        return new Promise((resolve, reject) => {
            this.server.listen(this.port, (error) => {
                if (error) {
                    reject(error);
                } else {
                    this.isRunning = true;
                    console.log(`Mini-ARC Monitoring API running on port ${this.port}`);
                    console.log('Available endpoints:');
                    console.log('  GET /api/metrics     - All metrics');
                    console.log('  GET /api/dominance   - Dominance counter');
                    console.log('  GET /api/performance - Performance metrics');
                    console.log('  GET /api/memory      - Memory metrics');
                    console.log('  GET /api/system      - System metrics');
                    console.log('  GET /api/alerts      - Current alerts');
                    console.log('  GET /api/export      - Export all data');
                    console.log('  GET /api/health      - Health check');
                    resolve();
                }
            });
        });
    }
    
    stop() {
        return new Promise((resolve) => {
            // Clear all collectors
            this.collectors.forEach(collector => clearInterval(collector));
            this.collectors = [];
            
            if (this.server && this.isRunning) {
                this.server.close(() => {
                    this.isRunning = false;
                    console.log('Monitoring API server stopped');
                    resolve();
                });
            } else {
                resolve();
            }
        });
    }
    
    // Utility method to inject real dominance counter data
    updateDominanceValue(value, pageSize = 1) {
        const previousValue = this.metrics.dominance.value;
        this.metrics.dominance.value = value;
        this.metrics.dominance.pageSize = pageSize;
        
        if (previousValue === 0 && value > 0) {
            this.metrics.dominance.alertCount++;
            this.metrics.dominance.lastAlert = new Date();
            console.log(`CRITICAL: Real dominance counter violation: ${value}`);
        }
    }
    
    // Utility method to inject real performance data
    updatePerformanceMetrics(forcedExpandRate, latencies) {
        this.metrics.performance.forcedExpandRate = forcedExpandRate;
        
        if (latencies && latencies.length > 0) {
            const sorted = [...latencies].sort((a, b) => a - b);
            this.metrics.performance.avgLatency = latencies.reduce((a, b) => a + b, 0) / latencies.length;
            this.metrics.performance.p95Latency = sorted[Math.floor(sorted.length * 0.95)] || 0;
        }
    }
}

// CLI interface
if (require.main === module) {
    const port = process.env.MONITORING_PORT || 8080;
    const api = new MonitoringAPI(port);
    
    api.start().catch(error => {
        console.error('Failed to start monitoring API:', error);
        process.exit(1);
    });
    
    // Graceful shutdown
    process.on('SIGINT', async () => {
        console.log('\nShutting down monitoring API...');
        await api.stop();
        process.exit(0);
    });
    
    process.on('SIGTERM', async () => {
        console.log('\nShutting down monitoring API...');
        await api.stop();
        process.exit(0);
    });
}

module.exports = MonitoringAPI;