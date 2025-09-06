/**
 * Mini-ARC Demo - Metrics Collector
 * System metrics collection and processing for real-time monitoring
 */

const os = require('os');
const fs = require('fs').promises;
const path = require('path');
const { exec } = require('child_process');
const { promisify } = require('util');

const execAsync = promisify(exec);

class MetricsCollector {
    constructor(options = {}) {
        this.options = {
            collectInterval: options.collectInterval || 2000, // 2 seconds
            historyLength: options.historyLength || 300, // 5 minutes at 1s intervals
            enableSystemMetrics: options.enableSystemMetrics !== false,
            enableProcessMetrics: options.enableProcessMetrics !== false,
            enableDiskMetrics: options.enableDiskMetrics !== false,
            enableNetworkMetrics: options.enableNetworkMetrics !== false,
            ...options
        };
        
        this.metrics = {
            dominance: {
                value: 0,
                pageSize: 1,
                violations: [],
                lastCheck: null
            },
            performance: {
                requestLatencies: [],
                forcedExpandRate: 0,
                throughput: 0,
                errorRate: 0
            },
            memory: {
                system: {
                    total: 0,
                    free: 0,
                    used: 0,
                    percentage: 0
                },
                process: {
                    heapUsed: 0,
                    heapTotal: 0,
                    external: 0,
                    rss: 0
                },
                pressure: {
                    current: 0,
                    p50: 0,
                    p95: 0,
                    p99: 0,
                    distribution: []
                }
            },
            cpu: {
                usage: 0,
                loadAverage: [],
                cores: os.cpus().length,
                processes: 0
            },
            disk: {
                usage: {},
                ioStats: {
                    readOps: 0,
                    writeOps: 0,
                    readBytes: 0,
                    writeBytes: 0
                }
            },
            network: {
                interfaces: {},
                totalBytesIn: 0,
                totalBytesOut: 0,
                packetsIn: 0,
                packetsOut: 0,
                status: 'stable'
            },
            system: {
                uptime: 0,
                platform: os.platform(),
                arch: os.arch(),
                nodeVersion: process.version,
                hostname: os.hostname()
            }
        };
        
        this.history = {
            memory: [],
            cpu: [],
            disk: [],
            network: [],
            dominance: [],
            performance: []
        };
        
        this.collectors = new Map();
        this.isCollecting = false;
        
        this.init();
    }
    
    init() {
        // Initialize system information
        this.metrics.system.uptime = os.uptime();
        this.metrics.cpu.cores = os.cpus().length;
        
        // Set up collectors
        if (this.options.enableSystemMetrics) {
            this.setupSystemCollectors();
        }
        
        if (this.options.enableProcessMetrics) {
            this.setupProcessCollectors();
        }
        
        if (this.options.enableDiskMetrics) {
            this.setupDiskCollectors();
        }
        
        if (this.options.enableNetworkMetrics) {
            this.setupNetworkCollectors();
        }
    }
    
    setupSystemCollectors() {
        // CPU usage collector
        this.collectors.set('cpu', () => this.collectCPUMetrics());
        
        // Memory collector
        this.collectors.set('memory', () => this.collectMemoryMetrics());
        
        // System uptime collector
        this.collectors.set('uptime', () => {
            this.metrics.system.uptime = os.uptime();
        });
    }
    
    setupProcessCollectors() {
        // Process memory collector
        this.collectors.set('processMemory', () => this.collectProcessMemory());
        
        // Process count collector (if available)
        if (os.platform() !== 'win32') {
            this.collectors.set('processes', () => this.collectProcessCount());
        }
    }
    
    setupDiskCollectors() {
        // Disk usage collector
        this.collectors.set('disk', () => this.collectDiskMetrics());
        
        // Disk I/O collector (Linux/macOS only)
        if (os.platform() === 'linux' || os.platform() === 'darwin') {
            this.collectors.set('diskIO', () => this.collectDiskIOMetrics());
        }
    }
    
    setupNetworkCollectors() {
        // Network interfaces collector
        this.collectors.set('network', () => this.collectNetworkMetrics());
    }
    
    async collectCPUMetrics() {
        try {
            // Get load average
            this.metrics.cpu.loadAverage = os.loadavg();
            
            // Calculate CPU usage percentage
            this.metrics.cpu.usage = this.calculateCPUUsage();
            
            // Add to history
            this.addToHistory('cpu', {
                timestamp: Date.now(),
                usage: this.metrics.cpu.usage,
                loadAverage: this.metrics.cpu.loadAverage
            });
            
        } catch (error) {
            console.error('Error collecting CPU metrics:', error);
        }
    }
    
    calculateCPUUsage() {
        // Simple CPU usage calculation based on load average
        const loadAvg = os.loadavg()[0]; // 1-minute load average
        const cpuCount = this.metrics.cpu.cores;
        
        // Convert load average to percentage (rough approximation)
        const usage = Math.min(100, (loadAvg / cpuCount) * 100);
        return Math.max(0, usage);
    }
    
    async collectMemoryMetrics() {
        try {
            // System memory
            const totalMem = os.totalmem();
            const freeMem = os.freemem();
            const usedMem = totalMem - freeMem;
            
            this.metrics.memory.system = {
                total: totalMem,
                free: freeMem,
                used: usedMem,
                percentage: (usedMem / totalMem) * 100
            };
            
            // Calculate memory pressure
            this.calculateMemoryPressure();
            
            // Add to history
            this.addToHistory('memory', {
                timestamp: Date.now(),
                system: { ...this.metrics.memory.system },
                pressure: { ...this.metrics.memory.pressure }
            });
            
        } catch (error) {
            console.error('Error collecting memory metrics:', error);
        }
    }
    
    calculateMemoryPressure() {
        const systemPressure = this.metrics.memory.system.percentage;
        const processMemory = this.metrics.memory.process;
        
        // Calculate process memory pressure if available
        let processPressure = 0;
        if (processMemory.heapTotal > 0) {
            processPressure = (processMemory.heapUsed / processMemory.heapTotal) * 100;
        }
        
        // Current pressure is the maximum of system and process pressure
        this.metrics.memory.pressure.current = Math.max(systemPressure, processPressure);
        
        // Update distribution percentiles (simplified simulation)
        this.updateMemoryDistribution();
    }
    
    updateMemoryDistribution() {
        const current = this.metrics.memory.pressure.current;
        const variance = 5; // Standard deviation
        
        // Generate percentiles based on current pressure
        this.metrics.memory.pressure.p50 = Math.max(0, current + (Math.random() - 0.5) * variance);
        this.metrics.memory.pressure.p95 = Math.max(this.metrics.memory.pressure.p50, 
            current + variance + Math.random() * variance);
        this.metrics.memory.pressure.p99 = Math.max(this.metrics.memory.pressure.p95, 
            current + variance * 2 + Math.random() * variance);
        
        // Generate distribution curve
        this.metrics.memory.pressure.distribution = [];
        for (let i = 0; i <= 100; i += 5) {
            const probability = this.normalCDF(i, current, variance);
            this.metrics.memory.pressure.distribution.push({
                value: i,
                probability: Math.max(0, Math.min(1, probability))
            });
        }
    }
    
    normalCDF(x, mean, stdDev) {
        // Approximation of normal cumulative distribution function
        const z = (x - mean) / (stdDev || 1);
        const t = 1 / (1 + 0.2316419 * Math.abs(z));
        const d = 0.3989423 * Math.exp(-z * z / 2);
        let prob = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
        
        if (z > 0) prob = 1 - prob;
        return prob;
    }
    
    async collectProcessMemory() {
        try {
            const memUsage = process.memoryUsage();
            
            this.metrics.memory.process = {
                heapUsed: memUsage.heapUsed,
                heapTotal: memUsage.heapTotal,
                external: memUsage.external,
                rss: memUsage.rss
            };
            
        } catch (error) {
            console.error('Error collecting process memory:', error);
        }
    }
    
    async collectProcessCount() {
        try {
            if (os.platform() === 'linux') {
                const { stdout } = await execAsync('ps aux | wc -l');
                this.metrics.cpu.processes = parseInt(stdout.trim()) - 1; // Subtract header line
            } else if (os.platform() === 'darwin') {
                const { stdout } = await execAsync('ps ax | wc -l');
                this.metrics.cpu.processes = parseInt(stdout.trim()) - 1;
            }
        } catch (error) {
            console.error('Error collecting process count:', error);
        }
    }
    
    async collectDiskMetrics() {
        try {
            const platform = os.platform();
            
            if (platform === 'linux') {
                await this.collectLinuxDiskUsage();
            } else if (platform === 'darwin') {
                await this.collectMacOSDiskUsage();
            } else if (platform === 'win32') {
                await this.collectWindowsDiskUsage();
            }
            
        } catch (error) {
            console.error('Error collecting disk metrics:', error);
        }
    }
    
    async collectLinuxDiskUsage() {
        try {
            const { stdout } = await execAsync('df -h --output=source,pcent,avail | tail -n +2');
            const lines = stdout.trim().split('\n');
            
            this.metrics.disk.usage = {};
            
            for (const line of lines) {
                const parts = line.trim().split(/\s+/);
                if (parts.length >= 3) {
                    const filesystem = parts[0];
                    const usage = parseInt(parts[1].replace('%', ''));
                    const available = parts[2];
                    
                    this.metrics.disk.usage[filesystem] = {
                        usage: usage,
                        available: available
                    };
                }
            }
        } catch (error) {
            console.error('Error collecting Linux disk usage:', error);
        }
    }
    
    async collectMacOSDiskUsage() {
        try {
            const { stdout } = await execAsync('df -h | tail -n +2');
            const lines = stdout.trim().split('\n');
            
            this.metrics.disk.usage = {};
            
            for (const line of lines) {
                const parts = line.trim().split(/\s+/);
                if (parts.length >= 5) {
                    const filesystem = parts[0];
                    const usage = parseInt(parts[4].replace('%', ''));
                    const available = parts[3];
                    
                    this.metrics.disk.usage[filesystem] = {
                        usage: usage,
                        available: available
                    };
                }
            }
        } catch (error) {
            console.error('Error collecting macOS disk usage:', error);
        }
    }
    
    async collectWindowsDiskUsage() {
        try {
            // Windows implementation would use wmic or PowerShell
            console.log('Windows disk usage collection not implemented yet');
        } catch (error) {
            console.error('Error collecting Windows disk usage:', error);
        }
    }
    
    async collectDiskIOMetrics() {
        try {
            if (os.platform() === 'linux') {
                await this.collectLinuxDiskIO();
            } else if (os.platform() === 'darwin') {
                await this.collectMacOSDiskIO();
            }
        } catch (error) {
            console.error('Error collecting disk I/O metrics:', error);
        }
    }
    
    async collectLinuxDiskIO() {
        try {
            const { stdout } = await execAsync('cat /proc/diskstats | head -1');
            // Parse Linux diskstats - implementation would depend on specific needs
            // For now, we'll simulate some basic I/O metrics
            this.simulateDiskIOMetrics();
        } catch (error) {
            console.error('Error collecting Linux disk I/O:', error);
            this.simulateDiskIOMetrics();
        }
    }
    
    async collectMacOSDiskIO() {
        try {
            // macOS iostat implementation
            const { stdout } = await execAsync('iostat -d 1 1 | tail -1');
            // Parse iostat output - simplified implementation
            this.simulateDiskIOMetrics();
        } catch (error) {
            console.error('Error collecting macOS disk I/O:', error);
            this.simulateDiskIOMetrics();
        }
    }
    
    simulateDiskIOMetrics() {
        // Simulate disk I/O based on CPU and memory usage
        const cpuUsage = this.metrics.cpu.usage || 0;
        const memUsage = this.metrics.memory.system.percentage || 0;
        
        const ioFactor = (cpuUsage + memUsage) / 200; // Normalize to 0-1
        
        this.metrics.disk.ioStats = {
            readOps: Math.floor(ioFactor * 100 + Math.random() * 50),
            writeOps: Math.floor(ioFactor * 80 + Math.random() * 40),
            readBytes: Math.floor(ioFactor * 1024 * 1024 + Math.random() * 512 * 1024),
            writeBytes: Math.floor(ioFactor * 512 * 1024 + Math.random() * 256 * 1024)
        };
    }
    
    async collectNetworkMetrics() {
        try {
            const interfaces = os.networkInterfaces();
            this.metrics.network.interfaces = {};
            
            let totalBytesIn = 0;
            let totalBytesOut = 0;
            
            for (const [name, addrs] of Object.entries(interfaces)) {
                if (addrs) {
                    const interfaceInfo = addrs.find(addr => addr.family === 'IPv4' && !addr.internal);
                    if (interfaceInfo) {
                        // For now, simulate network metrics
                        const bytesIn = Math.floor(Math.random() * 1024 * 1024);
                        const bytesOut = Math.floor(Math.random() * 512 * 1024);
                        
                        this.metrics.network.interfaces[name] = {
                            address: interfaceInfo.address,
                            netmask: interfaceInfo.netmask,
                            bytesIn: bytesIn,
                            bytesOut: bytesOut
                        };
                        
                        totalBytesIn += bytesIn;
                        totalBytesOut += bytesOut;
                    }
                }
            }
            
            this.metrics.network.totalBytesIn = totalBytesIn;
            this.metrics.network.totalBytesOut = totalBytesOut;
            
            // Determine network status based on system load
            const systemLoad = (this.metrics.cpu.usage + this.metrics.memory.system.percentage) / 2;
            this.metrics.network.status = systemLoad > 70 ? 'unstable' : 'stable';
            
            // Add to history
            this.addToHistory('network', {
                timestamp: Date.now(),
                totalBytesIn: totalBytesIn,
                totalBytesOut: totalBytesOut,
                status: this.metrics.network.status
            });
            
        } catch (error) {
            console.error('Error collecting network metrics:', error);
        }
    }
    
    // Dominance counter collection (simulation for demo)
    collectDominanceMetrics() {
        // In a real implementation, this would read from the actual Mini-ARC system
        const now = Date.now();
        
        // Simulate rare dominance counter violations
        if (Math.random() < 0.01) { // 1% chance
            const violation = {
                timestamp: now,
                value: Math.floor(Math.random() * 3) + 1,
                pageSize: this.metrics.dominance.pageSize,
                duration: Math.floor(Math.random() * 5000) + 1000 // 1-6 seconds
            };
            
            this.metrics.dominance.violations.push(violation);
            this.metrics.dominance.value = violation.value;
            
            console.log(`DOMINANCE VIOLATION: ${violation.value} (page size: ${violation.pageSize})`);
        } else {
            this.metrics.dominance.value = 0;
        }
        
        this.metrics.dominance.lastCheck = now;
        
        // Add to history
        this.addToHistory('dominance', {
            timestamp: now,
            value: this.metrics.dominance.value,
            pageSize: this.metrics.dominance.pageSize
        });
        
        // Keep only recent violations (last hour)
        const oneHourAgo = now - (60 * 60 * 1000);
        this.metrics.dominance.violations = this.metrics.dominance.violations
            .filter(v => v.timestamp > oneHourAgo);
    }
    
    // Performance metrics collection
    collectPerformanceMetrics() {
        // Calculate metrics from request latencies
        const latencies = this.metrics.performance.requestLatencies;
        
        if (latencies.length > 0) {
            // Calculate forced-expand rate based on latency distribution
            const highLatencyRequests = latencies.filter(l => l > 200).length;
            this.metrics.performance.forcedExpandRate = 
                (highLatencyRequests / latencies.length) * 100;
            
            // Calculate throughput (requests per second)
            const now = Date.now();
            const recentRequests = latencies.filter(l => (now - l.timestamp) < 1000);
            this.metrics.performance.throughput = recentRequests.length;
        }
        
        // Add to history
        this.addToHistory('performance', {
            timestamp: Date.now(),
            forcedExpandRate: this.metrics.performance.forcedExpandRate,
            throughput: this.metrics.performance.throughput,
            latencies: [...this.metrics.performance.requestLatencies].slice(-10) // Last 10 requests
        });
    }
    
    addToHistory(type, data) {
        if (!this.history[type]) {
            this.history[type] = [];
        }
        
        this.history[type].push(data);
        
        // Keep only recent history
        if (this.history[type].length > this.options.historyLength) {
            this.history[type].shift();
        }
    }
    
    // Public API methods
    start() {
        if (this.isCollecting) {
            return;
        }
        
        this.isCollecting = true;
        console.log('Starting metrics collection...');
        
        // Start collection interval
        this.collectionInterval = setInterval(async () => {
            await this.collectAllMetrics();
        }, this.options.collectInterval);
        
        // Collect dominance and performance metrics more frequently
        this.dominanceInterval = setInterval(() => {
            this.collectDominanceMetrics();
        }, 1000); // Every second
        
        this.performanceInterval = setInterval(() => {
            this.collectPerformanceMetrics();
        }, 1000); // Every second
        
        console.log(`Metrics collection started (interval: ${this.options.collectInterval}ms)`);
    }
    
    stop() {
        if (!this.isCollecting) {
            return;
        }
        
        console.log('Stopping metrics collection...');
        
        if (this.collectionInterval) {
            clearInterval(this.collectionInterval);
            this.collectionInterval = null;
        }
        
        if (this.dominanceInterval) {
            clearInterval(this.dominanceInterval);
            this.dominanceInterval = null;
        }
        
        if (this.performanceInterval) {
            clearInterval(this.performanceInterval);
            this.performanceInterval = null;
        }
        
        this.isCollecting = false;
        console.log('Metrics collection stopped');
    }
    
    async collectAllMetrics() {
        const promises = [];
        
        for (const [name, collector] of this.collectors) {
            promises.push(
                collector().catch(error => {
                    console.error(`Error in ${name} collector:`, error);
                })
            );
        }
        
        await Promise.all(promises);
    }
    
    getMetrics() {
        return {
            timestamp: new Date().toISOString(),
            ...this.metrics
        };
    }
    
    getHistory(type, limit) {
        if (type && this.history[type]) {
            const history = this.history[type];
            return limit ? history.slice(-limit) : history;
        }
        
        return this.history;
    }
    
    // Method to inject request latency data
    addRequestLatency(latency, timestamp = Date.now()) {
        this.metrics.performance.requestLatencies.push({
            latency,
            timestamp
        });
        
        // Keep only recent latencies (last 5 minutes)
        const fiveMinutesAgo = timestamp - (5 * 60 * 1000);
        this.metrics.performance.requestLatencies = 
            this.metrics.performance.requestLatencies.filter(l => l.timestamp > fiveMinutesAgo);
    }
    
    // Method to manually set dominance counter value
    setDominanceValue(value, pageSize = 1) {
        const previousValue = this.metrics.dominance.value;
        this.metrics.dominance.value = value;
        this.metrics.dominance.pageSize = pageSize;
        
        if (previousValue === 0 && value > 0) {
            const violation = {
                timestamp: Date.now(),
                value: value,
                pageSize: pageSize,
                source: 'manual'
            };
            
            this.metrics.dominance.violations.push(violation);
            console.log(`MANUAL DOMINANCE SET: ${value} (page size: ${pageSize})`);
        }
    }
    
    // Method to export all collected data
    exportData() {
        return {
            metadata: {
                timestamp: new Date().toISOString(),
                collectionStarted: this.isCollecting,
                options: this.options
            },
            metrics: this.getMetrics(),
            history: this.getHistory()
        };
    }
}

module.exports = MetricsCollector;