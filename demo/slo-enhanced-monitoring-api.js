/**
 * Enhanced Mini-ARC Demo Monitoring API with SLO Integration
 * Extends existing monitoring with comprehensive SLO, auto-degradation, and failover capabilities
 */

const http = require('http');
const url = require('url');
const { performance } = require('perf_hooks');
const os = require('os');
const fs = require('fs').promises;
const path = require('path');
const { spawn } = require('child_process');

class SLOEnhancedMonitoringAPI {
    constructor(port = 8080) {
        this.port = port;
        this.server = null;
        this.isRunning = false;
        this.pythonProcess = null;  // Python SLO system process
        
        // Enhanced metrics with SLO integration
        this.metrics = {
            // Legacy dominance metrics (enhanced)
            dominance: {
                value: 0,
                pageSize: 1,
                alertCount: 0,
                lastAlert: null,
                history: [],
                slo_context: {
                    tier: 'optimal',
                    error_budget: 100.0,
                    performance_stable: true
                }
            },
            
            // Enhanced performance metrics
            performance: {
                // Legacy fields
                forcedExpandRate: 0,
                p95Latency: 0,
                avgLatency: 0,
                requests: [],
                history: [],
                // SLO enhancements
                slo_tier: 'optimal',
                degradation_step: 'none',
                beam_width: 5,
                max_iterations: 10,
                extractive_only: false,
                auto_degradation_active: false,
                median_latency_ms: 0,
                p99_latency_ms: 0
            },
            
            // Memory metrics (preserved)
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
            
            // System metrics (preserved)
            system: {
                cpu: 0,
                memory: 0,
                disk: 0,
                network: 'stable',
                uptime: 0,
                loadAvg: []
            },
            
            // New SLO-specific metrics
            slo: {
                current_tier: 'optimal',
                violations_count: 0,
                time_since_last_violation: null,
                error_budget_remaining: 100.0,
                consecutive_violations: {},
                tier_changes: 0,
                uptime_percentage: 100.0
            },
            
            // Auto-degradation metrics
            degradation: {
                current_step: 'none',
                time_in_current_step: 0,
                total_degradations: 0,
                total_recoveries: 0,
                degradation_percentage: 0,
                configuration: {
                    beam_width: 5,
                    max_iterations: 10,
                    timeout_ms: 30000,
                    extractive_only: false,
                    enabled_features: ['search', 'beam_search', 'hypothesis_generation']
                }
            },
            
            // Failover metrics
            failover: {
                is_active: false,
                current_trace_id: null,
                time_in_failover: 0,
                total_failovers: 0,
                success_rate: 100.0,
                failover_percentage: 0,
                available_traces: 0,
                trace_quality: 0
            },
            
            // Enhanced alerts
            alerts: [],
            alert_counts: {
                critical: 0,
                warning: 0,
                info: 0
            }
        };
        
        // Performance tracking
        this.requestTimes = [];
        this.startTime = Date.now();
        
        // SLO system integration
        this.sloSystemEnabled = false;
        this.lastSLOUpdate = 0;
        
        // Data collection intervals
        this.collectors = [];
        
        this.init();
    }
    
    async init() {
        this.setupMetricsCollection();
        this.createServer();
        await this.initializeSLOSystem();
    }
    
    async initializeSLOSystem() {
        /**
         * Initialize Python SLO monitoring system
         * In production, this would start the actual SLO monitoring components
         */
        try {
            // Check if Python SLO system is available
            const sloScript = path.join(__dirname, '..', 'src', 'arc', 'performance', 'demo_monitor.py');
            
            if (await this.fileExists(sloScript)) {
                // Start Python SLO monitoring process
                this.pythonProcess = spawn('python', [sloScript, '--api-port', this.port.toString()], {
                    stdio: ['pipe', 'pipe', 'pipe']
                });
                
                this.pythonProcess.stdout.on('data', (data) => {
                    try {
                        const sloData = JSON.parse(data.toString());
                        this.updateSLOMetrics(sloData);
                    } catch (e) {
                        // Handle non-JSON output (logs, etc.)
                        console.log('SLO System:', data.toString().trim());
                    }
                });
                
                this.pythonProcess.stderr.on('data', (data) => {
                    console.error('SLO System Error:', data.toString());
                });
                
                this.pythonProcess.on('close', (code) => {
                    console.log(`SLO system process exited with code ${code}`);
                    this.sloSystemEnabled = false;
                });
                
                this.sloSystemEnabled = true;
                console.log('SLO monitoring system initialized');
            } else {
                console.log('SLO system not available - using simulation mode');
                this.setupSLOSimulation();
            }
        } catch (error) {
            console.error('Failed to initialize SLO system:', error);
            this.setupSLOSimulation();
        }
    }
    
    async fileExists(filePath) {
        try {
            await fs.access(filePath);
            return true;
        } catch {
            return false;
        }
    }
    
    setupSLOSimulation() {
        /**
         * Setup simulation of SLO metrics for demo purposes
         */
        const sloSimulator = setInterval(() => {
            this.simulateSLOMetrics();
        }, 5000);  // Update every 5 seconds
        
        this.collectors.push(sloSimulator);
        console.log('SLO simulation mode enabled');
    }
    
    simulateSLOMetrics() {
        /**
         * Simulate realistic SLO metrics for demonstration
         */
        const now = Date.now();
        
        // Simulate performance tiers based on system load
        const currentCPU = this.metrics.system.cpu;
        const currentMemory = this.metrics.memory.pressure;
        
        let simulatedTier = 'optimal';
        let degradationStep = 'none';
        let beamWidth = 5;
        let maxIterations = 10;
        
        if (currentCPU > 80 || currentMemory > 80) {
            simulatedTier = 'critical';
            degradationStep = 'emergency_failover';
            beamWidth = 1;
            maxIterations = 1;
        } else if (currentCPU > 60 || currentMemory > 60) {
            simulatedTier = 'acceptable';
            degradationStep = 'extractive_only';
            beamWidth = 2;
            maxIterations = 5;
        } else if (currentCPU > 40 || currentMemory > 40) {
            simulatedTier = 'good';
            degradationStep = 'reduce_beam_width';
            beamWidth = 3;
            maxIterations = 7;
        }
        
        // Update SLO metrics
        this.metrics.slo.current_tier = simulatedTier;
        this.metrics.slo.error_budget_remaining = Math.max(0, 100 - (currentCPU + currentMemory) / 2);
        
        // Update degradation metrics
        const previousStep = this.metrics.degradation.current_step;
        this.metrics.degradation.current_step = degradationStep;
        this.metrics.degradation.configuration.beam_width = beamWidth;
        this.metrics.degradation.configuration.max_iterations = maxIterations;
        this.metrics.degradation.configuration.extractive_only = degradationStep === 'extractive_only' || degradationStep === 'emergency_failover';
        
        // Track degradation changes
        if (previousStep !== degradationStep) {
            if (degradationStep !== 'none') {
                this.metrics.degradation.total_degradations++;
            } else {
                this.metrics.degradation.total_recoveries++;
            }
            this.metrics.slo.tier_changes++;
        }
        
        // Update performance metrics with SLO context
        this.metrics.performance.slo_tier = simulatedTier;
        this.metrics.performance.degradation_step = degradationStep;
        this.metrics.performance.beam_width = beamWidth;
        this.metrics.performance.max_iterations = maxIterations;
        this.metrics.performance.extractive_only = this.metrics.degradation.configuration.extractive_only;
        this.metrics.performance.auto_degradation_active = degradationStep !== 'none';
        
        // Simulate failover for critical situations
        const shouldFailover = simulatedTier === 'critical' && Math.random() < 0.3;
        if (shouldFailover && !this.metrics.failover.is_active) {
            this.metrics.failover.is_active = true;
            this.metrics.failover.current_trace_id = 'sim_trace_' + Math.floor(Math.random() * 1000);
            this.metrics.failover.total_failovers++;
            
            this.addAlert('critical', 'failover', 'Emergency failover activated due to performance degradation');
        } else if (!shouldFailover && this.metrics.failover.is_active) {
            this.metrics.failover.is_active = false;
            this.metrics.failover.current_trace_id = null;
            
            this.addAlert('info', 'recovery', 'Recovered from failover - back to live demonstration');
        }
        
        // Simulate SLO violations
        if (this.metrics.performance.p95Latency > 3000) {  // 3s threshold
            this.metrics.slo.violations_count++;
            this.metrics.dominance.value = 1;  // Use dominance counter for SLO violations
            this.metrics.dominance.alertCount++;
            
            this.addAlert('warning', 'slo_violation', 
                `SLO violation: p95 latency ${this.metrics.performance.p95Latency}ms > 3000ms`);
        } else {
            this.metrics.dominance.value = 0;
        }
        
        // Update dominance with SLO context
        this.metrics.dominance.slo_context = {
            tier: simulatedTier,
            error_budget: this.metrics.slo.error_budget_remaining,
            performance_stable: simulatedTier === 'optimal' || simulatedTier === 'good'
        };
    }
    
    updateSLOMetrics(sloData) {
        /**
         * Update metrics from real SLO system
         */
        if (sloData.metrics) {
            const metrics = sloData.metrics;
            
            // Update SLO metrics
            if (metrics.slo_tier) this.metrics.slo.current_tier = metrics.slo_tier;
            if (metrics.slo_violations_count !== undefined) this.metrics.slo.violations_count = metrics.slo_violations_count;
            if (metrics.error_budget_remaining !== undefined) this.metrics.slo.error_budget_remaining = metrics.error_budget_remaining;
            
            // Update performance metrics
            if (metrics.median_latency_ms !== undefined) {
                this.metrics.performance.avgLatency = metrics.median_latency_ms;
                this.metrics.performance.median_latency_ms = metrics.median_latency_ms;
            }
            if (metrics.p95_latency_ms !== undefined) {
                this.metrics.performance.p95Latency = metrics.p95_latency_ms;
            }
            if (metrics.p99_latency_ms !== undefined) {
                this.metrics.performance.p99_latency_ms = metrics.p99_latency_ms;
            }
            
            // Update degradation metrics
            if (metrics.degradation_step) {
                this.metrics.degradation.current_step = metrics.degradation_step;
                this.metrics.performance.degradation_step = metrics.degradation_step;
                this.metrics.performance.auto_degradation_active = metrics.degradation_step !== 'none';
            }
            
            if (metrics.beam_width !== undefined) {
                this.metrics.degradation.configuration.beam_width = metrics.beam_width;
                this.metrics.performance.beam_width = metrics.beam_width;
            }
            
            // Update failover metrics
            if (metrics.is_failed_over !== undefined) {
                this.metrics.failover.is_active = metrics.is_failed_over;
            }
            if (metrics.current_trace_id) {
                this.metrics.failover.current_trace_id = metrics.current_trace_id;
            }
            
            // Update dominance with SLO context
            this.metrics.dominance.value = metrics.slo_violations_count > 0 ? 1 : 0;
            this.metrics.dominance.slo_context = {
                tier: metrics.slo_tier || 'optimal',
                error_budget: metrics.error_budget_remaining || 100.0,
                performance_stable: metrics.performance_stable !== false
            };
        }
        
        if (sloData.alerts) {
            // Process new alerts
            sloData.alerts.forEach(alert => {
                this.addAlert(alert.level, alert.type, alert.message, alert.context);
            });
        }
        
        this.lastSLOUpdate = Date.now();
    }
    
    addAlert(level, type, message, context = {}) {
        /**
         * Add alert to the system
         */
        const alert = {
            level: level.toUpperCase(),
            type: type,
            message: message,
            timestamp: new Date().toISOString(),
            context: context,
            auto_handled: context.auto_handled || false
        };
        
        this.metrics.alerts.unshift(alert);
        
        // Keep only last 50 alerts
        if (this.metrics.alerts.length > 50) {
            this.metrics.alerts = this.metrics.alerts.slice(0, 50);
        }
        
        // Update alert counts
        const levelLower = level.toLowerCase();
        if (this.metrics.alert_counts.hasOwnProperty(levelLower)) {
            this.metrics.alert_counts[levelLower]++;
        }
        
        console.log(`[${level.toUpperCase()}] ${type}: ${message}`);
    }
    
    setupMetricsCollection() {
        // System metrics collection (every 2 seconds) - preserved from original
        const systemCollector = setInterval(() => {
            this.collectSystemMetrics();
        }, 2000);
        this.collectors.push(systemCollector);
        
        // Performance metrics collection (every 1 second) - enhanced
        const perfCollector = setInterval(() => {
            this.collectPerformanceMetrics();
        }, 1000);
        this.collectors.push(perfCollector);
        
        // Memory analysis (every 5 seconds) - preserved
        const memoryCollector = setInterval(() => {
            this.collectMemoryMetrics();
        }, 5000);
        this.collectors.push(memoryCollector);
    }
    
    collectSystemMetrics() {
        // Preserved from original implementation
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
        
        // Update memory pressure
        this.metrics.memory.pressure = Math.max(
            this.metrics.system.memory,
            (memUsage.heapUsed / memUsage.heapTotal) * 100
        );
        
        this.metrics.memory.usage = memUsage.heapUsed;
        this.metrics.memory.total = memUsage.heapTotal;
    }
    
    collectPerformanceMetrics() {
        // Enhanced performance metrics collection
        const now = Date.now();
        const recentRequests = this.requestTimes.filter(t => now - t.timestamp < 60000);
        
        if (recentRequests.length > 0) {
            const latencies = recentRequests.map(r => r.duration);
            latencies.sort((a, b) => a - b);
            
            this.metrics.performance.avgLatency = latencies.reduce((a, b) => a + b, 0) / latencies.length;
            this.metrics.performance.p95Latency = latencies[Math.floor(latencies.length * 0.95)] || 0;
            this.metrics.performance.median_latency_ms = latencies[Math.floor(latencies.length * 0.5)] || 0;
            this.metrics.performance.p99_latency_ms = latencies[Math.floor(latencies.length * 0.99)] || 0;
            
            // Preserve original forced-expand simulation
            this.metrics.performance.forcedExpandRate = Math.min(100, 
                Math.max(0, (this.metrics.performance.p95Latency - 50) / 10));
        }
        
        // Add to history
        this.metrics.performance.history.push({
            time: new Date(),
            forcedExpandRate: this.metrics.performance.forcedExpandRate,
            p95Latency: this.metrics.performance.p95Latency,
            avgLatency: this.metrics.performance.avgLatency,
            slo_tier: this.metrics.performance.slo_tier,
            degradation_active: this.metrics.performance.auto_degradation_active
        });
        
        if (this.metrics.performance.history.length > 100) {
            this.metrics.performance.history.shift();
        }
        
        this.requestTimes = recentRequests;
    }
    
    collectMemoryMetrics() {
        // Preserved from original implementation
        const memUsage = process.memoryUsage();
        
        this.calculateMemoryDistribution();
        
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
        // Preserved from original
        const pressure = this.metrics.memory.pressure;
        const variance = 5;
        
        this.metrics.memory.p50 = Math.max(0, pressure + (Math.random() - 0.5) * variance * 2);
        this.metrics.memory.p95 = Math.max(this.metrics.memory.p50, 
            pressure + variance + Math.random() * variance);
        this.metrics.memory.p99 = Math.max(this.metrics.memory.p95, 
            pressure + variance * 2 + Math.random() * variance);
        
        this.metrics.memory.distribution = [];
        for (let i = 0; i <= 100; i += 5) {
            const prob = this.normalCDF(i, pressure, variance);
            this.metrics.memory.distribution.push({ value: i, probability: prob });
        }
    }
    
    calculateCPUUsage() {
        // Preserved from original
        const loadAvg = os.loadavg()[0];
        const cpuCount = os.cpus().length;
        return Math.min(100, (loadAvg / cpuCount) * 100);
    }
    
    estimateDiskUsage() {
        // Preserved from original
        const cpuLoad = this.metrics.system.cpu || 0;
        if (cpuLoad > 80) return 'High';
        if (cpuLoad > 50) return 'Medium';
        return 'Low';
    }
    
    getNetworkStatus() {
        // Preserved from original
        const memoryPressure = this.metrics.memory.pressure || 0;
        return memoryPressure > 70 ? 'Unstable' : 'Stable';
    }
    
    normalCDF(x, mean, stdDev) {
        // Preserved from original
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
            console.error('Enhanced monitoring API server error:', error);
        });
    }
    
    async handleRequest(req, res, pathname, query) {
        try {
            switch (pathname) {
                // Legacy endpoints (preserved for backward compatibility)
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
                
                // New SLO-enhanced endpoints
                case '/api/slo':
                    await this.handleSLORequest(res, query);
                    break;
                case '/api/degradation':
                    await this.handleDegradationRequest(res, query);
                    break;
                case '/api/failover':
                    await this.handleFailoverRequest(res, query);
                    break;
                case '/api/emergency':
                    await this.handleEmergencyRequest(res, query);
                    break;
                case '/api/enhanced-status':
                    await this.handleEnhancedStatusRequest(res, query);
                    break;
                
                // Control endpoints
                case '/api/controls/emergency-failover':
                    if (req.method === 'POST') {
                        await this.handleEmergencyFailoverControl(res);
                    } else {
                        this.send405(res);
                    }
                    break;
                case '/api/controls/force-recovery':
                    if (req.method === 'POST') {
                        await this.handleForceRecoveryControl(res);
                    } else {
                        this.send405(res);
                    }
                    break;
                
                default:
                    this.send404(res);
            }
        } catch (error) {
            console.error('Request handling error:', error);
            this.send500(res, error.message);
        }
    }
    
    // Legacy endpoints (preserved for backward compatibility)
    async handleMetricsRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            uptime: Date.now() - this.startTime,
            metrics: this.metrics,
            slo_system_enabled: this.sloSystemEnabled,
            last_slo_update: this.lastSLOUpdate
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
        const response = {
            timestamp: new Date().toISOString(),
            alerts: this.metrics.alerts,
            alert_counts: this.metrics.alert_counts
        };
        this.sendJSON(res, response);
    }
    
    // New SLO-enhanced endpoints
    async handleSLORequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            slo: this.metrics.slo,
            system_enabled: this.sloSystemEnabled,
            last_update: this.lastSLOUpdate
        };
        this.sendJSON(res, response);
    }
    
    async handleDegradationRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            degradation: this.metrics.degradation,
            current_configuration: this.metrics.degradation.configuration
        };
        this.sendJSON(res, response);
    }
    
    async handleFailoverRequest(res, query) {
        const response = {
            timestamp: new Date().toISOString(),
            failover: this.metrics.failover
        };
        this.sendJSON(res, response);
    }
    
    async handleEmergencyRequest(res, query) {
        // Emergency status endpoint
        const isEmergency = this.metrics.slo.current_tier === 'critical' || 
                           this.metrics.failover.is_active ||
                           this.metrics.slo.error_budget_remaining < 10;
        
        const response = {
            timestamp: new Date().toISOString(),
            emergency_status: isEmergency,
            severity: isEmergency ? 'high' : 'normal',
            active_issues: {
                slo_violations: this.metrics.slo.violations_count > 0,
                critical_performance: this.metrics.slo.current_tier === 'critical',
                failover_active: this.metrics.failover.is_active,
                low_error_budget: this.metrics.slo.error_budget_remaining < 10
            },
            recommended_actions: this.getEmergencyRecommendations()
        };
        
        this.sendJSON(res, response);
    }
    
    async handleEnhancedStatusRequest(res, query) {
        // Comprehensive status for advanced monitoring
        const response = {
            timestamp: new Date().toISOString(),
            system_health: {
                status: this.getOverallHealthStatus(),
                performance_tier: this.metrics.slo.current_tier,
                error_budget: this.metrics.slo.error_budget_remaining,
                degradation_active: this.metrics.degradation.current_step !== 'none',
                failover_active: this.metrics.failover.is_active
            },
            key_metrics: {
                median_latency: this.metrics.performance.median_latency_ms,
                p95_latency: this.metrics.performance.p95Latency,
                p99_latency: this.metrics.performance.p99_latency_ms,
                beam_width: this.metrics.performance.beam_width,
                violations_count: this.metrics.slo.violations_count
            },
            recent_events: this.metrics.alerts.slice(0, 10),
            configuration: this.metrics.degradation.configuration,
            recommendations: this.getSystemRecommendations()
        };
        
        this.sendJSON(res, response);
    }
    
    // Control endpoints
    async handleEmergencyFailoverControl(res) {
        try {
            // Trigger emergency failover
            this.metrics.failover.is_active = true;
            this.metrics.failover.current_trace_id = 'emergency_' + Date.now();
            this.metrics.failover.total_failovers++;
            
            this.addAlert('critical', 'emergency_failover', 'Emergency failover manually triggered');
            
            const response = {
                success: true,
                message: 'Emergency failover activated',
                timestamp: new Date().toISOString(),
                trace_id: this.metrics.failover.current_trace_id
            };
            
            this.sendJSON(res, response);
        } catch (error) {
            this.send500(res, 'Failed to trigger emergency failover: ' + error.message);
        }
    }
    
    async handleForceRecoveryControl(res) {
        try {
            // Force system recovery
            const wasFailedOver = this.metrics.failover.is_active;
            const wasDegraded = this.metrics.degradation.current_step !== 'none';
            
            // Reset to optimal state
            this.metrics.failover.is_active = false;
            this.metrics.failover.current_trace_id = null;
            this.metrics.degradation.current_step = 'none';
            this.metrics.degradation.configuration = {
                beam_width: 5,
                max_iterations: 10,
                timeout_ms: 30000,
                extractive_only: false,
                enabled_features: ['search', 'beam_search', 'hypothesis_generation']
            };
            this.metrics.slo.current_tier = 'optimal';
            
            if (wasFailedOver) {
                this.metrics.degradation.total_recoveries++;
                this.addAlert('info', 'manual_recovery', 'Forced recovery from failover mode');
            }
            
            if (wasDegraded) {
                this.addAlert('info', 'manual_recovery', 'Forced recovery from degraded state');
            }
            
            const response = {
                success: true,
                message: 'System recovery forced',
                timestamp: new Date().toISOString(),
                actions_taken: {
                    failover_recovery: wasFailedOver,
                    degradation_recovery: wasDegraded
                }
            };
            
            this.sendJSON(res, response);
        } catch (error) {
            this.send500(res, 'Failed to force recovery: ' + error.message);
        }
    }
    
    getOverallHealthStatus() {
        if (this.metrics.slo.current_tier === 'critical' || this.metrics.failover.is_active) {
            return 'critical';
        } else if (this.metrics.slo.current_tier === 'acceptable' || 
                   this.metrics.degradation.current_step !== 'none') {
            return 'warning';
        } else {
            return 'healthy';
        }
    }
    
    getEmergencyRecommendations() {
        const recommendations = [];
        
        if (this.metrics.slo.current_tier === 'critical') {
            recommendations.push('Critical performance detected - consider manual failover');
        }
        
        if (this.metrics.slo.error_budget_remaining < 10) {
            recommendations.push('Error budget critically low - investigate performance issues');
        }
        
        if (this.metrics.failover.is_active) {
            recommendations.push('Currently in failover mode - monitor for recovery opportunity');
        }
        
        return recommendations.length > 0 ? recommendations : ['System stable - no immediate action required'];
    }
    
    getSystemRecommendations() {
        const recommendations = [];
        
        if (this.metrics.slo.violations_count > 5) {
            recommendations.push('High SLO violation count - review performance optimization');
        }
        
        if (this.metrics.degradation.degradation_percentage > 30) {
            recommendations.push('Significant time in degraded state - consider baseline performance improvements');
        }
        
        if (this.metrics.failover.total_failovers > 0) {
            recommendations.push('Failover events detected - review system resilience');
        }
        
        return recommendations.length > 0 ? recommendations : ['System performing well - continue monitoring'];
    }
    
    // Preserved helper methods
    async handleExportRequest(res, query) {
        const exportData = {
            metadata: {
                timestamp: new Date().toISOString(),
                uptime: Date.now() - this.startTime,
                version: '2.0.0-slo-enhanced',
                server: 'SLO-Enhanced Mini-ARC Monitoring API'
            },
            metrics: this.metrics,
            systemInfo: {
                platform: os.platform(),
                arch: os.arch(),
                nodeVersion: process.version,
                cpus: os.cpus().length,
                totalMemory: os.totalmem(),
                hostname: os.hostname(),
                slo_system_enabled: this.sloSystemEnabled
            }
        };
        
        res.setHeader('Content-Type', 'application/json');
        res.setHeader('Content-Disposition', 
            `attachment; filename=\"mini-arc-slo-metrics-${new Date().toISOString().slice(0, 19).replace(/:/g, '-')}.json\"`);
        
        this.sendJSON(res, exportData);
    }
    
    async handleHealthRequest(res) {
        const health = {
            status: this.getOverallHealthStatus(),
            timestamp: new Date().toISOString(),
            uptime: Date.now() - this.startTime,
            version: '2.0.0-slo-enhanced',
            slo_system_enabled: this.sloSystemEnabled,
            checks: {
                api: 'healthy',
                slo_system: this.sloSystemEnabled ? 'healthy' : 'disabled',
                performance_tier: this.metrics.slo.current_tier,
                degradation: this.metrics.degradation.current_step === 'none' ? 'healthy' : 'degraded',
                failover: this.metrics.failover.is_active ? 'active' : 'standby',
                error_budget: this.metrics.slo.error_budget_remaining > 20 ? 'healthy' : 'warning'
            }
        };
        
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
    
    send405(res) {
        res.writeHead(405, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Method not allowed' }));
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
                    console.log(`SLO-Enhanced Mini-ARC Monitoring API running on port ${this.port}`);
                    console.log('Available endpoints:');
                    console.log('  Legacy endpoints (preserved):');
                    console.log('    GET /api/metrics       - All metrics');
                    console.log('    GET /api/dominance     - Dominance counter (SLO-enhanced)');
                    console.log('    GET /api/performance   - Performance metrics (SLO-enhanced)');
                    console.log('    GET /api/memory        - Memory metrics');
                    console.log('    GET /api/system        - System metrics');
                    console.log('    GET /api/alerts        - Current alerts (SLO-enhanced)');
                    console.log('    GET /api/export        - Export all data');
                    console.log('    GET /api/health        - Health check (SLO-enhanced)');
                    console.log('  New SLO endpoints:');
                    console.log('    GET /api/slo           - SLO monitoring status');
                    console.log('    GET /api/degradation   - Auto-degradation status');
                    console.log('    GET /api/failover      - Failover status');
                    console.log('    GET /api/emergency     - Emergency status');
                    console.log('    GET /api/enhanced-status - Comprehensive status');
                    console.log('  Control endpoints:');
                    console.log('    POST /api/controls/emergency-failover - Trigger emergency failover');
                    console.log('    POST /api/controls/force-recovery     - Force system recovery');
                    resolve();
                }
            });
        });
    }
    
    stop() {
        return new Promise((resolve) => {
            // Stop Python SLO system
            if (this.pythonProcess) {
                this.pythonProcess.kill('SIGTERM');
                this.pythonProcess = null;
            }
            
            // Clear all collectors
            this.collectors.forEach(collector => clearInterval(collector));
            this.collectors = [];
            
            if (this.server && this.isRunning) {
                this.server.close(() => {
                    this.isRunning = false;
                    console.log('SLO-Enhanced monitoring API server stopped');
                    resolve();
                });
            } else {
                resolve();
            }
        });
    }
}

// CLI interface
if (require.main === module) {
    const port = process.env.MONITORING_PORT || 8080;
    const api = new SLOEnhancedMonitoringAPI(port);
    
    api.start().catch(error => {
        console.error('Failed to start SLO-enhanced monitoring API:', error);
        process.exit(1);
    });
    
    // Graceful shutdown
    process.on('SIGINT', async () => {
        console.log('\\nShutting down SLO-enhanced monitoring API...');
        await api.stop();
        process.exit(0);
    });
    
    process.on('SIGTERM', async () => {
        console.log('\\nShutting down SLO-enhanced monitoring API...');
        await api.stop();
        process.exit(0);
    });
}

module.exports = SLOEnhancedMonitoringAPI;