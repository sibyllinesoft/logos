/**
 * Mini-ARC Demo Replay System
 * Handles pre-recorded replays for seamless failover during live demos
 */

class ReplaySystem {
    constructor() {
        this.replays = new Map();
        this.currentReplay = null;
        this.isPlaying = false;
        this.callbacks = {
            onStep: null,
            onProgress: null,
            onComplete: null,
            onError: null
        };
        this.loadReplays();
    }

    async loadReplays() {
        try {
            // Load replay data for each category
            const categories = ['relational', 'size-ood', 'decoy'];
            
            for (const category of categories) {
                const response = await fetch(`./puzzles/${category}.json`);
                const data = await response.json();
                
                if (data.backup_replays) {
                    for (const [puzzleId, replayData] of Object.entries(data.backup_replays)) {
                        this.replays.set(`${category}_${puzzleId}`, {
                            category,
                            puzzleId,
                            ...replayData,
                            metadata: {
                                totalSteps: replayData.steps.length,
                                totalDuration: replayData.timings.reduce((sum, time) => sum + time, 0),
                                averageStepTime: replayData.timings.reduce((sum, time) => sum + time, 0) / replayData.timings.length
                            }
                        });
                    }
                }
            }
            
            console.log(`Loaded ${this.replays.size} pre-recorded replays`);
        } catch (error) {
            console.error('Failed to load replays:', error);
        }
    }

    getAvailableReplays(category = null) {
        if (!category) {
            return Array.from(this.replays.keys());
        }
        return Array.from(this.replays.keys()).filter(key => key.startsWith(category));
    }

    getReplayInfo(replayId) {
        return this.replays.get(replayId);
    }

    async playReplay(replayId, callbacks = {}) {
        const replay = this.replays.get(replayId);
        if (!replay) {
            throw new Error(`Replay ${replayId} not found`);
        }

        this.currentReplay = replay;
        this.isPlaying = true;
        this.callbacks = { ...this.callbacks, ...callbacks };

        try {
            await this._executeReplay(replay);
        } catch (error) {
            if (this.callbacks.onError) {
                this.callbacks.onError(error);
            }
            throw error;
        } finally {
            this.isPlaying = false;
            this.currentReplay = null;
        }
    }

    async _executeReplay(replay) {
        const { steps, timings } = replay;
        
        for (let i = 0; i < steps.length; i++) {
            if (!this.isPlaying) {
                throw new Error('Replay stopped');
            }

            const step = steps[i];
            const timing = timings[i];
            const progress = ((i + 1) / steps.length) * 100;

            // Call step callback
            if (this.callbacks.onStep) {
                this.callbacks.onStep({
                    stepIndex: i,
                    step,
                    timing,
                    progress,
                    isLast: i === steps.length - 1
                });
            }

            // Call progress callback
            if (this.callbacks.onProgress) {
                this.callbacks.onProgress(progress);
            }

            // Wait for step timing
            if (i < steps.length - 1) { // Don't wait after the last step
                await this._wait(timing);
            }
        }

        // Completion callback
        if (this.callbacks.onComplete) {
            this.callbacks.onComplete();
        }
    }

    _wait(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }

    pause() {
        this.isPlaying = false;
    }

    resume() {
        if (this.currentReplay) {
            this.isPlaying = true;
        }
    }

    stop() {
        this.isPlaying = false;
        this.currentReplay = null;
    }

    getCurrentStatus() {
        return {
            isPlaying: this.isPlaying,
            currentReplay: this.currentReplay?.puzzleId || null,
            availableReplays: this.replays.size
        };
    }
}

/**
 * Hot-swap manager for seamless switching between live and replay modes
 */
class HotSwapManager {
    constructor(replaySystem, liveSystem) {
        this.replaySystem = replaySystem;
        this.liveSystem = liveSystem;
        this.currentMode = 'live'; // 'live' or 'replay'
        this.swapInProgress = false;
        this.failoverEnabled = true;
        this.failoverThreshold = 10000; // 10 seconds
        this.callbacks = {
            onModeSwitch: null,
            onFailover: null
        };
    }

    async switchToReplay(replayId, reason = 'manual') {
        if (this.swapInProgress) {
            console.warn('Swap already in progress');
            return false;
        }

        this.swapInProgress = true;
        
        try {
            // Stop live system if running
            if (this.liveSystem && this.liveSystem.isRunning) {
                await this.liveSystem.stop();
            }

            // Start replay system
            const replayInfo = this.replaySystem.getReplayInfo(replayId);
            if (!replayInfo) {
                throw new Error(`Replay ${replayId} not available`);
            }

            this.currentMode = 'replay';
            
            if (this.callbacks.onModeSwitch) {
                this.callbacks.onModeSwitch({
                    mode: 'replay',
                    reason,
                    replayId,
                    replayInfo
                });
            }

            return true;
        } catch (error) {
            console.error('Failed to switch to replay:', error);
            return false;
        } finally {
            this.swapInProgress = false;
        }
    }

    async switchToLive(reason = 'manual') {
        if (this.swapInProgress) {
            console.warn('Swap already in progress');
            return false;
        }

        this.swapInProgress = true;

        try {
            // Stop replay system if running
            if (this.replaySystem.isPlaying) {
                this.replaySystem.stop();
            }

            this.currentMode = 'live';
            
            if (this.callbacks.onModeSwitch) {
                this.callbacks.onModeSwitch({
                    mode: 'live',
                    reason
                });
            }

            return true;
        } catch (error) {
            console.error('Failed to switch to live:', error);
            return false;
        } finally {
            this.swapInProgress = false;
        }
    }

    async emergencyFailover(category, puzzleId) {
        const replayId = `${category}_${puzzleId}`;
        const success = await this.switchToReplay(replayId, 'emergency_failover');
        
        if (success && this.callbacks.onFailover) {
            this.callbacks.onFailover({
                replayId,
                timestamp: new Date().toISOString(),
                reason: 'emergency_failover'
            });
        }

        return success;
    }

    enableFailover(threshold = 10000) {
        this.failoverEnabled = true;
        this.failoverThreshold = threshold;
    }

    disableFailover() {
        this.failoverEnabled = false;
    }

    setCallbacks(callbacks) {
        this.callbacks = { ...this.callbacks, ...callbacks };
    }

    getStatus() {
        return {
            currentMode: this.currentMode,
            swapInProgress: this.swapInProgress,
            failoverEnabled: this.failoverEnabled,
            failoverThreshold: this.failoverThreshold,
            replaySystemStatus: this.replaySystem.getCurrentStatus()
        };
    }
}

/**
 * Demo state synchronizer - ensures consistent state across live/replay modes
 */
class DemoStateSynchronizer {
    constructor() {
        this.state = {
            currentPuzzle: null,
            progress: 0,
            elapsedTime: 0,
            steps: [],
            mode: 'live',
            conservativeSettings: {
                enabled: true,
                expandCap: 2,
                extractiveOnly: true
            }
        };
        this.listeners = [];
    }

    updateState(updates) {
        const previousState = { ...this.state };
        this.state = { ...this.state, ...updates };
        
        // Notify listeners
        this.listeners.forEach(listener => {
            try {
                listener(this.state, previousState);
            } catch (error) {
                console.error('State listener error:', error);
            }
        });
    }

    addListener(callback) {
        this.listeners.push(callback);
        return () => {
            const index = this.listeners.indexOf(callback);
            if (index > -1) {
                this.listeners.splice(index, 1);
            }
        };
    }

    getState() {
        return { ...this.state };
    }

    reset() {
        this.updateState({
            currentPuzzle: null,
            progress: 0,
            elapsedTime: 0,
            steps: []
        });
    }
}

/**
 * Mock live system for integration testing
 */
class MockLiveSystem {
    constructor() {
        this.isRunning = false;
        this.currentStep = 0;
        this.totalSteps = 5;
        this.failureRate = 0.1; // 10% chance of failure per step
    }

    async start(category, puzzleId) {
        this.isRunning = true;
        this.currentStep = 0;
        
        const steps = [
            "Initializing CRM system...",
            "Analyzing input pattern...",
            "Generating hypotheses...",
            "Testing transformations...",
            "Validating solution..."
        ];

        for (let i = 0; i < steps.length; i++) {
            if (!this.isRunning) break;
            
            this.currentStep = i;
            
            // Simulate random failure for testing
            if (Math.random() < this.failureRate) {
                throw new Error(`Live system failure at step ${i}: ${steps[i]}`);
            }
            
            await new Promise(resolve => setTimeout(resolve, 2000));
        }
    }

    async stop() {
        this.isRunning = false;
    }
}

// Export classes for use in other modules
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        ReplaySystem,
        HotSwapManager,
        DemoStateSynchronizer,
        MockLiveSystem
    };
}