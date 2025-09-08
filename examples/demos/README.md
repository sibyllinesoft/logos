# Mini-ARC Demo - Backstage Risk Panel

A comprehensive real-time monitoring dashboard for Mini-ARC live demonstrations, providing discrete backstage visibility into system health, performance metrics, and critical alerts during presentations.

## 🎯 Features

### Critical Risk Monitoring
- **Dominance Counter**: Real-time tracking with alerts when dominance ≠ 0 (major risk indicator)
- **Performance Correlation**: Forced-expand rate vs P95 latency monitoring with trend analysis
- **Memory Pressure**: CDF visualization with real-time updating and pressure distribution
- **System Health**: Comprehensive CPU, memory, disk, and network monitoring

### Professional Interface
- **Clean Design**: Minimal, readable interface suitable for backstage use
- **Color-coded Alerts**: Green/yellow/red visual indicators for different risk levels
- **Large Displays**: Quick-read metrics for rapid status assessment
- **Silent Mode**: Optional audio alerts with toggleable stealth monitoring

### Real-time Capabilities
- **Live Connection**: Direct integration with demo system metrics
- **Historical Trends**: Configurable time-range trend tracking (1m, 5m, 15m, 1h)
- **Event Logging**: Automatic logging of all system events and alerts
- **Export Functionality**: Complete session data export for post-demo analysis

### Emergency Controls
- **Keyboard Shortcuts**: Quick access to critical functions
- **Emergency Failover**: One-click emergency stop with F1 key
- **Alert Management**: Dismiss alerts and manage notification states
- **Connection Status**: Real-time connection health monitoring

## 🚀 Quick Start

### 1. Start the Monitoring API
```bash
# Start the backend monitoring API server
node monitoring-api.js

# Or with custom port
MONITORING_PORT=8080 node monitoring-api.js
```

### 2. Open the Backstage Panel
```bash
# Open the monitoring dashboard in your browser
open backstage-panel.html

# Or serve via HTTP server for remote access
python3 -m http.server 8000
# Then open http://localhost:8000/backstage-panel.html
```

### 3. Connect to Your Mini-ARC System
The system will automatically connect to the monitoring API. For real Mini-ARC integration, modify the API endpoints in `monitoring-api.js` to connect to your actual system.

## 📊 Metrics Tracked

### Primary Risk Indicators
| Metric | Threshold | Alert Level | Description |
|--------|-----------|------------|-------------|
| **Dominance Counter** | > 0 | CRITICAL | Page dominance violations (should always be 0) |
| **P95 Latency** | > 200ms | WARNING | 95th percentile response time |
| **Forced-Expand Rate** | > 50% | WARNING | Percentage of operations requiring expansion |
| **Memory Pressure** | > 80% | HIGH | System memory utilization pressure |

### System Health Metrics
- **CPU Usage**: Real-time processor utilization with load average
- **Memory Usage**: System and process memory consumption
- **Disk I/O**: Disk operations and storage utilization
- **Network Status**: Interface status and throughput monitoring

### Performance Analytics
- **Request Latencies**: Distribution and percentile analysis
- **Throughput**: Requests per second and processing capacity
- **Error Rates**: System error frequency and types
- **Correlation Analysis**: Performance metric relationships

## 🎮 Keyboard Shortcuts

| Key | Action | Description |
|-----|--------|-------------|
| `S` | Toggle Silent Mode | Enable/disable audio alerts |
| `E` | Export Data | Download session metrics and logs |
| `F1` | Emergency Stop | Trigger immediate failover |
| `?` | Show Help | Display keyboard shortcuts |
| `ESC` | Dismiss Alerts | Clear active alert banners |

## 🔧 Configuration

### API Configuration
The monitoring API can be configured through environment variables:

```bash
# API server port (default: 8080)
export MONITORING_PORT=8080

# Collection interval in milliseconds (default: 2000)
export COLLECTION_INTERVAL=2000

# History retention length (default: 300)
export HISTORY_LENGTH=300
```

### Dashboard Configuration
Modify `backstage-panel.js` to customize:

- **Update intervals**: Change data refresh rates
- **Alert thresholds**: Adjust warning and critical levels
- **Display preferences**: Customize colors and layouts
- **Integration endpoints**: Connect to different API sources

### Real Mini-ARC Integration
To connect to an actual Mini-ARC system:

1. **Update API endpoints** in `monitoring-api.js`
2. **Configure data collection** in `metrics-collector.js`
3. **Set system-specific thresholds** in the dashboard
4. **Test connection health** before live demos

## 📈 Data Export

### Session Data
The system automatically tracks and can export:

- **Complete metrics history** with timestamps
- **All alert events** with severity and context
- **System performance data** for analysis
- **Configuration snapshots** for reproducibility

### Export Formats
- **JSON**: Complete structured data export
- **CSV**: Metrics data for spreadsheet analysis
- **Log**: Text-based event log for debugging

## 🛡️ Security Considerations

### Network Security
- **CORS Configuration**: Properly configured for demo environments
- **API Authentication**: Add authentication for production use
- **Network Isolation**: Run on isolated demo networks when possible

### Data Privacy
- **No PII Collection**: System metrics only, no personal data
- **Local Storage**: Data kept locally during demo sessions
- **Export Control**: Manual export only, no automatic data transmission

## 🎭 Demo Best Practices

### Pre-Demo Setup
1. **Start monitoring** 5-10 minutes before the demo
2. **Verify connection** to all critical systems
3. **Test alert systems** with known triggers
4. **Position displays** for easy backstage viewing

### During Demo
1. **Monitor dominance counter** continuously (most critical)
2. **Watch performance correlation** during heavy usage
3. **Track memory pressure** during complex operations
4. **Stay ready** for emergency failover if needed

### Post-Demo
1. **Export session data** for analysis
2. **Review alert patterns** and system behavior
3. **Document issues** encountered during the demo
4. **Update thresholds** based on observed patterns

## 🔍 Troubleshooting

### Connection Issues
- **Check API server status**: Ensure monitoring API is running
- **Verify network connectivity**: Test API endpoints manually
- **Review CORS settings**: Ensure cross-origin requests are allowed

### Performance Issues
- **Reduce update frequency**: Increase collection intervals
- **Limit history retention**: Decrease history length
- **Optimize chart rendering**: Reduce data points in visualizations

### Alert Sensitivity
- **Adjust thresholds**: Modify alert levels based on system behavior
- **Review false positives**: Fine-tune alerting logic
- **Test edge cases**: Verify alert behavior under stress

## 📝 Architecture

```
┌─────────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Backstage Panel   │    │  Monitoring API  │    │ Mini-ARC System │
│  (Frontend)        │◄───┤  (Backend)       │◄───┤  (Data Source)  │
├─────────────────────┤    ├──────────────────┤    ├─────────────────┤
│ • Real-time Display │    │ • Metrics        │    │ • Dominance     │
│ • Alert Management  │    │   Collection     │    │   Counter       │
│ • Data Visualization│    │ • Data Processing│    │ • Performance   │
│ • Export Functions  │    │ • API Endpoints  │    │   Metrics       │
│ • Emergency Controls│    │ • WebSocket/HTTP │    │ • System State  │
└─────────────────────┘    └──────────────────┘    └─────────────────┘
```

## 🤝 Contributing

To extend the monitoring system:

1. **Add new metrics**: Extend `metrics-collector.js`
2. **Create visualizations**: Add charts to `backstage-panel.js`
3. **Implement alerts**: Define thresholds and alert logic
4. **Test thoroughly**: Verify under demo conditions

## 📄 License

This monitoring system is part of the Mini-ARC demo infrastructure. See the main project license for details.

---

**Ready for your next demo!** 🎪

The backstage panel provides confidence and visibility for successful Mini-ARC presentations. Monitor, alert, and respond to system conditions in real-time while maintaining a professional demo experience.