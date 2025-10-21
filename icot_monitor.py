#!/usr/bin/env python3
"""
ICoT System Monitor
Advanced monitoring and logging system with real-time capabilities.
"""

import os
import sys
import time
import json
import threading
import psutil
import GPUtil
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
from collections import deque
import sqlite3
from pathlib import Path


class SystemMetrics:
    """System metrics collector with caching."""

    def __init__(self, cache_duration: int = 5):
        self._cache_duration = cache_duration
        self._cache = {}
        self._cache_timestamps = {}
        self._lock = threading.Lock()

    def _is_cache_valid(self, key: str) -> bool:
        """Check if cached value is still valid."""
        if key not in self._cache_timestamps:
            return False
        return time.time() - self._cache_timestamps[key] < self._cache_duration

    def _update_cache(self, key: str, value):
        """Update cache with new value."""
        with self._lock:
            self._cache[key] = value
            self._cache_timestamps[key] = time.time()

    def get_cpu_info(self) -> Dict:
        """Get CPU usage information."""
        key = 'cpu_info'
        if self._is_cache_valid(key):
            return self._cache[key]

        try:
            info = {
                'usage_percent': psutil.cpu_percent(interval=1),
                'core_count': psutil.cpu_count(),
                'frequency': psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
                'load_average': os.getloadavg() if hasattr(os, 'getloadavg') else None
            }
            self._update_cache(key, info)
            return info
        except Exception as e:
            return {'error': str(e)}

    def get_memory_info(self) -> Dict:
        """Get memory usage information."""
        key = 'memory_info'
        if self._is_cache_valid(key):
            return self._cache[key]

        try:
            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()

            info = {
                'total': memory.total,
                'available': memory.available,
                'used': memory.used,
                'percentage': memory.percent,
                'swap_total': swap.total,
                'swap_used': swap.used,
                'swap_percentage': swap.percent
            }
            self._update_cache(key, info)
            return info
        except Exception as e:
            return {'error': str(e)}

    def get_gpu_info(self) -> List[Dict]:
        """Get GPU usage information."""
        key = 'gpu_info'
        if self._is_cache_valid(key):
            return self._cache[key]

        try:
            gpus = GPUtil.getGPUs()
            info = []
            for gpu in gpus:
                info.append({
                    'id': gpu.id,
                    'name': gpu.name,
                    'memory_total': gpu.memoryTotal,
                    'memory_used': gpu.memoryUsed,
                    'memory_percentage': gpu.memoryUtil * 100,
                    'gpu_percentage': gpu.load * 100,
                    'temperature': gpu.temperature
                })
            self._update_cache(key, info)
            return info
        except Exception as e:
            return [{'error': str(e)}]

    def get_disk_info(self) -> Dict:
        """Get disk usage information."""
        key = 'disk_info'
        if self._is_cache_valid(key):
            return self._cache[key]

        try:
            disk = psutil.disk_usage('/')
            info = {
                'total': disk.total,
                'used': disk.used,
                'free': disk.free,
                'percentage': (disk.used / disk.total) * 100
            }
            self._update_cache(key, info)
            return info
        except Exception as e:
            return {'error': str(e)}

    def get_network_info(self) -> Dict:
        """Get network usage information."""
        key = 'network_info'
        if self._is_cache_valid(key):
            return self._cache[key]

        try:
            net = psutil.net_io_counters()
            info = {
                'bytes_sent': net.bytes_sent,
                'bytes_recv': net.bytes_recv,
                'packets_sent': net.packets_sent,
                'packets_recv': net.packets_recv
            }
            self._update_cache(key, info)
            return info
        except Exception as e:
            return {'error': str(e)}


class EventLogger:
    """Advanced event logging with database backend."""

    def __init__(self, db_path: str = "icot_events.db"):
        self.db_path = db_path
        self._init_database()
        self._lock = threading.Lock()

    def _init_database(self):
        """Initialize SQLite database for logging."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    component TEXT NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metadata TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            conn.execute('''
                CREATE INDEX IF NOT EXISTS idx_timestamp ON events(timestamp);
            ''')

            conn.execute('''
                CREATE INDEX IF NOT EXISTS idx_session ON events(session_id);
            ''')

            conn.execute('''
                CREATE INDEX IF NOT EXISTS idx_level ON events(level);
            ''')

    def log_event(self, session_id: str, event_type: str, component: str,
                  level: str, message: str, metadata: Dict = None):
        """Log an event to the database."""
        with self._lock:
            timestamp = datetime.now().isoformat()
            metadata_json = json.dumps(metadata) if metadata else None

            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    INSERT INTO events (timestamp, session_id, event_type, component, level, message, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (timestamp, session_id, event_type, component, level, message, metadata_json))

    def get_events(self, session_id: str = None, level: str = None,
                   since: datetime = None, limit: int = 100) -> List[Dict]:
        """Retrieve events from the database."""
        query = "SELECT * FROM events WHERE 1=1"
        params = []

        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)

        if level:
            query += " AND level = ?"
            params.append(level)

        if since:
            query += " AND timestamp >= ?"
            params.append(since.isoformat())

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def cleanup_old_events(self, days: int = 30):
        """Clean up events older than specified days."""
        cutoff = datetime.now() - timedelta(days=days)
        with sqlite3.connect(self.db_path) as conn:
            result = conn.execute(
                "DELETE FROM events WHERE timestamp < ?",
                (cutoff.isoformat(),)
            )
            return result.rowcount


class PerformanceMonitor:
    """Real-time performance monitoring with alerts."""

    def __init__(self, check_interval: int = 10):
        self.check_interval = check_interval
        self.metrics = SystemMetrics()
        self.logger = EventLogger()
        self.session_id = self._generate_session_id()

        # Performance thresholds
        self.thresholds = {
            'cpu_usage': 80.0,
            'memory_usage': 85.0,
            'gpu_usage': 90.0,
            'gpu_memory': 90.0,
            'disk_usage': 90.0
        }

        # Alert callbacks
        self.alert_callbacks: List[Callable] = []

        # Monitoring thread
        self._monitoring = False
        self._monitor_thread = None

        # Performance history
        self.history = {
            'cpu': deque(maxlen=100),
            'memory': deque(maxlen=100),
            'gpu': deque(maxlen=100)
        }

    def _generate_session_id(self) -> str:
        """Generate monitoring session ID."""
        import uuid
        return str(uuid.uuid4())[:8]

    def add_alert_callback(self, callback: Callable):
        """Add callback for alert notifications."""
        self.alert_callbacks.append(callback)

    def _check_thresholds(self, metrics: Dict):
        """Check if metrics exceed thresholds."""
        alerts = []

        # CPU check
        cpu_usage = metrics.get('cpu', {}).get('usage_percent', 0)
        if cpu_usage > self.thresholds['cpu_usage']:
            alerts.append({
                'type': 'cpu_high',
                'value': cpu_usage,
                'threshold': self.thresholds['cpu_usage']
            })

        # Memory check
        memory = metrics.get('memory', {})
        memory_usage = memory.get('percentage', 0)
        if memory_usage > self.thresholds['memory_usage']:
            alerts.append({
                'type': 'memory_high',
                'value': memory_usage,
                'threshold': self.thresholds['memory_usage']
            })

        # GPU checks
        gpus = metrics.get('gpu', [])
        for i, gpu in enumerate(gpus):
            if 'error' not in gpu:
                gpu_usage = gpu.get('gpu_percentage', 0)
                gpu_memory = gpu.get('memory_percentage', 0)

                if gpu_usage > self.thresholds['gpu_usage']:
                    alerts.append({
                        'type': 'gpu_high',
                        'gpu_id': i,
                        'value': gpu_usage,
                        'threshold': self.thresholds['gpu_usage']
                    })

                if gpu_memory > self.thresholds['gpu_memory']:
                    alerts.append({
                        'type': 'gpu_memory_high',
                        'gpu_id': i,
                        'value': gpu_memory,
                        'threshold': self.thresholds['gpu_memory']
                    })

        return alerts

    def _handle_alerts(self, alerts: List[Dict]):
        """Handle performance alerts."""
        for alert in alerts:
            # Log alert
            self.logger.log_event(
                self.session_id,
                'performance_alert',
                'monitor',
                'WARNING',
                f"Performance threshold exceeded: {alert['type']}",
                alert
            )

            # Call alert callbacks
            for callback in self.alert_callbacks:
                try:
                    callback(alert)
                except Exception as e:
                    self.logger.log_event(
                        self.session_id,
                        'alert_callback_error',
                        'monitor',
                        'ERROR',
                        f"Alert callback failed: {e}"
                    )

    def _monitor_loop(self):
        """Main monitoring loop."""
        while self._monitoring:
            try:
                # Collect metrics
                current_metrics = {
                    'cpu': self.metrics.get_cpu_info(),
                    'memory': self.metrics.get_memory_info(),
                    'gpu': self.metrics.get_gpu_info(),
                    'disk': self.metrics.get_disk_info(),
                    'network': self.metrics.get_network_info(),
                    'timestamp': datetime.now().isoformat()
                }

                # Update history
                self.history['cpu'].append(current_metrics['cpu'])
                self.history['memory'].append(current_metrics['memory'])
                self.history['gpu'].append(current_metrics['gpu'])

                # Check thresholds
                alerts = self._check_thresholds(current_metrics)
                if alerts:
                    self._handle_alerts(alerts)

                # Log periodic status
                self.logger.log_event(
                    self.session_id,
                    'system_metrics',
                    'monitor',
                    'INFO',
                    'System metrics collected',
                    current_metrics
                )

            except Exception as e:
                self.logger.log_event(
                    self.session_id,
                    'monitor_error',
                    'monitor',
                    'ERROR',
                    f"Monitoring error: {e}"
                )

            time.sleep(self.check_interval)

    def start_monitoring(self):
        """Start performance monitoring."""
        if self._monitoring:
            return

        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop)
        self._monitor_thread.daemon = True
        self._monitor_thread.start()

        self.logger.log_event(
            self.session_id,
            'monitor_started',
            'monitor',
            'INFO',
            'Performance monitoring started'
        )

    def stop_monitoring(self):
        """Stop performance monitoring."""
        if not self._monitoring:
            return

        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)

        self.logger.log_event(
            self.session_id,
            'monitor_stopped',
            'monitor',
            'INFO',
            'Performance monitoring stopped'
        )

    def get_current_metrics(self) -> Dict:
        """Get current system metrics."""
        return {
            'cpu': self.metrics.get_cpu_info(),
            'memory': self.metrics.get_memory_info(),
            'gpu': self.metrics.get_gpu_info(),
            'disk': self.metrics.get_disk_info(),
            'network': self.metrics.get_network_info(),
            'timestamp': datetime.now().isoformat()
        }

    def get_performance_summary(self) -> Dict:
        """Get performance summary."""
        current = self.get_current_metrics()

        summary = {
            'session_id': self.session_id,
            'monitoring_active': self._monitoring,
            'current_metrics': current,
            'thresholds': self.thresholds,
            'history_length': {
                'cpu': len(self.history['cpu']),
                'memory': len(self.history['memory']),
                'gpu': len(self.history['gpu'])
            }
        }

        return summary


class ICoTMonitor:
    """Main ICoT monitoring interface."""

    def __init__(self):
        self.performance_monitor = PerformanceMonitor()
        self.event_logger = EventLogger()
        self.session_id = self.performance_monitor.session_id

        # Add default alert handler
        self.performance_monitor.add_alert_callback(self._default_alert_handler)

    def _default_alert_handler(self, alert: Dict):
        """Default handler for performance alerts."""
        print(f"⚠️  ALERT: {alert['type']} - {alert['value']:.1f}% (threshold: {alert['threshold']}%)")

    def start(self):
        """Start monitoring systems."""
        self.performance_monitor.start_monitoring()
        self.event_logger.log_event(
            self.session_id,
            'monitor_system_started',
            'icot_monitor',
            'INFO',
            'ICoT monitoring system started'
        )

    def stop(self):
        """Stop monitoring systems."""
        self.performance_monitor.stop_monitoring()
        self.event_logger.log_event(
            self.session_id,
            'monitor_system_stopped',
            'icot_monitor',
            'INFO',
            'ICoT monitoring system stopped'
        )

    def get_status(self) -> Dict:
        """Get comprehensive monitoring status."""
        return {
            'session_id': self.session_id,
            'performance': self.performance_monitor.get_performance_summary(),
            'recent_events': self.event_logger.get_events(self.session_id, limit=10)
        }

    def log_icot_event(self, event_type: str, component: str, level: str,
                       message: str, metadata: Dict = None):
        """Log ICoT-specific events."""
        self.event_logger.log_event(
            self.session_id, event_type, component, level, message, metadata
        )


# Global monitor instance
_global_monitor: Optional[ICoTMonitor] = None


def get_monitor() -> ICoTMonitor:
    """Get or create global monitor instance."""
    global _global_monitor
    if _global_monitor is None:
        _global_monitor = ICoTMonitor()
    return _global_monitor


def start_monitoring():
    """Start global monitoring."""
    monitor = get_monitor()
    monitor.start()
    return monitor


def stop_monitoring():
    """Stop global monitoring."""
    global _global_monitor
    if _global_monitor:
        _global_monitor.stop()


if __name__ == "__main__":
    # CLI interface for monitoring
    import argparse

    parser = argparse.ArgumentParser(description="ICoT System Monitor")
    parser.add_argument('--start', action='store_true', help='Start monitoring')
    parser.add_argument('--status', action='store_true', help='Show status')
    parser.add_argument('--logs', action='store_true', help='Show recent logs')
    parser.add_argument('--cleanup', type=int, metavar='DAYS', help='Cleanup logs older than N days')

    args = parser.parse_args()

    monitor = get_monitor()

    if args.start:
        print("Starting ICoT monitoring...")
        monitor.start()
        print("Monitoring started. Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping monitoring...")
            monitor.stop()

    elif args.status:
        status = monitor.get_status()
        print(json.dumps(status, indent=2))

    elif args.logs:
        events = monitor.event_logger.get_events(limit=20)
        for event in events:
            print(f"[{event['level']}] {event['timestamp']}: {event['message']}")

    elif args.cleanup:
        count = monitor.event_logger.cleanup_old_events(args.cleanup)
        print(f"Cleaned up {count} old events")

    else:
        parser.print_help()