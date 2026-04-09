import { useEffect, useState } from 'react';
import {
  AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, Legend
} from 'recharts';
import { Shield, AlertTriangle, CheckCircle, TrendingUp, Bell } from 'lucide-react';

const API = 'http://localhost:8000';

function StatCard({ label, value, sub, icon, gradient, style }) {
  return (
    <div className="stat-card" style={{ '--gradient-bar': gradient, ...style }}>
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value ?? '—'}</div>
      {sub && <div className="stat-sub">{sub}</div>}
      <div className="stat-icon">{icon}</div>
    </div>
  );
}

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [history, setHistory] = useState([]);
  const [alerts, setAlerts] = useState([]);

  useEffect(() => {
    fetchStats();
    fetchHistory();
    const iv = setInterval(fetchStats, 10000);
    return () => clearInterval(iv);
  }, []);

  // WebSocket for real-time violation alerts
  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws/notifications');
    ws.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.type === 'violation') {
        setAlerts(prev => [data, ...prev].slice(0, 10));
      }
    };
    // keep-alive ping
    const ping = setInterval(() => { if (ws.readyState === 1) ws.send('ping'); }, 20000);
    return () => { ws.close(); clearInterval(ping); };
  }, []);

  async function fetchStats() {
    try {
      const res = await fetch(`${API}/api/stats`);
      const d = await res.json();
      setStats(d);
    } catch { /* backend offline */ }
  }

  async function fetchHistory() {
    try {
      const res = await fetch(`${API}/api/detections?limit=50`);
      const d = await res.json();
      setHistory(d);
    } catch { }
  }

  // Build hourly chart data
  const hourlyData = stats
    ? Array.from({ length: 24 }, (_, h) => ({
        hour: `${String(h).padStart(2, '0')}:00`,
        count: stats.hourly_breakdown?.[String(h).padStart(2, '0')] ?? 0,
      }))
    : [];

  const pieData = stats
    ? [
        { name: 'With Helmet', value: stats.with_helmet || 0 },
        { name: 'Without Helmet', value: stats.without_helmet || 0 },
      ]
    : [];

  const PIE_COLORS = ['#10b981', '#ef4444'];

  return (
    <>
      <div className="page-header">
        <h1 className="page-title">Analytics Dashboard</h1>
        <p className="page-subtitle">Real-time helmet detection monitoring &amp; insights</p>
      </div>
      <div className="page-body">

        {/* ── Stat Cards ── */}
        <div className="stats-grid">
          <StatCard
            label="Total Detections"
            value={stats?.total_detections?.toLocaleString() ?? '…'}
            sub="All-time records"
            icon="📊"
            gradient="linear-gradient(90deg, #3b82f6, #6366f1)"
          />
          <StatCard
            label="With Helmet"
            value={stats?.with_helmet?.toLocaleString() ?? '…'}
            sub="Compliant riders"
            icon="✅"
            gradient="linear-gradient(90deg, #10b981, #059669)"
          />
          <StatCard
            label="Violations"
            value={stats?.without_helmet?.toLocaleString() ?? '…'}
            sub="No helmet detected"
            icon="⚠️"
            gradient="linear-gradient(90deg, #ef4444, #dc2626)"
          />
          <StatCard
            label="Compliance Rate"
            value={stats ? `${stats.compliance_rate}%` : '…'}
            sub="Helmet usage rate"
            icon="🛡️"
            gradient="linear-gradient(90deg, #f59e0b, #d97706)"
          />
        </div>

        {/* ── Hourly Activity Chart ── */}
        <div className="grid-3">
          <div className="card">
            <div className="card-title"><TrendingUp size={16} /> Hourly Activity (Last 24h)</div>
            <ResponsiveContainer width="100%" height={240}>
              <AreaChart data={hourlyData} margin={{ top: 0, right: 0, left: -20, bottom: 0 }}>
                <defs>
                  <linearGradient id="grad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <XAxis dataKey="hour" tick={{ fontSize: 10, fill: '#64748b' }} interval={3} />
                <YAxis tick={{ fontSize: 10, fill: '#64748b' }} allowDecimals={false} />
                <Tooltip
                  contentStyle={{ background: '#0f1623', border: '1px solid rgba(99,179,237,0.15)', borderRadius: 10, fontSize: 12 }}
                  labelStyle={{ color: '#94a3b8' }}
                />
                <Area type="monotone" dataKey="count" stroke="#3b82f6" fill="url(#grad)" strokeWidth={2} dot={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* ── Pie chart ── */}
          <div className="card">
            <div className="card-title"><Shield size={16} /> Helmet Compliance</div>
            <ResponsiveContainer width="100%" height={240}>
              <PieChart>
                <Pie data={pieData} cx="50%" cy="50%" innerRadius={60} outerRadius={90}
                  dataKey="value" paddingAngle={4}>
                  {pieData.map((_, i) => <Cell key={i} fill={PIE_COLORS[i]} />)}
                </Pie>
                <Legend iconType="circle" iconSize={10} wrapperStyle={{ fontSize: 12, color: '#94a3b8' }} />
                <Tooltip
                  contentStyle={{ background: '#0f1623', border: '1px solid rgba(99,179,237,0.15)', borderRadius: 10, fontSize: 12 }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* ── Recent Detections + Live Alerts ── */}
        <div className="grid-2">
          <div className="card">
            <div className="card-title"><CheckCircle size={16} /> Recent Detections</div>
            <div className="detection-list">
              {history.length === 0 && <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', textAlign: 'center', padding: '24px 0' }}>No detections yet. Upload an image or start a stream.</div>}
              {history.slice(0, 15).map(d => (
                <div key={d.id} className={`detection-item ${d.object_class?.toLowerCase().includes('without') ? 'violation' : 'safe'}`}>
                  <div>
                    <div className="detection-label">{d.object_class}</div>
                    <div className="detection-time">{d.timestamp ? new Date(d.timestamp + 'Z').toLocaleString() : '—'}</div>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 4 }}>
                    <span className="detection-conf">{(d.confidence * 100).toFixed(1)}%</span>
                    {d.object_class?.toLowerCase().includes('without')
                      ? <span className="badge badge-danger">Violation</span>
                      : <span className="badge badge-success">Safe</span>}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="card-title"><Bell size={16} /> Live Violation Alerts</div>
            {alerts.length === 0 && (
              <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', textAlign: 'center', padding: '32px 0' }}>
                <div style={{ fontSize: '2rem', marginBottom: 8 }}>🔕</div>
                No violations detected yet. Connect to the live stream to begin monitoring.
              </div>
            )}
            {alerts.map((a, i) => (
              <div key={i} className="violation-alert">
                <span className="alert-icon">⚠️</span>
                <div>
                  <div className="alert-title">Helmet Violation Detected</div>
                  <div className="alert-desc">{a.violations?.length} person(s) without helmet detected</div>
                  <div className="alert-time">{new Date(a.timestamp + 'Z').toLocaleTimeString()}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

      </div>
    </>
  );
}
