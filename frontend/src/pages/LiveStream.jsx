import { useState, useRef, useEffect } from 'react';
import { Video, Square, Radio, AlertTriangle } from 'lucide-react';

const API = 'http://localhost:8000';

export default function LiveStream() {
  const [streaming, setStreaming] = useState(false);
  const [source, setSource] = useState('0');
  const [alerts, setAlerts] = useState([]);
  const [videoScore, setVideoScore] = useState({ helmets: 0, noHelmets: 0 });
  const imgRef = useRef();

  // WebSocket for real-time violation alerts while streaming
  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws/notifications');
    ws.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.type === 'violation') {
        setAlerts(prev => [data, ...prev].slice(0, 5));
      } else if (data.type === 'video_score') {
        setVideoScore({ helmets: data.helmets, noHelmets: data.no_helmets });
      }
    };
    const ping = setInterval(() => { if (ws.readyState === 1) ws.send('ping'); }, 20000);
    return () => { ws.close(); clearInterval(ping); };
  }, []);

  const startStream = () => {
    if (imgRef.current) {
      const url = `${API}/api/stream/video?source=${encodeURIComponent(source)}&_=${Date.now()}`;
      imgRef.current.src = url;
    }
    setStreaming(true);
  };

  const stopStream = () => {
    if (imgRef.current) imgRef.current.src = '';
    setStreaming(false);
    setVideoScore({ helmets: 0, noHelmets: 0 });
  };

  return (
    <>
      <div className="page-header">
        <h1 className="page-title">Live Stream</h1>
        <p className="page-subtitle">Real-time webcam or video file helmet detection via MJPEG</p>
      </div>
      <div className="page-body">

        {/* Controls */}
        <div className="card" style={{ marginBottom: 20, display: 'flex', alignItems: 'center', gap: 16, flexWrap: 'wrap' }}>
          <div style={{ flex: 1, minWidth: 200 }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: 6, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.8px' }}>Video Source</div>
            <input
              type="text"
              value={source}
              onChange={e => setSource(e.target.value)}
              placeholder="0 for webcam, or path to video file"
              disabled={streaming}
              style={{
                width: '100%', padding: '9px 14px',
                background: 'var(--bg-secondary)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-sm)',
                color: 'var(--text-primary)',
                fontSize: '0.875rem',
                outline: 'none',
                fontFamily: 'inherit',
              }}
            />
          </div>
          {!streaming
            ? <button className="btn btn-primary" onClick={startStream} style={{ whiteSpace: 'nowrap' }}><Video size={16} /> Start Stream</button>
            : <button className="btn btn-danger" onClick={stopStream} style={{ whiteSpace: 'nowrap' }}><Square size={16} /> Stop Stream</button>}
        </div>

        <div className="grid-3" style={{ alignItems: 'start' }}>
          {/* Stream Feed */}
          <div className="stream-container">
            <img
              ref={imgRef}
              alt="MJPEG Stream"
              className="stream-img"
              style={{ display: streaming ? 'block' : 'none' }}
              onError={() => setStreaming(false)}
            />
            {!streaming && (
              <div className="stream-placeholder">
                <Video />
                <div style={{ marginTop: 8, fontSize: '0.875rem' }}>Stream is offline</div>
                <div style={{ fontSize: '0.78rem', marginTop: 4 }}>Configure a source and click Start</div>
              </div>
            )}
            {streaming && (
              <div className="stream-status">
                <div className="pulse-dot" /> LIVE
              </div>
            )}
          </div>

          {/* Info panel */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="card">
              <div className="card-title"><Radio size={16} /> Stream Info</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                {[
                  { label: 'Model', value: 'best.pt (YOLOv10)' },
                  { label: 'Protocol', value: 'MJPEG over HTTP' },
                  { label: 'Backend', value: 'FastAPI + Uvicorn' },
                  { label: 'Status', value: streaming ? '🟢 Live' : '🔴 Offline' },
                  { label: 'Source', value: source || '—' },
                ].map(({ label, value }) => (
                  <div key={label} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', borderBottom: '1px solid var(--border)', paddingBottom: 10 }}>
                    <span style={{ color: 'var(--text-muted)' }}>{label}</span>
                    <span style={{ color: 'var(--text-primary)', fontWeight: 500 }}>{value}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="card" style={{ background: 'rgba(59, 130, 246, 0.05)', borderColor: 'rgba(59, 130, 246, 0.2)' }}>
              <div className="card-title" style={{ color: '#3b82f6' }}>📊 Video Score Section</div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 10 }}>
                <div style={{ textAlign: 'center', flex: 1, borderRight: '1px solid var(--border)' }}>
                  <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#10b981' }}>{streaming ? videoScore.helmets : '-'}</div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>With Helmet</div>
                </div>
                <div style={{ textAlign: 'center', flex: 1 }}>
                  <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#ef4444' }}>{streaming ? videoScore.noHelmets : '-'}</div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>No Helmet</div>
                </div>
              </div>
            </div>

            <div className="card" style={{ background: 'rgba(239,68,68,0.05)', borderColor: 'rgba(239,68,68,0.2)' }}>
              <div className="card-title" style={{ color: '#ef4444' }}><AlertTriangle size={16} /> Live Violations</div>
              {alerts.length === 0 ? (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', padding: '10px 0' }}>
                  No recent violations.
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {alerts.map((a, i) => (
                     <div key={i} style={{ fontSize: '0.8rem', background: '#fff', padding: '8px', borderRadius: 4, borderLeft: '3px solid #ef4444' }}>
                        <div style={{ fontWeight: 600, color: '#ef4444' }}>Violation Detected</div>
                        <div style={{ color: '#475569' }}>{a.violations?.length} person(s) without helmet</div>
                        <div style={{ color: '#94a3b8', fontSize: '0.7rem' }}>{new Date(a.timestamp + 'Z').toLocaleTimeString()}</div>
                     </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>

      </div>
    </>
  );
}
