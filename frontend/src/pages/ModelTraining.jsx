import { useState, useEffect } from 'react';
import { Brain, Play, BarChart2, Shield, Settings, Server, CheckCircle, AlertCircle, RefreshCw } from 'lucide-react';
import toast from 'react-hot-toast';

const API = 'http://localhost:8000';

export default function ModelTraining() {
  const [config, setConfig] = useState({
    api_key: '',
    workspace: '',
    project: '',
    version: 1,
    epochs: 5
  });
  const [status, setStatus] = useState('idle'); // idle, running, completed, failed
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    checkStatus();
    const iv = setInterval(checkStatus, 5000);
    return () => clearInterval(iv);
  }, []);

  async function checkStatus() {
    try {
      const res = await fetch(`${API}/api/train/status`);
      const data = await res.json();
      setStatus(data.status);
    } catch (e) {
      console.error('Failed to check status', e);
    }
  }

  const handleStart = async () => {
    if (!config.api_key || !config.workspace || !config.project) {
        toast.error('Please fill in all Roboflow credentials');
        return;
    }
    setLoading(true);
    try {
      const res = await fetch(`${API}/api/train/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config)
      });
      const data = await res.json();
      if (data.status === 'success') {
        toast.success('Training started securely in the background');
        setStatus('running');
      } else {
        toast.error(data.message);
      }
    } catch (e) {
      toast.error('Failed to connect to backend');
    } finally {
      setLoading(false);
    }
  };

  const handleEvaluate = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API}/api/evaluate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_path: 'best.pt', data_yaml: `helmet-detection-${config.version}/data.yaml` })
      });
      const data = await res.json();
      if (data.status === 'success') {
        setReport(data.report);
        toast.success('Evaluation complete');
      } else {
        toast.error(data.message);
      }
    } catch (e) {
      toast.error('Failed to run evaluation');
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <div className="page-header">
        <h1 className="page-title">Model Intelligence & Training</h1>
        <p className="page-subtitle">Fine-tune your YOLOv11 model on custom datasets to improve detection accuracy</p>
      </div>

      <div className="page-body">
        <div className="grid-2">
          
          {/* Configuration Panel */}
          <div className="card">
            <div className="card-title"><Settings size={16} /> Training Configuration</div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16, marginTop: 10 }}>
              <div className="input-group">
                <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 4, display: 'block' }}>Roboflow API Key</label>
                <input 
                  type="password" 
                  className="input-field" 
                  placeholder="Enter your API Key..." 
                  value={config.api_key}
                  onChange={e => setConfig({...config, api_key: e.target.value})}
                  style={{ width: '100%', padding: '10px', borderRadius: 8, background: 'var(--bg-secondary)', border: '1px solid var(--border)', color: 'white' }}
                />
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                <div className="input-group">
                  <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 4, display: 'block' }}>Workspace</label>
                  <input 
                    type="text" 
                    className="input-field" 
                    placeholder="e.g. my-org" 
                    value={config.workspace}
                    onChange={e => setConfig({...config, workspace: e.target.value})}
                    style={{ width: '100%', padding: '10px', borderRadius: 8, background: 'var(--bg-secondary)', border: '1px solid var(--border)', color: 'white' }}
                  />
                </div>
                <div className="input-group">
                  <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 4, display: 'block' }}>Project ID</label>
                  <input 
                    type="text" 
                    className="input-field" 
                    placeholder="e.g. helmet-detect" 
                    value={config.project}
                    onChange={e => setConfig({...config, project: e.target.value})}
                    style={{ width: '100%', padding: '10px', borderRadius: 8, background: 'var(--bg-secondary)', border: '1px solid var(--border)', color: 'white' }}
                  />
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                <div className="input-group">
                  <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 4, display: 'block' }}>Version</label>
                  <input 
                    type="number" 
                    className="input-field" 
                    value={config.version}
                    onChange={e => setConfig({...config, version: parseInt(e.target.value)})}
                    style={{ width: '100%', padding: '10px', borderRadius: 8, background: 'var(--bg-secondary)', border: '1px solid var(--border)', color: 'white' }}
                  />
                </div>
                <div className="input-group">
                  <label style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 4, display: 'block' }}>Epochs</label>
                  <input 
                    type="number" 
                    className="input-field" 
                    value={config.epochs}
                    onChange={e => setConfig({...config, epochs: parseInt(e.target.value)})}
                    style={{ width: '100%', padding: '10px', borderRadius: 8, background: 'var(--bg-secondary)', border: '1px solid var(--border)', color: 'white' }}
                  />
                </div>
              </div>

              <button 
                className="btn btn-primary" 
                style={{ width: '100%', marginTop: 8 }} 
                onClick={handleStart}
                disabled={status === 'running' || loading}
              >
                {status === 'running' ? <><RefreshCw size={16} className="spin" /> Training in Progress...</> : <><Play size={16} /> Start Training</>}
              </button>
            </div>
          </div>

          {/* Status Panel */}
          <div className="card">
            <div className="card-title"><Server size={16} /> Device & Process Status</div>
            <div style={{ marginTop: 20, textAlign: 'center' }}>
              <div style={{ 
                width: 80, height: 80, borderRadius: '50%', background: 'rgba(59, 130, 246, 0.1)', 
                display: 'flex', alignItems: 'center', justifyContent: 'center', margin: '0 auto 16px',
                border: '2px solid rgba(59, 130, 246, 0.3)'
              }}>
                <Brain size={40} color="#3b82f6" fill="rgba(59, 130, 246, 0.2)" />
              </div>
              <div style={{ fontWeight: 700, fontSize: '1.2rem', color: 'white', textTransform: 'capitalize' }}>{status}</div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: 4 }}>
                {status === 'running' ? 'Training on CPU. This may take some time.' : 'Ready to start new session'}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginTop: 24 }}>
                <div style={{ background: 'var(--bg-secondary)', padding: '16px', borderRadius: 12, border: '1px solid var(--border)' }}>
                    <div style={{ fontSize: '1.5rem', fontWeight: 800, color: '#10b981' }}>CPU</div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Compute Engine</div>
                </div>
                <div style={{ background: 'var(--bg-secondary)', padding: '16px', borderRadius: 12, border: '1px solid var(--border)' }}>
                    <div style={{ fontSize: '1.5rem', fontWeight: 800, color: '#8b5cf6' }}>YOLO11</div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Architecture</div>
                </div>
              </div>
            </div>
          </div>

        </div>

        {/* Benchmarks & Reports */}
        <div className="card" style={{ marginTop: 20 }}>
            <div className="card-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}><BarChart2 size={16} /> Performance Benchmarks</div>
                <button 
                  className="btn btn-secondary btn-sm" 
                  onClick={handleEvaluate}
                  disabled={loading || status === 'running'}
                >
                    <Shield size={14} /> Run Validation
                </button>
            </div>

            {report ? (
                <div className="stats-grid" style={{ marginTop: 20 }}>
                    <div style={{ textAlign: 'center' }}>
                        <div style={{ fontSize: '2rem', fontWeight: 800, color: '#3b82f6' }}>
                          {(report.precision * 100 || 0).toFixed(1)}%
                        </div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Precision</div>
                    </div>
                    <div style={{ textAlign: 'center' }}>
                        <div style={{ fontSize: '2rem', fontWeight: 800, color: '#10b981' }}>
                          {(report.recall * 100 || 0).toFixed(1)}%
                        </div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>Recall</div>
                    </div>
                    <div style={{ textAlign: 'center' }}>
                        <div style={{ fontSize: '2rem', fontWeight: 800, color: '#f59e0b' }}>
                          {(report.mAP50 * 100 || 0).toFixed(1)}%
                        </div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>mAP@50</div>
                    </div>
                    <div style={{ textAlign: 'center' }}>
                        <div style={{ fontSize: '2rem', fontWeight: 800, color: '#ef4444' }}>
                          {(report.mAP50_95 * 100 || 0).toFixed(1)}%
                        </div>
                        <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>mAP@50-95</div>
                    </div>
                </div>
            ) : (
                <div style={{ textAlign: 'center', padding: '40px 0', color: 'var(--text-muted)' }}>
                    <div style={{ fontSize: '3rem', marginBottom: 12, opacity: 0.2 }}>🔍</div>
                    <div style={{ fontSize: '0.9rem' }}>Run validation to see model performance metrics</div>
                </div>
            )}
        </div>

        {/* Setup Guide & Tips */}
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.5fr) 1fr', gap: 20, marginTop: 20 }}>
            <div className="card" style={{ background: 'rgba(59, 130, 246, 0.05)', borderColor: 'rgba(59, 130, 246, 0.2)' }}>
                <div className="card-title" style={{ color: '#3b82f6' }}><Shield size={16} /> Setup Guide: Getting Roboflow Credentials</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 12 }}>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                    Follow these steps to link your dataset:
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    {[
                      { step: '1', title: 'API Key', desc: 'Go to Roboflow Settings > Workspaces > Roboflow API to get your Private API Key.' },
                      { step: '2', title: 'Workspace', desc: 'Find the slug in your URL: app.roboflow.com/WORKSPACE_ID/project-name' },
                      { step: '3', title: 'Project ID', desc: 'Find the project slug in your URL: app.roboflow.com/workspace/PROJECT_ID' },
                    ].map(s => (
                      <div key={s.step} style={{ display: 'flex', gap: 12 }}>
                        <div style={{ 
                          width: 20, height: 20, borderRadius: '50%', background: '#3b82f6', color: 'white', 
                          display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '0.7rem', fontWeight: 700, flexShrink: 0 
                        }}>{s.step}</div>
                        <div>
                          <div style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-primary)' }}>{s.title}</div>
                          <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{s.desc}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                  <div style={{ marginTop: 8, padding: '10px', background: 'rgba(59, 130, 246, 0.1)', borderRadius: 8, fontSize: '0.75rem', borderLeft: '3px solid #3b82f6' }}>
                    <b>Public Dataset:</b> If you don't have one, try using Workspace: <code>roboflow-sh6dl</code> and Project: <code>helmet-detection-6m1i4</code>.
                  </div>
                </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
              <div className="card" style={{ background: 'rgba(16, 185, 129, 0.05)', borderColor: 'rgba(16, 185, 129, 0.2)', flex: 1 }}>
                  <div className="card-title" style={{ color: '#10b981' }}><CheckCircle size={16} /> Best Practices</div>
                  <ul style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', paddingLeft: 20, marginTop: 8, lineHeight: 1.6 }}>
                      <li>Use a diverse dataset with various lighting.</li>
                      <li>For CPU, keep epochs between 5-10.</li>
                      <li>Validate after every training session.</li>
                  </ul>
              </div>
              <div className="card" style={{ background: 'rgba(245, 158, 11, 0.05)', borderColor: 'rgba(245, 158, 11, 0.2)', flex: 1 }}>
                  <div className="card-title" style={{ color: '#f59e0b' }}><AlertCircle size={16} /> Training Note</div>
                  <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: 8, lineHeight: 1.6 }}>
                      CPU training is slow. For large datasets, use a GPU-accelerated environment (like Colab).
                  </div>
              </div>
            </div>
        </div>
      </div>
    </>
  );
}
