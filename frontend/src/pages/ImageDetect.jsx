import { useState, useRef, useCallback } from 'react';
import { Upload, Image, AlertCircle, CheckCircle2, X } from 'lucide-react';
import toast from 'react-hot-toast';

const API = 'http://localhost:8000';

export default function ImageDetect() {
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null); // { imageUrl, detections, violations }
  const [preview, setPreview] = useState(null);
  const fileRef = useRef();

  const handleFile = useCallback(async (file) => {
    if (!file || !file.type.startsWith('image/')) {
      toast.error('Please upload a valid image file.');
      return;
    }
    // Show local preview
    const localUrl = URL.createObjectURL(file);
    setPreview(localUrl);
    setResult(null);
    setLoading(true);

    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(`${API}/api/detect/image`, { method: 'POST', body: form });
      if (!res.ok) throw new Error(`Server error: ${res.status}`);

      const detectionsRaw = res.headers.get('X-Detections');
      const detections = detectionsRaw ? JSON.parse(detectionsRaw) : [];
      const violationCount = parseInt(res.headers.get('X-Violation-Count') || '0', 10);

      const blob = await res.blob();
      const annotatedUrl = URL.createObjectURL(blob);

      setResult({ imageUrl: annotatedUrl, detections, violations: violationCount });

      if (violationCount > 0) {
        toast.error(`⚠️ ${violationCount} violation(s) detected!`);
      } else {
        toast.success('✅ All riders wearing helmets!');
      }
    } catch (err) {
      toast.error('Detection failed. Is the backend running?');
      console.error(err);
    } finally {
      setLoading(false);
    }
  }, []);

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    handleFile(file);
  };

  const onInputChange = (e) => handleFile(e.target.files[0]);

  const clearResult = () => {
    setResult(null);
    setPreview(null);
    if (fileRef.current) fileRef.current.value = '';
  };

  return (
    <>
      <div className="page-header">
        <h1 className="page-title">Image Detection</h1>
        <p className="page-subtitle">Upload an image to detect helmet usage with YOLOv10</p>
      </div>
      <div className="page-body">
        <div className="grid-2" style={{ alignItems: 'start' }}>

          {/* ── Upload Panel ── */}
          <div>
            <div className="card" style={{ marginBottom: 16 }}>
              <div className="card-title"><Upload size={16} /> Upload Image</div>

              {!preview ? (
                <div
                  className={`upload-zone${dragging ? ' dragging' : ''}`}
                  onClick={() => fileRef.current?.click()}
                  onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={onDrop}
                >
                  <div className="upload-icon">📷</div>
                  <div className="upload-title">Drop an image here or click to browse</div>
                  <div className="upload-hint">Supports JPG, PNG, WEBP • Max 20MB</div>
                  <input ref={fileRef} type="file" accept="image/*" hidden onChange={onInputChange} />
                </div>
              ) : (
                <div style={{ position: 'relative' }}>
                  <img src={preview} alt="Preview" className="result-image" />
                  <button
                    className="btn btn-secondary btn-sm"
                    style={{ position: 'absolute', top: 8, right: 8 }}
                    onClick={clearResult}
                  >
                    <X size={14} /> Clear
                  </button>
                </div>
              )}
            </div>

            {preview && (
              <button
                className="btn btn-primary"
                style={{ width: '100%' }}
                disabled={loading}
                onClick={() => fileRef.current?.click()}
              >
                {loading ? <span className="loading-text">Analyzing with YOLO...</span> : <><Upload size={16} /> Re-upload Image</>}
              </button>
            )}
          </div>

          {/* ── Result Panel ── */}
          <div>
            {loading && (
              <div className="card" style={{ textAlign: 'center', padding: '48px 24px' }}>
                <div style={{ fontSize: '2.5rem', marginBottom: 12 }}>🔍</div>
                <div className="loading-text" style={{ fontSize: '1rem', fontWeight: 600 }}>Running YOLOv10 Detection…</div>
                <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: 8 }}>This may take a moment on CPU</div>
              </div>
            )}

            {result && (
              <>
                <div className="card" style={{ marginBottom: 16 }}>
                  <div className="card-title"><Image size={16} /> Annotated Result</div>
                  <img src={result.imageUrl} alt="Detection Result" className="result-image" />
                </div>

                <div className="card">
                  <div className="card-title">
                    {result.violations > 0
                      ? <><AlertCircle size={16} color="#ef4444" /> Detection Summary — {result.violations} Violation(s)</>
                      : <><CheckCircle2 size={16} color="#10b981" /> Detection Summary — All Clear</>}
                  </div>

                  {result.detections.length === 0 && (
                    <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>No objects detected. Try another image or check the model.</div>
                  )}

                  <div className="detection-list">
                    {result.detections.map((d, i) => {
                      const isViolation = d.class?.toLowerCase().includes('without') || d.class?.toLowerCase().includes('no');
                      return (
                        <div key={i} className={`detection-item ${isViolation ? 'violation' : 'safe'}`}>
                          <div>
                            <div className="detection-label">{d.class}</div>
                            <div className="detection-time">BBox: [{d.bbox?.map(v => Math.round(v)).join(', ')}]</div>
                          </div>
                          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 4 }}>
                            <span className="detection-conf">{(d.confidence * 100).toFixed(1)}%</span>
                            {isViolation
                              ? <span className="badge badge-danger">Violation</span>
                              : <span className="badge badge-success">Safe</span>}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </>
            )}

            {!result && !loading && (
              <div className="card" style={{ textAlign: 'center', padding: '60px 24px' }}>
                <div style={{ fontSize: '3rem', marginBottom: 12, opacity: 0.3 }}>🛡️</div>
                <div style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>Upload an image to see detection results here</div>
              </div>
            )}
          </div>

        </div>
      </div>
    </>
  );
}
