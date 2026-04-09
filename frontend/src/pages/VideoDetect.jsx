import { useState, useRef, useEffect, useCallback } from 'react';
import { Upload, Film, Square, BarChart3, CheckCircle2, AlertCircle, X } from 'lucide-react';
import toast from 'react-hot-toast';

const API = 'http://localhost:8000';

export default function VideoDetect() {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [score, setScore] = useState({ helmets: 0, noHelmets: 0, frame: 0 });
  const [summary, setSummary] = useState(null); // final results after video ends
  const imgRef = useRef();
  const fileRef = useRef();
  const abortRef = useRef(null);

  // WebSocket for real-time score updates
  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws/notifications');
    ws.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.type === 'video_upload_score') {
        setScore({ helmets: data.helmets, noHelmets: data.no_helmets, frame: data.frame });
      } else if (data.type === 'video_upload_done') {
        setSummary({
          helmets: data.total_helmets,
          noHelmets: data.total_no_helmets,
          frames: data.total_frames,
        });
        setStreaming(false);
        toast.success(`Video processing complete! ${data.total_frames} frames analyzed.`);
      }
    };
    const ping = setInterval(() => { if (ws.readyState === 1) ws.send('ping'); }, 20000);
    return () => { ws.close(); clearInterval(ping); };
  }, []);

  const handleFile = useCallback((file) => {
    if (!file) return;
    const validTypes = ['video/mp4', 'video/avi', 'video/quicktime', 'video/x-matroska', 'video/webm', 'video/x-ms-wmv', 'video/x-flv'];
    const ext = file.name.split('.').pop().toLowerCase();
    const validExts = ['mp4', 'avi', 'mov', 'mkv', 'webm', 'wmv', 'flv'];
    if (!validTypes.includes(file.type) && !validExts.includes(ext)) {
      toast.error('Please upload a valid video file (MP4, AVI, MOV, MKV, WEBM).');
      return;
    }
    setSelectedFile(file);
    setPreview(URL.createObjectURL(file));
    setSummary(null);
    setScore({ helmets: 0, noHelmets: 0, frame: 0 });
  }, []);

  const startDetection = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setStreaming(false);
    setSummary(null);
    setScore({ helmets: 0, noHelmets: 0, frame: 0 });

    try {
      const form = new FormData();
      form.append('file', selectedFile);

      // We upload the video and get back an MJPEG stream
      const res = await fetch(`${API}/api/detect/video`, { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: 'Upload failed' }));
        throw new Error(err.error || `Server error: ${res.status}`);
      }

      // The response is an MJPEG stream - we need to read it as a blob URL for the img tag
      // Instead, we'll use a trick: re-fetch as an img src after the upload is accepted
      // Actually, since the POST itself returns StreamingResponse, we can't set img.src to a POST.
      // We'll use a different approach: read the stream via fetch and render frames to canvas.

      setUploading(false);
      setStreaming(true);

      const reader = res.body.getReader();
      const chunks = [];
      let buffer = new Uint8Array(0);

      const processStream = async () => {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          // Append new data to buffer
          const newBuffer = new Uint8Array(buffer.length + value.length);
          newBuffer.set(buffer);
          newBuffer.set(value, buffer.length);
          buffer = newBuffer;

          // Search for complete JPEG frames in the MJPEG stream
          // JPEG starts with 0xFFD8 and ends with 0xFFD9
          while (true) {
            // Find JPEG start marker
            let startIdx = -1;
            for (let i = 0; i < buffer.length - 1; i++) {
              if (buffer[i] === 0xFF && buffer[i + 1] === 0xD8) {
                startIdx = i;
                break;
              }
            }
            if (startIdx === -1) break;

            // Find JPEG end marker after start
            let endIdx = -1;
            for (let i = startIdx + 2; i < buffer.length - 1; i++) {
              if (buffer[i] === 0xFF && buffer[i + 1] === 0xD9) {
                endIdx = i + 2;
                break;
              }
            }
            if (endIdx === -1) break;

            // Extract complete JPEG
            const jpegData = buffer.slice(startIdx, endIdx);
            buffer = buffer.slice(endIdx);

            // Display the frame
            const blob = new Blob([jpegData], { type: 'image/jpeg' });
            const url = URL.createObjectURL(blob);
            if (imgRef.current) {
              const oldSrc = imgRef.current.src;
              imgRef.current.src = url;
              if (oldSrc && oldSrc.startsWith('blob:')) {
                URL.revokeObjectURL(oldSrc);
              }
            }
          }
        }
        // Stream ended
        setStreaming(false);
      };

      processStream().catch(err => {
        console.error('Stream error:', err);
        setStreaming(false);
      });

    } catch (err) {
      toast.error(err.message || 'Detection failed. Is the backend running?');
      console.error(err);
      setUploading(false);
      setStreaming(false);
    }
  };

  const clearAll = () => {
    setSelectedFile(null);
    setPreview(null);
    setSummary(null);
    setStreaming(false);
    setUploading(false);
    setScore({ helmets: 0, noHelmets: 0, frame: 0 });
    if (imgRef.current) imgRef.current.src = '';
    if (fileRef.current) fileRef.current.value = '';
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    handleFile(e.dataTransfer.files[0]);
  };

  return (
    <>
      <div className="page-header">
        <h1 className="page-title">Video Detection</h1>
        <p className="page-subtitle">Upload a video file to detect helmet usage frame-by-frame with YOLOv10</p>
      </div>
      <div className="page-body">
        <div className="grid-2" style={{ alignItems: 'start' }}>

          {/* ── Upload / Preview Panel ── */}
          <div>
            <div className="card" style={{ marginBottom: 16 }}>
              <div className="card-title"><Film size={16} /> Upload Video</div>

              {!selectedFile ? (
                <div
                  className={`upload-zone${dragging ? ' dragging' : ''}`}
                  onClick={() => fileRef.current?.click()}
                  onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={onDrop}
                >
                  <div className="upload-icon">🎬</div>
                  <div className="upload-title">Drop a video here or click to browse</div>
                  <div className="upload-hint">Supports MP4, AVI, MOV, MKV, WEBM • Max 200MB</div>
                  <input ref={fileRef} type="file" accept="video/*,.mp4,.avi,.mov,.mkv,.webm,.wmv,.flv" hidden onChange={(e) => handleFile(e.target.files[0])} />
                </div>
              ) : !streaming && !uploading ? (
                <div style={{ position: 'relative' }}>
                  <video
                    src={preview}
                    controls
                    style={{ width: '100%', borderRadius: 'var(--radius-sm)', maxHeight: 400, background: '#000' }}
                  />
                  <button
                    className="btn btn-secondary btn-sm"
                    style={{ position: 'absolute', top: 8, right: 8 }}
                    onClick={clearAll}
                  >
                    <X size={14} /> Clear
                  </button>
                </div>
              ) : (
                <div style={{ position: 'relative' }}>
                  <img
                    ref={imgRef}
                    alt="Detection Stream"
                    style={{
                      width: '100%',
                      borderRadius: 'var(--radius-sm)',
                      minHeight: 280,
                      background: '#000',
                      display: 'block',
                    }}
                  />
                  {streaming && (
                    <div className="stream-status">
                      <div className="pulse-dot" /> PROCESSING
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Action Buttons */}
            {selectedFile && !streaming && !uploading && (
              <div style={{ display: 'flex', gap: 12 }}>
                <button
                  className="btn btn-primary"
                  style={{ flex: 1 }}
                  onClick={startDetection}
                >
                  <Upload size={16} /> Run Detection
                </button>
                <button
                  className="btn btn-secondary"
                  onClick={() => fileRef.current?.click()}
                >
                  <Film size={16} /> Change Video
                </button>
                <input ref={fileRef} type="file" accept="video/*,.mp4,.avi,.mov,.mkv,.webm,.wmv,.flv" hidden onChange={(e) => handleFile(e.target.files[0])} />
              </div>
            )}

            {uploading && (
              <div className="card" style={{ textAlign: 'center', padding: '32px 24px', marginTop: 16 }}>
                <div style={{ fontSize: '2rem', marginBottom: 8 }}>📤</div>
                <div className="loading-text" style={{ fontSize: '0.95rem', fontWeight: 600 }}>Uploading video to server…</div>
                <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', marginTop: 6 }}>This may take a moment for large files</div>
              </div>
            )}
          </div>

          {/* ── Results Panel ── */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

            {/* File Info */}
            {selectedFile && (
              <div className="card">
                <div className="card-title"><Film size={16} /> File Info</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {[
                    { label: 'Filename', value: selectedFile.name },
                    { label: 'Size', value: `${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB` },
                    { label: 'Type', value: selectedFile.type || selectedFile.name.split('.').pop().toUpperCase() },
                    { label: 'Status', value: streaming ? '🔄 Processing' : uploading ? '📤 Uploading' : summary ? '✅ Complete' : '📁 Ready' },
                  ].map(({ label, value }) => (
                    <div key={label} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', borderBottom: '1px solid var(--border)', paddingBottom: 8 }}>
                      <span style={{ color: 'var(--text-muted)' }}>{label}</span>
                      <span style={{ color: 'var(--text-primary)', fontWeight: 500, maxWidth: '60%', textAlign: 'right', wordBreak: 'break-all' }}>{value}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Live Score */}
            {(streaming || summary) && (
              <div className="card" style={{ background: 'rgba(59, 130, 246, 0.05)', borderColor: 'rgba(59, 130, 246, 0.2)' }}>
                <div className="card-title" style={{ color: '#3b82f6' }}>
                  <BarChart3 size={16} /> {summary ? 'Final Results' : 'Live Detection Score'}
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 10 }}>
                  <div style={{ textAlign: 'center', flex: 1, borderRight: '1px solid var(--border)' }}>
                    <div style={{ fontSize: '1.8rem', fontWeight: 700, color: '#10b981' }}>
                      {/* {summary ? summary.helmets : score.helmets} */}
                      {score.helmets}
                    </div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.5px' }}>With Helmet</div>
                  </div>
                  <div style={{ textAlign: 'center', flex: 1, borderRight: '1px solid var(--border)' }}>
                    <div style={{ fontSize: '1.8rem', fontWeight: 700, color: '#ef4444' }}>
                      {score.noHelmets}
                      {/* {summary ? summary.noHelmets : score.noHelmets} */}
                    </div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Without Helmet</div>
                  </div>
                  <div style={{ textAlign: 'center', flex: 1 }}>
                    <div style={{ fontSize: '1.8rem', fontWeight: 700, color: '#8b5cf6' }}>
                      {summary ? summary.frames : score.frame}
                    </div>
                    <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Frames</div>
                  </div>
                </div>

                {/* Compliance bar */}
                {(summary || score.helmets + score.noHelmets > 0) && (() => {
                  const h = summary ? summary.helmets : score.helmets;
                  const n = summary ? summary.noHelmets : score.noHelmets;
                  const total = h + n;
                  const pct = total > 0 ? Math.round((h / total) * 100) : 0;
                  return (
                    <div style={{ marginTop: 16 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', marginBottom: 6 }}>
                        <span style={{ color: 'var(--text-muted)' }}>Compliance Rate</span>
                        <span style={{ fontWeight: 600, color: pct >= 80 ? '#10b981' : pct >= 50 ? '#f59e0b' : '#ef4444' }}>{pct}%</span>
                      </div>
                      <div style={{ height: 8, background: 'var(--bg-secondary)', borderRadius: 4, overflow: 'hidden' }}>
                        <div style={{
                          height: '100%',
                          width: `${pct}%`,
                          background: pct >= 80 ? 'linear-gradient(90deg, #10b981, #34d399)' : pct >= 50 ? 'linear-gradient(90deg, #f59e0b, #fbbf24)' : 'linear-gradient(90deg, #ef4444, #f87171)',
                          borderRadius: 4,
                          transition: 'width 0.5s ease',
                        }} />
                      </div>
                    </div>
                  );
                })()}
              </div>
            )}

            {/* Summary verdict */}
            {summary && (
              <div className="card" style={{
                background: summary.noHelmets > 0 ? 'rgba(239,68,68,0.05)' : 'rgba(16,185,129,0.05)',
                borderColor: summary.noHelmets > 0 ? 'rgba(239,68,68,0.2)' : 'rgba(16,185,129,0.2)',
              }}>
                <div className="card-title" style={{ color: summary.noHelmets > 0 ? '#ef4444' : '#10b981' }}>
                  {summary.noHelmets > 0
                    ? <><AlertCircle size={16} /> Violations Detected</>
                    : <><CheckCircle2 size={16} /> All Clear</>}
                </div>
                <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                  {summary.noHelmets > 0
                    ? `Detected ${summary.noHelmets} instance(s) without helmet across ${summary.frames} frames. Immediate action recommended.`
                    : `All ${summary.helmets} detection(s) across ${summary.frames} frames show proper helmet usage. Great compliance!`}
                </div>
              </div>
            )}

            {/* Placeholder when nothing is selected */}
            {!selectedFile && (
              <div className="card" style={{ textAlign: 'center', padding: '60px 24px' }}>
                <div style={{ fontSize: '3rem', marginBottom: 12, opacity: 0.3 }}>🎬</div>
                <div style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>Upload a video to see detection results here</div>
              </div>
            )}
          </div>

        </div>
      </div>
    </>
  );
}
