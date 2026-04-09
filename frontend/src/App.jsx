import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import {
  LayoutDashboard, Upload, Video, Database,
  Bell, Shield, Activity, Film, Brain
} from 'lucide-react';
import Dashboard from './pages/Dashboard';
import ImageDetect from './pages/ImageDetect';
import LiveStream from './pages/LiveStream';
import VideoDetect from './pages/VideoDetect';
import History from './pages/History';
import ModelTraining from './pages/ModelTraining';
import './index.css';

function Sidebar() {
  const nav = [
    { to: '/', icon: <LayoutDashboard />, label: 'Dashboard' },
    { to: '/detect', icon: <Upload />, label: 'Image Detection' },
    { to: '/video', icon: <Film />, label: 'Video Detection' },
    { to: '/stream', icon: <Video />, label: 'Live Stream' },
    { to: '/training', icon: <Brain />, label: 'Model Training' },
    { to: '/history', icon: <Database />, label: 'History' },
  ];
  return (
    <aside className="sidebar">
      <div className="sidebar-logo">
        <div className="logo-icon">🛡️</div>
        <span>HelmetAI</span>
      </div>
      <nav className="sidebar-nav">
        {nav.map(n => (
          <NavLink key={n.to} to={n.to} end={n.to === '/'} className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}>
            {n.icon} {n.label}
          </NavLink>
        ))}
      </nav>
      <div className="sidebar-footer">
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
          <Activity size={12} /> <span>YOLOv10 Engine</span>
        </div>
        <div style={{ color: 'var(--text-muted)' }}>DIP Project © 2025</div>
      </div>
    </aside>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-shell">
        <Sidebar />
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/detect" element={<ImageDetect />} />
            <Route path="/video" element={<VideoDetect />} />
            <Route path="/stream" element={<LiveStream />} />
            <Route path="/training" element={<ModelTraining />} />
            <Route path="/history" element={<History />} />
          </Routes>
        </main>
      </div>
      <Toaster
        position="top-right"
        toastOptions={{
          style: {
            background: 'var(--bg-card)',
            color: 'var(--text-primary)',
            border: '1px solid var(--border)',
            borderRadius: '12px',
            fontSize: '0.85rem',
          },
        }}
      />
    </BrowserRouter>
  );
}
