import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { createRoot } from 'react-dom/client';
import { artifactUrl, cancel, getScene, listJobs, pending, submit } from './api';
import type { Job, Scene } from './api';
import type { Mode, Viewer } from './viewer';
import './styles.css';

const modes: { id: Mode; label: string }[] = [
  { id: 'gaussians', label: 'Gaussians' },
  { id: 'points', label: 'Points' },
  { id: 'combined', label: 'Observed + inferred' },
  { id: 'inferred', label: 'Inferred' },
  { id: 'occupancy', label: 'Occupancy' },
  { id: 'unknown', label: 'Unknown' },
  { id: 'support', label: 'View support' },
];

const stages: Record<string, string> = {
  decode: 'Preparing input frames',
  select: 'Selecting keyframes',
  geometry: 'Estimating depth and poses',
  fusion: 'Fusing consistent depth',
  visibility: 'Tracing visibility',
  completion: 'Fitting structural planes',
  gaussians: 'Building Gaussians',
  export: 'Exporting scene',
};

type MediaPreflight =
  | { kind: 'loading' }
  | { kind: 'video'; width: number; height: number; duration: number; sizeBytes: number }
  | { kind: 'photos'; sizes: { width: number; height: number }[]; sizeBytes: number }
  | { kind: 'error'; message: string };

const MAX_VIDEO_SECONDS = 600;
const MAX_UPLOAD_BYTES = 1024 * 1024 * 1024;
const MIN_PHOTOS = 2;
const MAX_PHOTOS = 40;

function durationLabel(seconds: number) {
  const minutes = Math.floor(seconds / 60);
  const remainder = Math.round(seconds % 60);
  return minutes > 0 ? `${minutes}m ${remainder}s` : `${remainder}s`;
}

const artifactLabels: Record<string, string> = {
  'observed.gaussian.ply': 'Gaussian PLY',
  'observed.ply': 'Point cloud PLY',
  'inferred.glb': 'Inferred mesh GLB',
  'occupancy.npz': 'Voxel evidence NPZ',
  'observations.npz': 'Depth and cameras NPZ',
};

function message(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

function Status({ job }: { job: Job }) {
  const text = job.cancel_requested && job.state === 'running' ? 'Cancelling'
    : job.state === 'running' ? stages[job.stage ?? ''] ?? 'Starting worker'
    : job.state;
  return <span className="job-status" data-state={job.state}><i />{text}</span>;
}

function Viewport({ id, scene }: { id: string; scene: Scene }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const instance = useRef<Viewer>(null);
  const [mode, setMode] = useState<Mode>('gaussians');
  const [path, setPath] = useState(true);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [error, setError] = useState('');
  const supported = (candidate: Mode) => {
    if (candidate === 'gaussians') return 'observed.gaussian.ply' in scene.artifacts;
    if (candidate === 'points' || candidate === 'combined') return 'observed.ply' in scene.artifacts;
    if (candidate === 'inferred') return 'inferred.glb' in scene.artifacts;
    if (candidate === 'support') return 'point-support.bin' in scene.artifacts;
    return 'occupancy.bin' in scene.artifacts;
  };
  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    let disposed = false;
    let viewer: Viewer | undefined;
    void import('./viewer').then(async ({ Viewer }) => {
      if (disposed) return;
      viewer = new Viewer(element, scene);
      instance.current = viewer;
      await viewer.load(id, scene);
      if (!disposed) setStatus('ready');
    }).catch((cause: unknown) => {
      if (!disposed) {
        setError(message(cause));
        setStatus('error');
      }
    });
    return () => {
      disposed = true;
      instance.current = null;
      viewer?.destroy();
    };
  }, [id, scene]);
  useEffect(() => {
    instance.current?.setMode(mode, path);
  }, [mode, path, status]);

  const diagnostic = mode === 'combined' || mode === 'inferred' || mode === 'occupancy';
  return (
    <section className="viewport" aria-label="Scene viewport">
      <div className="viewport-toolbar">
        <div className="modes" aria-label="Visualization mode">
          {modes.map((item) => (
            <button key={item.id} type="button" disabled={!supported(item.id) || status !== 'ready'}
              aria-pressed={item.id === mode} onClick={() => setMode(item.id)}>{item.label}</button>
          ))}
        </div>
        <button className="reset" type="button" onClick={() => instance.current?.reset()}
          disabled={status !== 'ready'}>Reset view</button>
      </div>
      <canvas ref={canvas} tabIndex={0} aria-label="Interactive 3D scene" data-status={status} data-mode={mode} />
      {status !== 'ready' && (
        <div className="viewport-message" role={status === 'error' ? 'alert' : 'status'}>
          <strong>{status === 'error' ? 'Viewer error' : 'Loading scene'}</strong>
          {status === 'error' && <span>{error}</span>}
        </div>
      )}
      <div className="viewport-footer">
        <div className="legend">
          {diagnostic && <><span><i className="observed" />Observed</span><span><i className="inferred" />Inferred</span></>}
          {mode === 'unknown' && <span><i className="unknown" />Unknown</span>}
          {mode === 'support' && <span>Color by agreeing camera views</span>}
        </div>
        <label className="trajectory"><input type="checkbox" checked={path} onChange={(event) => setPath(event.target.checked)} />Camera path</label>
      </div>
    </section>
  );
}

function Capture({ onQueued }: { onQueued: (job: Job) => void }) {
  const [profile, setProfile] = useState('low-vram');
  const [keyframes, setKeyframes] = useState(8);
  const [resolution, setResolution] = useState(252);
  const [optimizationSteps, setOptimizationSteps] = useState(0);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [preflight, setPreflight] = useState<MediaPreflight>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!selectedFiles.length) {
      setPreflight(undefined);
      return;
    }
    setPreflight({ kind: 'loading' });
    let cancelled = false;
    const sizeBytes = selectedFiles.reduce((total, file) => total + file.size, 0);
    const videos = selectedFiles.filter((file) => /\.(mp4|mov)$/i.test(file.name));
    const photos = selectedFiles.filter((file) => /\.(jpe?g|png|webp)$/i.test(file.name));
    if (videos.length === 1 && selectedFiles.length === 1) {
      const url = URL.createObjectURL(videos[0]);
      const media = document.createElement('video');
      const onLoaded = () => {
        if (!cancelled) setPreflight({
          kind: 'video', width: media.videoWidth, height: media.videoHeight,
          duration: media.duration, sizeBytes,
        });
      };
      const onError = () => {
        if (!cancelled) setPreflight({ kind: 'error', message: 'Could not read this video. Try an MP4 or MOV file.' });
      };
      media.preload = 'metadata';
      media.addEventListener('loadedmetadata', onLoaded, { once: true });
      media.addEventListener('error', onError, { once: true });
      media.src = url;
      return () => {
        cancelled = true;
        media.removeEventListener('loadedmetadata', onLoaded);
        media.removeEventListener('error', onError);
        media.removeAttribute('src');
        media.load();
        URL.revokeObjectURL(url);
      };
    }
    if (photos.length === selectedFiles.length) {
      const urls = photos.map((file) => URL.createObjectURL(file));
      void Promise.all(urls.map((url) => new Promise<{ width: number; height: number }>((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight });
        image.onerror = () => reject(new Error('Could not read one of these photos.'));
        image.src = url;
      }))).then((sizes) => {
        if (!cancelled) setPreflight({ kind: 'photos', sizes, sizeBytes });
      }).catch((cause: unknown) => {
        if (!cancelled) setPreflight({
          kind: 'error', message: cause instanceof Error ? cause.message : 'Could not read these photos.',
        });
      });
      return () => {
        cancelled = true;
        urls.forEach((url) => URL.revokeObjectURL(url));
      };
    }
    setPreflight({ kind: 'error', message: 'Choose one video or a photo set, not a mixture.' });
    return () => {
      cancelled = true;
    };
  }, [selectedFiles]);

  function changeProfile(value: string) {
    setProfile(value);
    if (value === 'low-vram') {
      setKeyframes(8);
      setResolution(252);
      setOptimizationSteps(0);
    } else if (value === 'high-detail') {
      setKeyframes(20);
      setResolution(560);
      setOptimizationSteps(120);
    } else {
      setKeyframes(10);
      setResolution(420);
      setOptimizationSteps(0);
    }
  }

  async function enqueue(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const body = new FormData(form);
    const uploads = body.getAll('media').filter((entry): entry is File => typeof entry !== 'string');
    body.delete('media');
    if (preflight?.kind === 'video') body.append('video', uploads[0]);
    if (preflight?.kind === 'photos') uploads.forEach((file) => body.append('photos', file));
    const completion = body.get('complete') === 'on';
    body.delete('complete');
    body.set('completion', completion ? 'architectural' : 'none');
    setError('');
    setBusy(true);
    try {
      onQueued(await submit(body));
    } catch (cause) {
      setError(message(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h2>New reconstruction</h2>
      <form onSubmit={(event) => void enqueue(event)}>
        <label className="upload">
          <span className="upload-icon" aria-hidden="true">↑</span>
          <span><strong>{selectedFiles.length === 0 ? 'Choose video or photos'
            : selectedFiles.length === 1 ? selectedFiles[0].name : `${selectedFiles.length} photos selected`}</strong>
            <small>MP4/MOV up to 10 minutes · 2–40 JPG, PNG, or WebP photos · 1 GiB total</small></span>
          <input aria-label="Choose video or photos" type="file" name="media" multiple
            accept=".mp4,.mov,.jpg,.jpeg,.png,.webp,video/mp4,video/quicktime,image/jpeg,image/png,image/webp"
            required onChange={(event) => setSelectedFiles(Array.from(event.target.files ?? []))} />
        </label>
        {preflight?.kind === 'loading' && <p className="preflight" role="status">Reading media details…</p>}
        {preflight?.kind === 'error' && <p className="preflight error" role="alert">{preflight.message}</p>}
        {preflight?.kind === 'video' && (
          <div className="preflight" data-testid="video-preflight" role="status">
            <strong>Video preflight</strong>
            <span>{durationLabel(preflight.duration)} · {preflight.width} × {preflight.height} · {(preflight.sizeBytes / (1024 * 1024)).toFixed(1)} MiB</span>
            {(preflight.duration > MAX_VIDEO_SECONDS || preflight.sizeBytes > MAX_UPLOAD_BYTES)
              ? <span className="error">This video is over Outframe’s current limit.</span>
              : <span>Outframe will correct display rotation, scan sharp overlapping frames, and prepare them for reconstruction. Your original video stays unchanged.</span>}
          </div>
        )}
        {preflight?.kind === 'photos' && (
          <div className="preflight" data-testid="photo-preflight" role="status">
            <strong>Photo preflight</strong>
            <span>{preflight.sizes.length} photos · {preflight.sizes.map(({ width, height }) => `${width} × ${height}`).join(', ')} · {(preflight.sizeBytes / (1024 * 1024)).toFixed(1)} MiB</span>
            {preflight.sizes.length < MIN_PHOTOS
              ? <span className="error">Choose at least two overlapping photos with some camera movement.</span>
              : preflight.sizes.length > MAX_PHOTOS || preflight.sizeBytes > MAX_UPLOAD_BYTES
                ? <span className="error">This photo set is over Outframe’s current limit.</span>
                : <span>Outframe will check sharpness and overlap before reconstruction. Keep the photos from one camera path; originals stay unchanged.</span>}
          </div>
        )}
        <label className="field"><span>Profile</span>
          <select name="profile" value={profile} onChange={(event) => changeProfile(event.target.value)}>
            <option value="low-vram">Low VRAM</option><option value="default">Standard</option>
            <option value="high-detail">High detail · NVIDIA GPU</option>
          </select>
        </label>
        <div className="split-fields">
          <label className="field"><span>Keyframes</span>
            <input type="number" name="keyframes" min="2" max="20" required
              value={keyframes} onChange={(event) => setKeyframes(event.target.valueAsNumber || 0)} />
          </label>
          <label className="field"><span>Resolution</span>
          <select name="resolution" value={resolution} onChange={(event) => setResolution(Number(event.target.value))}>
            <option value="196">196 px</option><option value="252">252 px</option>
            <option value="336">336 px</option><option value="420">420 px</option><option value="504">504 px</option>
            <option value="560">560 px</option>
            </select>
          </label>
        </div>
        <label className="field"><span>Gaussian detail</span>
          <select name="optimization_steps" value={optimizationSteps} onChange={(event) => setOptimizationSteps(Number(event.target.value))}>
            <option value="0">Quick preview</option>
            <option value="120">Refined (NVIDIA GPU)</option>
          </select>
        </label>
        <label className="check"><input type="checkbox" name="complete" defaultChecked />Architectural completion</label>
        {error && <div className="notice error" role="alert">{error}</div>}
        <button className="run" type="submit" disabled={busy || !selectedFiles.length || !preflight
          || preflight?.kind === 'loading' || preflight?.kind === 'error'
          || (preflight?.kind === 'video' && (preflight.duration > MAX_VIDEO_SECONDS || preflight.sizeBytes > MAX_UPLOAD_BYTES))
          || (preflight?.kind === 'photos' && (preflight.sizes.length < MIN_PHOTOS
            || preflight.sizes.length > MAX_PHOTOS || preflight.sizeBytes > MAX_UPLOAD_BYTES))}>
          {busy ? 'Uploading…' : 'Prepare & reconstruct'}
        </button>
      </form>
    </section>
  );
}

function SceneDetails({ job, scene }: { job: Job; scene: Scene }) {
  const voxels = scene.metrics.voxels;
  const entries = [
    ['Source', scene.media_type === 'photos' ? `${scene.photo_set?.image_count ?? 0} photos` : 'Video'],
    ['Cameras', scene.cameras.length],
    ['Gaussians', scene.metrics.gaussians],
    ['Depth samples', scene.metrics.supported_samples],
    ['Structure planes', scene.planes.length],
    ['Inferred voxels', voxels?.inferred],
    ['Unknown voxels', voxels?.unknown],
    ['Run time', `${scene.metrics.total_seconds.toFixed(2)} s`],
    ['Gaussian fit', scene.gaussian_fit],
  ];
  return (
    <section className="panel scene-details">
      <h2>Scene details</h2>
      <dl>{entries.map(([label, value]) => value === undefined ? null
        : <div key={label}><dt>{label}</dt><dd>{typeof value === 'number' ? value.toLocaleString() : value}</dd></div>)}</dl>
      <div className="downloads">
        {Object.entries(artifactLabels).map(([file, label]) => file in scene.artifacts
          ? <a key={file} href={artifactUrl(job.id, file)} download={file}>{label} <span aria-hidden="true">↓</span></a> : null)}
        <a href={`/api/v1/reconstructions/${encodeURIComponent(job.id)}/scene`} download="scene.json">
          Scene manifest <span aria-hidden="true">↓</span>
        </a>
      </div>
    </section>
  );
}

function Workspace() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selected, setSelected] = useState('');
  const [loaded, setLoaded] = useState<{ id: string; scene: Scene }>();
  const [error, setError] = useState('');
  const [connection, setConnection] = useState<'connecting' | 'online' | 'offline'>('connecting');
  const current = jobs.find((item) => item.id === selected) ?? jobs[0];
  const sceneId = current?.state === 'completed' ? current.id : undefined;
  const scene = loaded?.id === sceneId ? loaded?.scene : undefined;

  useEffect(() => {
    const controller = new AbortController();
    let timeout: ReturnType<typeof setTimeout>;
    async function poll() {
      let wait = 3000;
      try {
        const next = await listJobs(controller.signal);
        if (controller.signal.aborted) return;
        setJobs(next);
        setConnection('online');
        if (next.some(pending)) wait = 850;
      } catch {
        if (!controller.signal.aborted) setConnection('offline');
      } finally {
        if (!controller.signal.aborted) timeout = setTimeout(() => void poll(), wait);
      }
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timeout); };
  }, []);

  useEffect(() => {
    if (!sceneId) return;
    const controller = new AbortController();
    void getScene(sceneId, controller.signal).then((result) => {
      if (!controller.signal.aborted) setLoaded({ id: sceneId, scene: result });
    }).catch((cause: unknown) => {
      if (!controller.signal.aborted) setError(message(cause));
    });
    return () => controller.abort();
  }, [sceneId]);

  function select(id: string) {
    setError('');
    setSelected(id);
  }

  function onQueued(job: Job) {
    setJobs((previous) => [job, ...previous.filter((item) => item.id !== job.id)]);
    select(job.id);
  }

  async function cancelJob(id: string) {
    try {
      const job = await cancel(id);
      setJobs((previous) => previous.map((item) => item.id === id ? job : item));
    } catch (cause) {
      setError(message(cause));
    }
  }

  return (
    <>
      <header className="site-header">
        <div className="identity"><span className="mark" aria-hidden="true" /><h1>Outframe</h1><span className="studio">Datum Collective</span></div>
        <div className="runtime" data-connection={connection}><i />{connection === 'online' ? 'Local worker' : connection === 'offline' ? 'Worker unavailable' : 'Connecting'}</div>
      </header>
      <main className="workspace">
        <div className="main-area">
          <div className="scene-bar">
            <div><span className="eyebrow">Scene workspace</span><h2>{current?.filename ?? 'Reconstruction viewport'}</h2></div>
            {scene && <span className="scale">{scene.scale === 'relative' ? 'Relative scale' : scene.scale}</span>}
          </div>
          {current && scene?.quality === 'reconstructed'
            ? <Viewport key={current.id} id={current.id} scene={scene} />
            : <section className="viewport empty" aria-label="Scene viewport">
                <div className="empty-content">
                  <div className="frame-icon" aria-hidden="true"><i /><i /><i /><i /><b /></div>
                  <h3>{scene ? 'Geometry underconstrained' : current ? 'Reconstruction status' : 'No scene loaded'}</h3>
                  {current ? <Status job={current} /> : <p>Upload a room video to reconstruct a scene.</p>}
                  {current?.error && <p role="alert">{current.error}</p>}
                  {current && pending(current) && (
                    <button className="secondary" onClick={() => void cancelJob(current.id)}
                      disabled={current.cancel_requested}>Cancel reconstruction</button>
                  )}
                </div>
              </section>}
          <div className="view-notes">
            {error && <p className="notice error" role="alert">{error}</p>}
            {scene?.warnings.map((warning) => <p key={warning} className="notice">{warning}</p>)}
            {scene?.quality === 'reconstructed' && <p className="controls">Drag to orbit · shift-drag to pan · scroll to zoom</p>}
          </div>
        </div>
        <aside className="sidebar" aria-label="Reconstruction controls">
          <Capture onQueued={onQueued} />
          <section className="panel">
            <h2>Reconstructions</h2>
            {jobs.length === 0 ? <p className="muted">No reconstructions yet</p> : (
              <ul className="job-list">{jobs.map((job) => (
                <li key={job.id}><button type="button" aria-pressed={job.id === current?.id} onClick={() => select(job.id)}>
                  <span className="job-name">{job.filename}</span><Status job={job} />
                </button></li>
              ))}</ul>
            )}
          </section>
          {current && scene && <SceneDetails job={current} scene={scene} />}
        </aside>
      </main>
    </>
  );
}

const root = document.getElementById('root');
if (root) createRoot(root).render(<Workspace />);
