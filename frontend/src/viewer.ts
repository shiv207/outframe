import {
  Application, Asset, Color, Entity, Mesh, MeshInstance, PRIMITIVE_LINESTRIP,
  PRIMITIVE_POINTS, Quat, RESOLUTION_AUTO, SEMANTIC_COLOR, SEMANTIC_POSITION,
  ShaderMaterial, Vec3,
} from 'playcanvas';
import type { Scene } from './api';
import { artifactUrl } from './api';

export type Mode = 'gaussians' | 'points' | 'combined' | 'inferred' | 'occupancy' | 'unknown' | 'support';
type Layer = 'gaussians' | 'points' | 'observed' | 'inferred' | 'occupancy' | 'unknown' | 'support' | 'path';

function dataMesh(app: Application, positions: number[], colors: number[], lines = false) {
  const material = new ShaderMaterial({
    uniqueName: lines ? 'Outframe path' : 'Outframe points',
    attributes: { aPosition: SEMANTIC_POSITION, aColor: SEMANTIC_COLOR },
    vertexGLSL: `
      attribute vec3 aPosition;
      attribute vec4 aColor;
      uniform mat4 matrix_viewProjection;
      varying vec4 vColor;
      void main(void) {
        gl_Position = matrix_viewProjection * vec4(aPosition, 1.0);
        gl_PointSize = ${lines ? '1.0' : '3.0'};
        vColor = aColor;
      }`,
    fragmentGLSL: `
      varying vec4 vColor;
      void main(void) {
        ${lines ? '' : 'if (distance(gl_PointCoord, vec2(0.5)) > 0.5) discard;'}
        gl_FragColor = vColor;
      }`,
  });
  const mesh = new Mesh(app.graphicsDevice);
  mesh.setPositions(positions);
  mesh.setColors32(new Uint8Array(colors));
  mesh.update(lines ? PRIMITIVE_LINESTRIP : PRIMITIVE_POINTS);
  const entity = new Entity('Evidence', app);
  entity.addComponent('render', { meshInstances: [new MeshInstance(mesh, material)], castShadows: false });
  return { entity, dispose: () => material.destroy() };
}

function parsePoints(buffer: ArrayBuffer) {
  const headerText = new TextDecoder().decode(buffer.slice(0, 512));
  const headerEnd = headerText.indexOf('end_header\n');
  const count = Number(headerText.match(/^element vertex (\d+)$/m)?.[1]);
  const offset = headerEnd + 'end_header\n'.length;
  if (!headerText.startsWith('ply\nformat binary_little_endian 1.0\n') ||
    headerEnd < 0 || !Number.isInteger(count) || count <= 0 || offset + count * 15 !== buffer.byteLength) {
    throw new Error('Unsupported outframe point cloud');
  }
  const body = new DataView(buffer, offset);
  const positions: number[] = [];
  const colors: number[] = [];
  for (let i = 0; i < count; i++) {
    const at = i * 15;
    positions.push(body.getFloat32(at, true), body.getFloat32(at + 4, true), body.getFloat32(at + 8, true));
    colors.push(body.getUint8(at + 12), body.getUint8(at + 13), body.getUint8(at + 14), 255);
  }
  return { positions, colors };
}

function voxelPoints(bytes: Uint8Array, grid: NonNullable<Scene['grid']>, unknown: boolean) {
  const [nx, ny, nz] = grid.shape;
  const [ox, oy, oz] = grid.origin;
  if (nx * ny * nz !== bytes.length) throw new Error('Occupancy data size does not match the scene grid');
  const positions: number[] = [];
  const colors: number[] = [];
  const step = unknown ? Math.max(1, Math.ceil(bytes.length / 11_000)) : 1;
  const palette = [[91, 97, 101, 255], [45, 98, 70, 255], [112, 231, 162, 255], [232, 171, 84, 255]];
  for (let i = 0; i < bytes.length; i += step) {
    const state = bytes[i];
    if (unknown ? state !== 0 : state === 0) continue;
    const x = Math.floor(i / (ny * nz));
    const y = Math.floor(i / nz) % ny;
    const z = i % nz;
    positions.push(ox + (x + .5) * grid.cell, oy + (y + .5) * grid.cell, oz + (z + .5) * grid.cell);
    colors.push(...palette[state]);
  }
  return { positions, colors };
}

async function fetchBuffer(url: string, signal: AbortSignal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Scene download failed (${response.status})`);
  return response.arrayBuffer();
}

export class Viewer {
  private readonly app: Application;
  private readonly camera: Entity;
  private readonly layers = new Map<Layer, Entity>();
  private readonly dispose: (() => void)[] = [];
  private readonly abort = new AbortController();
  private readonly origin = new Vec3();
  private readonly target = new Vec3();
  private readonly up = new Vec3(0, -1, 0);
  private horizontal = new Vec3(0, 0, -1);
  private mode: Mode = 'gaussians';
  private path = true;
  private radius = 1;
  private baseDistance = 1;
  private distance = 1;
  private yaw = 0;
  private basePitch = 0;
  private pitch = 0;
  private pointer: { x: number; y: number; pan: boolean } | undefined;

  constructor(canvas: HTMLCanvasElement, scene: Scene) {
    const app = new Application(canvas, { graphicsDeviceOptions: { antialias: false, alpha: false } });
    this.app = app;
    this.camera = new Entity('Orbit camera', app);
    app.setCanvasResolution(RESOLUTION_AUTO);
    app.graphicsDevice.maxPixelRatio = Math.min(devicePixelRatio, 1.75);
    this.camera.addComponent('camera', { clearColor: new Color(.031, .036, .037), fov: 58 });
    app.root.addChild(this.camera);
    if (scene.bounds) {
      const min = new Vec3(...scene.bounds.min);
      const max = new Vec3(...scene.bounds.max);
      this.radius = Math.max(new Vec3().sub2(max, min).length() * .5, .01);
      this.origin.add2(min, max).mulScalar(.5);
      if (scene.up) this.up.set(...scene.up).normalize();
      const first = scene.cameras[0];
      if (first) {
        const offset = new Vec3(...first.center).sub(this.origin);
        this.baseDistance = Math.max(offset.length(), this.radius * .58);
        offset.normalize();
        this.basePitch = Math.asin(Math.max(-.92, Math.min(.92, offset.dot(this.up))));
        const horizontal = offset.sub(this.up.clone().mulScalar(offset.dot(this.up)));
        if (horizontal.lengthSq() > .001) this.horizontal = horizontal.normalize();
      } else {
        this.baseDistance = this.radius * 1.7;
      }
    }
    const camera = this.camera.camera;
    if (camera) {
      camera.nearClip = this.radius * .002;
      camera.farClip = this.radius * 50;
    }
    this.reset();
    const resize = new ResizeObserver(() => app.graphicsDevice.resizeCanvas(canvas.clientWidth, canvas.clientHeight));
    resize.observe(canvas);
    this.dispose.push(() => resize.disconnect());
    this.bindInput(canvas);
    app.start();
  }

  private bindInput(canvas: HTMLCanvasElement) {
    const signal = this.abort.signal;
    canvas.addEventListener('contextmenu', (event) => event.preventDefault(), { signal });
    canvas.addEventListener('pointerdown', (event) => {
      canvas.setPointerCapture(event.pointerId);
      this.pointer = { x: event.clientX, y: event.clientY, pan: event.button !== 0 || event.shiftKey };
    }, { signal });
    canvas.addEventListener('pointermove', (event) => {
      if (!this.pointer) return;
      const dx = event.clientX - this.pointer.x;
      const dy = event.clientY - this.pointer.y;
      if (this.pointer.pan) this.pan(dx, dy);
      else {
        this.yaw -= dx * .007;
        this.pitch = Math.max(-1.48, Math.min(1.48, this.pitch + dy * .007));
      }
      this.pointer.x = event.clientX;
      this.pointer.y = event.clientY;
      this.move();
    }, { signal });
    for (const type of ['pointercancel', 'lostpointercapture']) {
      canvas.addEventListener(type, () => { this.pointer = undefined; }, { signal });
    }
    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      const proposed = this.distance * Math.exp(event.deltaY * .0012);
      this.distance = Math.max(this.radius * .035, Math.min(this.radius * 12, proposed));
      this.move();
    }, { signal, passive: false });
    canvas.addEventListener('keydown', (event) => {
      const keys: Record<string, [number, number]> = {
        ArrowLeft: [20, 0], ArrowRight: [-20, 0], ArrowUp: [0, 20], ArrowDown: [0, -20],
        a: [20, 0], d: [-20, 0], w: [0, 20], s: [0, -20],
      };
      const delta = keys[event.key];
      if (delta) {
        event.preventDefault();
        this.pan(...delta);
        this.move();
      }
    }, { signal });
  }

  private pan(x: number, y: number) {
    this.target.add(this.camera.right.clone().mulScalar(-x * this.distance * .0015));
    this.target.add(this.camera.up.clone().mulScalar(y * this.distance * .0015));
  }

  private move() {
    const rotated = new Quat().setFromAxisAngle(this.up, this.yaw * 180 / Math.PI)
      .transformVector(this.horizontal);
    const offset = rotated.mulScalar(Math.cos(this.pitch))
      .add(this.up.clone().mulScalar(Math.sin(this.pitch))).mulScalar(this.distance);
    this.camera.setPosition(this.target.clone().add(offset));
    this.camera.lookAt(this.target, this.up);
  }

  reset() {
    this.target.copy(this.origin);
    this.distance = this.baseDistance;
    this.pitch = this.basePitch;
    this.yaw = 0;
    this.move();
  }

  setMode(mode: Mode, path: boolean) {
    this.mode = mode;
    this.path = path;
    const visible: Record<Mode, Layer[]> = {
      gaussians: ['gaussians'], points: ['points'], combined: ['observed', 'inferred'],
      inferred: ['inferred'], occupancy: ['occupancy'], unknown: ['unknown'], support: ['support'],
    };
    for (const [name, entity] of this.layers) {
      entity.enabled = visible[mode].includes(name) || (name === 'path' && path);
    }
  }

  private add(layer: Layer, entity: Entity, dispose?: () => void) {
    if (this.abort.signal.aborted) {
      entity.destroy();
      dispose?.();
      return;
    }
    this.app.root.addChild(entity);
    this.layers.set(layer, entity);
    if (dispose) this.dispose.push(dispose);
    this.setMode(this.mode, this.path);
  }

  private points(layer: Layer, positions: number[], colors: number[], lines = false) {
    if (positions.length === 0 || this.abort.signal.aborted) return;
    const { entity, dispose } = dataMesh(this.app, positions, colors, lines);
    this.add(layer, entity, dispose);
  }

  async load(id: string, scene: Scene) {
    const signal = this.abort.signal;
    const url = (file: string) => artifactUrl(id, file);
    const jobs: Promise<void>[] = [];
    const splats = 'observed.gaussian.ply';
    if (splats in scene.artifacts) {
      jobs.push(new Promise((resolve, reject) => {
        const asset = new Asset(splats, 'gsplat', { url: url(splats) });
        asset.once('load', () => {
          if (signal.aborted) return resolve();
          const entity = new Entity('Observed Gaussians', this.app);
          entity.addComponent('gsplat', { asset, unified: false });
          this.add('gaussians', entity);
          resolve();
        });
        asset.once('error', (error: unknown) => { reject(new Error(String(error))); });
        this.app.assets.add(asset);
        this.app.assets.load(asset);
      }));
    }
    if ('observed.ply' in scene.artifacts) {
      jobs.push((async () => {
        const points = fetchBuffer(url('observed.ply'), signal);
        const support = 'point-support.bin' in scene.artifacts
          ? fetchBuffer(url('point-support.bin'), signal) : Promise.resolve(null);
        const [pointBuffer, supportBuffer] = await Promise.all([points, support]);
        const { positions, colors } = parsePoints(pointBuffer);
        this.points('points', positions, colors);
        const evidence = [], diagnostic = [];
        for (let index = 0; index < positions.length / 3; index++) evidence.push(105, 224, 154, 255);
        this.points('observed', positions, evidence);
        if (supportBuffer) {
          const samples = new Uint8Array(supportBuffer);
          if (samples.length !== positions.length / 3) throw new Error('View support size does not match the point cloud');
          for (const count of samples) {
            diagnostic.push(Math.max(40, 220 - 37 * count), Math.min(236, 98 + 23 * count), 141, 255);
          }
          this.points('support', positions, diagnostic);
        }
      })());
    }
    if ('inferred.glb' in scene.artifacts) {
      jobs.push(new Promise((resolve, reject) => {
        this.app.assets.loadFromUrl(url('inferred.glb'), 'container', (error, asset) => {
          if (signal.aborted) return resolve();
          if (error || !asset?.resource) return reject(new Error(`Inferred mesh: ${error}`));
          const entity = asset.resource.instantiateRenderEntity();
          this.add('inferred', entity);
          resolve();
        });
      }));
      const light = new Entity('Mesh lighting', this.app);
      light.addComponent('light', { type: 'directional', intensity: 2, color: new Color(1, .91, .8) });
      light.setEulerAngles(42, 30, 0);
      this.app.root.addChild(light);
      this.app.scene.ambientLight = new Color(.6, .6, .6);
    }
    const grid = scene.grid;
    if ('occupancy.bin' in scene.artifacts && grid) {
      jobs.push((async () => {
        const data = new Uint8Array(await fetchBuffer(url('occupancy.bin'), signal));
        for (const mode of ['occupancy', 'unknown'] satisfies Layer[]) {
          const { positions, colors } = voxelPoints(data, grid, mode === 'unknown');
          this.points(mode, positions, colors);
        }
      })());
    }
    const trajectory = scene.cameras.flatMap((camera) => camera.center);
    this.points('path', trajectory, scene.cameras.flatMap(() => [105, 156, 219, 255]), true);
    await Promise.all(jobs);
  }

  destroy() {
    this.abort.abort();
    for (const dispose of this.dispose) dispose();
    this.app.destroy();
  }
}
