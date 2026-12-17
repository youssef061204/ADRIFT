import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { useEffect, useRef } from "react";
import { feature } from "topojson-client";
import land from "world-atlas/land-110m.json";
import type { Point, Scenario, State } from "./api";
const CYAN = 0x4de1dc,
  AMBER = 0xffb45c;
function line(points: THREE.Vector3[], color: number, opacity = 1) {
  return new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({
      color,
      transparent: true,
      opacity,
      depthWrite: false,
    }),
  );
}
function dots(
  points: THREE.Vector3[],
  color: number,
  size = 0.15,
  opacity = 1,
) {
  return new THREE.Points(
    new THREE.BufferGeometry().setFromPoints(points),
    new THREE.PointsMaterial({
      color,
      size,
      transparent: true,
      opacity,
      depthWrite: false,
    }),
  );
}
function setup(el: HTMLDivElement) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(1);
  renderer.setClearColor(0x071219, 0);
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 2000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  const resize = () => {
    renderer.setSize(el.clientWidth, el.clientHeight);
    camera.aspect = el.clientWidth / el.clientHeight;
    camera.updateProjectionMatrix();
  };
  let dirty = true;
  const observer = new ResizeObserver(() => {
    resize();
    dirty = true;
  });
  observer.observe(el);
  resize();
  controls.addEventListener("change", () => {
    dirty = true;
  });
  let frame = 0;
  const render = () => {
    frame = requestAnimationFrame(render);
    controls.update();
    if (dirty) {
      renderer.render(scene, camera);
      dirty = false;
    }
  };
  render();
  return {
    renderer,
    scene,
    camera,
    controls,
    dispose: () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      scene.traverse((o) => {
        if (
          o instanceof THREE.Mesh ||
          o instanceof THREE.Line ||
          o instanceof THREE.Points
        ) {
          o.geometry.dispose();
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          mats.forEach((m) => m.dispose());
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
const globep = (lon: number, lat: number, r = 10) =>
  new THREE.Vector3(
    r * Math.cos((lat * Math.PI) / 180) * Math.cos((lon * Math.PI) / 180),
    r * Math.sin((lat * Math.PI) / 180),
    -r * Math.cos((lat * Math.PI) / 180) * Math.sin((lon * Math.PI) / 180),
  );
export function Globe({
  scenarios,
  selected,
  onSelect,
}: {
  scenarios: Scenario[];
  selected?: Scenario;
  onSelect: (s: Scenario) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const callback = useRef(onSelect);
  callback.current = onSelect;
  useEffect(() => {
    if (!host.current) return;
    const { scene, camera, controls, renderer, dispose } = setup(host.current);
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(9.97, 96, 64),
      new THREE.MeshBasicMaterial({ color: 0x0d2833 }),
    );
    scene.add(sphere);
    for (let lat = -75; lat <= 75; lat += 15)
      scene.add(
        line(
          Array.from({ length: 181 }, (_, i) => globep(i * 2 - 180, lat)),
          0x49717c,
          0.23,
        ),
      );
    for (let lon = -180; lon < 180; lon += 15)
      scene.add(
        line(
          Array.from({ length: 91 }, (_, i) => globep(lon, i * 2 - 90)),
          0x49717c,
          0.23,
        ),
      );
    const boundaries: THREE.Vector3[] = [];
    const geo = feature(land as any, (land as any).objects.land) as any;
    const canvas = document.createElement("canvas");
    canvas.width = 2048;
    canvas.height = 1024;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#0e2b36";
    ctx.fillRect(0, 0, 2048, 1024);
    ctx.fillStyle = "#27454b";
    ctx.strokeStyle = "#618086";
    ctx.lineWidth = 1.2;
    for (const f of geo.features) {
      const polygons =
        f.geometry.type === "MultiPolygon"
          ? f.geometry.coordinates
          : [f.geometry.coordinates];
      for (const polygon of polygons) {
        ctx.beginPath();
        for (const ring of polygon) {
          ring.forEach(([lon, lat]: Point, i: number) => {
            const x = ((lon + 180) / 360) * 2048,
              y = ((90 - lat) / 180) * 1024;
            i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
          });
          ctx.closePath();
          for (let i = 1; i < ring.length; i++)
            boundaries.push(
              globep(ring[i - 1][0], ring[i - 1][1], 10.03),
              globep(ring[i][0], ring[i][1], 10.03),
            );
        }
        ctx.fill("evenodd");
        ctx.stroke();
      }
    }
    scene.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(boundaries),
        new THREE.LineBasicMaterial({
          color: 0x729591,
          transparent: true,
          opacity: 0.6,
        }),
      ),
    );
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = sphere.material as THREE.MeshBasicMaterial;
    mat.map = tex;
    mat.color.setHex(0xffffff);
    mat.needsUpdate = true;
    const points = scenarios.map((s) => globep(s.lon, s.lat, 10.1));
    scene.add(dots(points, CYAN, 0.12, 0.85));
    const allTracks: THREE.Vector3[] = [];
    for (const s of scenarios) {
      if (s.id === selected?.id)
        scene.add(
          line(
            s.track.map(([lo, la]) => globep(lo, la, 10.12)),
            CYAN,
            1,
          ),
        );
      else
        for (let i = 1; i < s.track.length; i++)
          allTracks.push(
            globep(...s.track[i - 1], 10.09),
            globep(...s.track[i], 10.09),
          );
    }
    scene.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(allTracks),
        new THREE.LineBasicMaterial({
          color: CYAN,
          transparent: true,
          opacity: 0.2,
        }),
      ),
    );
    const pos = selected
      ? globep(selected.lon, selected.lat, 29)
      : globep(-130, 25, 29);
    camera.position.copy(pos);
    controls.minDistance = 15;
    controls.maxDistance = 46;
    controls.enablePan = false;
    controls.autoRotate = false;
    controls.autoRotateSpeed = 0.22;
    controls.target.set(0, 0, 0);
    controls.update();
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const click = (e: MouseEvent) => {
      const b = renderer.domElement.getBoundingClientRect();
      pointer.set(
        ((e.clientX - b.left) / b.width) * 2 - 1,
        (-(e.clientY - b.top) / b.height) * 2 + 1,
      );
      raycaster.setFromCamera(pointer, camera);
      let nearest = -1,
        best = 0.45;
      points.forEach((p, i) => {
        if (p.clone().dot(camera.position) < 0) return;
        const d = raycaster.ray.distanceToPoint(p);
        if (d < best) {
          best = d;
          nearest = i;
        }
      });
      if (nearest >= 0) callback.current(scenarios[nearest]);
    };
    renderer.domElement.addEventListener("dblclick", click);
    renderer.render(scene, camera);
    return () => {
      tex.dispose();
      dispose();
    };
  }, [scenarios, selected?.id]);
  return <div ref={host} className="canvas-host" />;
}
export function Field({
  state,
  particles,
  manual,
  onWaypoint,
  top,
  zoomKey,
}: {
  state: State;
  particles: Float32Array;
  manual: boolean;
  onWaypoint: (p: Point) => void;
  top: boolean;
  zoomKey: number;
}) {
  const host = useRef<HTMLDivElement>(null);
  const callback = useRef(onWaypoint);
  callback.current = onWaypoint;
  const lastZoom = useRef(zoomKey);
  const cameraSave = useRef<{
    position: THREE.Vector3;
    target: THREE.Vector3;
  } | null>(null);
  useEffect(() => {
    if (!host.current) return;
    const { scene, camera, controls, renderer, dispose } = setup(host.current);
    const sample = Math.max(1, Math.floor(state.particles / 650));
    const elevation = 0.48;
    const vec = (p: Point, h = 0) =>
      new THREE.Vector3(p[0], h * elevation, -p[1]);
    const endpoints: number[] = [];
    for (let i = 0; i < state.particles; i += sample) {
      const k = (i * 36 + 35) * 2;
      endpoints.push(Math.hypot(particles[k], particles[k + 1]));
    }
    const extent = Math.max(
      24,
      Math.min(
        180,
        Math.ceil(
          (endpoints.sort((a, b) => a - b)[
            Math.floor(endpoints.length * 0.93)
          ] || 24) / 10,
        ) * 10,
      ),
      ...state.history.map((p) => Math.hypot(...p)),
    );
    const grid = new THREE.GridHelper(
      extent * 2,
      Math.max(6, Math.round(extent / 5) * 2),
      0x456273,
      0x29414c,
    );
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.56;
    scene.add(grid);
    const framePoints = [
      vec([-extent, -extent]),
      vec([extent, -extent]),
      vec([extent, extent]),
      vec([-extent, extent]),
      vec([-extent, -extent]),
    ];
    scene.add(line(framePoints, 0x64818a, 0.45));
    const current = 24 + state.step;
    const positions: number[] = [];
    const colors: number[] = [];
    const amber = new THREE.Color(AMBER);
    for (let i = 0; i < state.particles; i += sample) {
      const weight = state.weights[i] * state.particles;
      const intensity = Math.min(1, Math.max(0.06, Math.sqrt(weight) * 0.45));
      for (let h = 0; h < 35; h++) {
        const k = (i * 36 + h) * 2,
          k2 = k + 2;
        const a = vec([particles[k], particles[k + 1]], h + 1),
          b = vec([particles[k2], particles[k2 + 1]], h + 2);
        positions.push(...a.toArray(), ...b.toArray());
        for (let j = 0; j < 2; j++)
          colors.push(
            amber.r * intensity,
            amber.g * intensity,
            amber.b * intensity,
          );
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3),
    );
    geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    scene.add(
      new THREE.LineSegments(
        geo,
        new THREE.LineBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.42,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      ),
    );
    const nowPoints: THREE.Vector3[] = [];
    for (let i = 0; i < state.particles; i += Math.max(1, (sample / 3) | 0)) {
      if (state.weights[i] * state.particles < 0.1) continue;
      const k = (i * 36 + Math.min(35, Math.max(0, current - 1))) * 2;
      nowPoints.push(
        vec(current ? [particles[k], particles[k + 1]] : [0, 0], 0.35),
      );
    }
    scene.add(dots(nowPoints, AMBER, extent * 0.008, 0.5));
    scene.add(
      line(
        state.history.map((p) => vec(p, 0.15)),
        CYAN,
        0.95,
      ),
    );
    scene.add(
      dots(
        state.history.map((p) => vec(p, 0.1)),
        CYAN,
        extent * 0.014,
        0.8,
      ),
    );
    scene.add(
      line(
        state.route.map((p) => vec(p, 0.3)),
        0xffffff,
        1,
      ),
    );
    scene.add(
      dots(
        state.route.map((p) => vec(p, 0.3)),
        0xffffff,
        extent * 0.024,
        1,
      ),
    );
    const vessel = state.route.at(-1)!;
    const vesselMesh = new THREE.Mesh(
      new THREE.ConeGeometry(extent * 0.025, extent * 0.073, 3),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
    );
    vesselMesh.position.copy(vec(vessel, 1));
    scene.add(vesselMesh);
    const circle = (p: Point, r: number, color: number, alpha: number) =>
      scene.add(
        line(
          Array.from({ length: 81 }, (_, i) =>
            vec(
              [
                p[0] + r * Math.cos((i / 80) * Math.PI * 2),
                p[1] + r * Math.sin((i / 80) * Math.PI * 2),
              ],
              0.12,
            ),
          ),
          color,
          alpha,
        ),
      );
    circle(vessel, 8, 0xffffff, 0.32);
    circle(vessel, 2, CYAN, 0.83);
    for (const c of state.candidates.slice(0, 18)) {
      scene.add(dots([vec(c.point, 0.35)], 0xffffff, extent * 0.015, 0.52));
    }
    if (state.candidates[0]) {
      const p = state.candidates[0].point;
      circle(p, extent * 0.029, 0xffffff, 0.95);
      scene.add(line([vec(vessel, 0.25), vec(p, 0.25)], 0xffffff, 0.9));
    }
    if (state.truth) {
      scene.add(
        line(
          state.truth.map((p) => vec(p, 0.5)),
          0x9cf78e,
          1,
        ),
      );
      scene.add(
        dots(
          state.truth.map((p) => vec(p, 0.5)),
          0x9cf78e,
          extent * 0.015,
          1,
        ),
      );
    }
    if (cameraSave.current && !top && zoomKey === lastZoom.current) {
      camera.position.copy(cameraSave.current.position);
      controls.target.copy(cameraSave.current.target);
    } else if (top) {
      camera.position.set(0, extent * 3.1, 0.02);
    } else {
      camera.position.set(extent * 1.35, extent * 1.62, extent * 1.62);
      controls.target.set(0, 4, 0);
    }
    controls.maxDistance = extent * 7;
    controls.minDistance = extent * 0.4;
    controls.update();
    lastZoom.current = zoomKey;
    const click = (e: MouseEvent) => {
      if (!manual) return;
      const b = renderer.domElement.getBoundingClientRect();
      const ray = new THREE.Raycaster();
      ray.setFromCamera(
        new THREE.Vector2(
          ((e.clientX - b.left) / b.width) * 2 - 1,
          (-(e.clientY - b.top) / b.height) * 2 + 1,
        ),
        camera,
      );
      const p = new THREE.Vector3();
      if (
        ray.ray.intersectPlane(
          new THREE.Plane(new THREE.Vector3(0, 1, 0), 0),
          p,
        )
      )
        callback.current([p.x, -p.z]);
    };
    renderer.domElement.addEventListener("click", click);
    renderer.render(scene, camera);
    return () => {
      cameraSave.current = {
        position: camera.position.clone(),
        target: controls.target.clone(),
      };
      dispose();
    };
  }, [state, particles, manual, top, zoomKey]);
  return (
    <div ref={host} className={"canvas-host " + (manual ? "manual" : "")} />
  );
}
