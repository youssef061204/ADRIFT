import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export type Point = [number, number];
export type VisualState = {
  step: number;
  weights: number[];
  route: Point[];
  truth?: Point[];
  query?: { normal: Point; threshold: number };
};
type Props = {
  paths: Float32Array;
  history: Point[];
  worlds: VisualState[];
  hour: number;
  top: boolean;
  reset: number;
};

export function Probability({
  paths,
  history,
  worlds,
  hour,
  top,
  reset,
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const live = useRef({ paths, history, worlds, hour, top, reset });
  live.current = { paths, history, worlds, hour, top, reset };
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(1.5, devicePixelRatio));
    renderer.setClearColor(0x091b23);
    renderer.setScissorTest(true);
    el.appendChild(renderer.domElement);
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 2000);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    const scenes = [new THREE.Scene(), new THREE.Scene()];
    let lastPaths: Float32Array | undefined,
      lastWorlds: VisualState[] | undefined,
      lastHour = -1,
      lastTop = false,
      lastReset = -1;
    const groups = scenes.map((scene) => {
      const group = new THREE.Group();
      scene.add(group);
      return group;
    });
    const pathLayers: (THREE.LineSegments | undefined)[] = [
      undefined,
      undefined,
    ];
    const disposeGroup = (g: THREE.Group) => {
      g.traverse((o) => {
        if (
          o instanceof THREE.Mesh ||
          o instanceof THREE.Line ||
          o instanceof THREE.Points
        ) {
          o.geometry.dispose();
          const m = Array.isArray(o.material) ? o.material : [o.material];
          m.forEach((x) => x.dispose());
        }
      });
      g.clear();
    };
    const extent = () => {
      let m = 24;
      const data = live.current.paths;
      for (let i = 0; i < data.length; i += 2)
        m = Math.max(m, Math.abs(data[i]), Math.abs(data[i + 1]));
      return Math.max(30, m * 1.08);
    };
    const line = (points: THREE.Vector3[], color: number, opacity = 1) =>
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(points),
        new THREE.LineBasicMaterial({
          color,
          transparent: true,
          opacity,
          depthWrite: false,
        }),
      );
    let width = 0,
      height = 0,
      dirty = true;
    const resize = () => {
      width = el.clientWidth;
      height = el.clientHeight;
      renderer.setSize(width, height);
      dirty = true;
    };
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    resize();
    controls.addEventListener("change", () => {
      dirty = true;
    });
    const rebuild = (g: THREE.Group, state: VisualState) => {
      disposeGroup(g);
      const { paths, history, hour } = live.current,
        n = paths.length / 72,
        e = extent(),
        scale = e / 55;
      const v = (p: Point, h = 0) => new THREE.Vector3(p[0], h * scale, -p[1]);
      const grid = new THREE.GridHelper(2 * e, 24, 0x52737c, 0x25424b);
      g.add(grid);
      const clear = new THREE.Color(0x091b23),
        amber = new THREE.Color(0xffbd68);
      const index = groups.indexOf(g);
      let layer = pathLayers[index];
      if (!layer || paths !== lastPaths) {
        if (layer) {
          scenes[index].remove(layer);
          layer.geometry.dispose();
          (layer.material as THREE.Material).dispose();
        }
        const positions = new Float32Array(n * 35 * 6);
        for (let i = 0; i < n; i++)
          for (let h = 0; h < 35; h++)
            for (let p = 0; p < 2; p++) {
              const k = (i * 36 + h + p) * 2,
                q = (i * 35 + h) * 6 + p * 3;
              positions[q] = paths[k];
              positions[q + 1] = (h + p + 1) * scale;
              positions[q + 2] = -paths[k + 1];
            }
        const geom = new THREE.BufferGeometry();
        geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
        geom.setAttribute(
          "color",
          new THREE.BufferAttribute(
            new Float32Array(positions.length),
            3,
          ).setUsage(THREE.DynamicDrawUsage),
        );
        layer = new THREE.LineSegments(
          geom,
          new THREE.LineBasicMaterial({
            vertexColors: true,
            transparent: true,
            opacity: 0.18,
            depthWrite: false,
          }),
        );
        pathLayers[index] = layer;
        scenes[index].add(layer);
      }
      const attribute = layer.geometry.getAttribute(
        "color",
      ) as THREE.BufferAttribute;
      const colors = attribute.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const power = Math.min(1, Math.sqrt(state.weights[i] * n) * 0.58);
        const color = clear.clone().lerp(amber, power);
        for (let h = 0; h < 35; h++)
          for (let p = 0; p < 2; p++) {
            const q = (i * 35 + h) * 6 + p * 3;
            colors[q] = color.r;
            colors[q + 1] = color.g;
            colors[q + 2] = color.b;
          }
      }
      attribute.needsUpdate = true;
      // All particles contribute to a common geographic histogram. Cell opacity
      // uses probability mass and the same scale in both counterfactual views.
      const bins = 48,
        mass = new Float64Array(bins * bins),
        size = (2 * e) / bins;
      for (let i = 0; i < n; i++) {
        const k = (i * 36 + hour - 1) * 2,
          x = Math.min(
            bins - 1,
            Math.max(0, Math.floor((paths[k] + e) / size)),
          ),
          y = Math.min(
            bins - 1,
            Math.max(0, Math.floor((paths[k + 1] + e) / size)),
          );
        mass[x + y * bins] += state.weights[i];
      }
      const pixels = new Uint8Array(bins * bins * 4);
      for (let i = 0; i < mass.length; i++) {
        pixels[4 * i] = 255;
        pixels[4 * i + 1] = 176;
        pixels[4 * i + 2] = 70;
        pixels[4 * i + 3] = Math.min(235, Math.sqrt(mass[i]) * 1000);
      }
      const tex = new THREE.DataTexture(pixels, bins, bins);
      tex.needsUpdate = true;
      tex.magFilter = THREE.LinearFilter;
      const material = new THREE.MeshBasicMaterial({
        map: tex,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const slice = new THREE.Mesh(
        new THREE.PlaneGeometry(2 * e, 2 * e),
        material,
      );
      slice.rotation.x = -Math.PI / 2;
      slice.position.y = hour * scale;
      g.add(slice);
      // Attach texture disposal to the material lifecycle.
      material.addEventListener("dispose", () => tex.dispose());
      g.add(
        line(
          [
            v([-e, -e], hour),
            v([e, -e], hour),
            v([e, e], hour),
            v([-e, e], hour),
            v([-e, -e], hour),
          ],
          0x69ddd7,
          0.75,
        ),
      );
      g.add(
        line(
          history.map((p) => v(p)),
          0x58e0d6,
        ),
      );
      g.add(
        line(
          state.route.map((p) => v(p, 0.1)),
          0xffffff,
        ),
      );
      if (state.truth)
        g.add(
          line(
            state.truth.map((p, h) => v(p, h + 1)),
            0xa6ef94,
          ),
        );
      const pos = state.route.at(-1)!;
      const craft = new THREE.Mesh(
        new THREE.ConeGeometry(e * 0.023, e * 0.055, 3),
        new THREE.MeshBasicMaterial({ color: 0xffffff }),
      );
      craft.position.copy(v(pos, 0.5));
      g.add(craft);
      for (const radius of [2, 8])
        g.add(
          line(
            Array.from({ length: 65 }, (_, i) =>
              v(
                [
                  pos[0] + radius * Math.cos((i * Math.PI) / 32),
                  pos[1] + radius * Math.sin((i * Math.PI) / 32),
                ],
                0.12,
              ),
            ),
            radius === 2 ? 0x59e5db : 0x7196a0,
            0.85,
          ),
        );
      if (state.query) {
        const { normal, threshold } = state.query;
        const center: Point = [normal[0] * threshold, normal[1] * threshold];
        g.add(
          line(
            [
              v([center[0] - normal[1] * e, center[1] + normal[0] * e], hour),
              v([center[0] + normal[1] * e, center[1] - normal[0] * e], hour),
            ],
            0x91e1ff,
            1,
          ),
        );
      }
    };
    let raf = 0;
    const render = () => {
      raf = requestAnimationFrame(render);
      const next = live.current;
      if (
        next.paths !== lastPaths ||
        next.worlds !== lastWorlds ||
        next.hour !== lastHour
      ) {
        next.worlds.forEach((s, i) => rebuild(groups[i], s));
        lastPaths = next.paths;
        lastWorlds = next.worlds;
        lastHour = next.hour;
        dirty = true;
      }
      if (next.top !== lastTop || next.reset !== lastReset) {
        const e = extent();
        camera.position.set(
          next.top ? 0 : e * 1.28,
          next.top ? e * 2.9 : e * 1.45,
          next.top ? 0.01 : e * 1.55,
        );
        controls.target.set(0, e * 0.22, 0);
        controls.minDistance = e * 0.2;
        controls.maxDistance = e * 8;
        controls.update();
        lastTop = next.top;
        lastReset = next.reset;
        dirty = true;
      }
      controls.update();
      if (!dirty || !height || !width) return;
      const n = next.worlds.length,
        w = width / n;
      for (let i = 0; i < n; i++) {
        camera.aspect = w / height;
        camera.updateProjectionMatrix();
        renderer.setViewport(i * w, 0, w, height);
        renderer.setScissor(i * w, 0, w, height);
        renderer.render(scenes[i], camera);
      }
      dirty = false;
    };
    render();
    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      controls.dispose();
      groups.forEach(disposeGroup);
      pathLayers.forEach((layer) => {
        if (layer) {
          layer.geometry.dispose();
          (layer.material as THREE.Material).dispose();
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);
  return <div className="probability-canvas" ref={host} />;
}
