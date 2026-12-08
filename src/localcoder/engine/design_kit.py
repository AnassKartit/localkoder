"""Zero-CDN Offline Agency Design System (`pro.css`) for LK-Generated Target Websites.

Inspired by shadcn/ui HSL design tokens, Aceternity glass/bento primitives, and
Lovable/Linear typography. Served automatically by `lk web` at `/preview/_lk/pro.css`
so even compact local LLMs generate agency-grade multi-modal sites (full-bleed
looping video heroes, AI artwork bento grids, interactive booking/pricing modals,
smooth scroll reveals, and clean spacing) with zero external CDN dependencies.
"""

from __future__ import annotations

PRO_DESIGN_CSS = r"""/* LocalKoder Pro Design System (shadcn/ui HSL tokens · Zero-CDN Offline) */
:root{
  --bg: 240 10% 4%;
  --surface: 240 8% 8%;
  --surface-2: 240 7% 12%;
  --fg: 0 0% 96%;
  --muted: 240 5% 64%;
  --border: 240 6% 18%;
  --accent: 199 89% 56%;
  --accent-2: 262 83% 65%;
  --radius: 16px;
  --font-sans: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Display", "Segoe UI", system-ui, sans-serif;
  --font-mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, monospace;
}
[data-theme="light"]{
  --bg: 0 0% 100%;
  --surface: 240 5% 97%;
  --surface-2: 240 5% 93%;
  --fg: 240 10% 7%;
  --muted: 240 4% 44%;
  --border: 240 6% 88%;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
body{
  background:hsl(var(--bg));
  color:hsl(var(--fg));
  font:400 16px/1.6 var(--font-sans);
  overflow-x:hidden;
}
img,video{max-width:100%;display:block}
a{color:inherit;text-decoration:none}

/* Layout & Container */
.lk-container{width:100%;max-width:1200px;margin:0 auto;padding:0 clamp(20px,4vw,48px)}
.lk-section{padding:clamp(64px,9vw,120px) 0}

/* Floating Glass Navbar */
.lk-nav{
  position:fixed;top:0;left:0;right:0;z-index:50;
  height:68px;display:flex;align-items:center;justify-content:space-between;gap:24px;
  padding:0 clamp(20px,4vw,48px);
  background:hsl(var(--bg) / 0.68);
  backdrop-filter:blur(18px) saturate(140%);
  -webkit-backdrop-filter:blur(18px) saturate(140%);
  border-bottom:1px solid hsl(var(--border) / 0.55);
}
.lk-nav-inner{display:flex;align-items:center;justify-content:space-between;gap:24px;width:100%}
.lk-brand{font-weight:700;font-size:17px;letter-spacing:-0.025em;display:inline-flex;align-items:center;gap:10px;white-space:nowrap}
.lk-nav-links{display:flex;align-items:center;gap:26px;font-size:14px;color:hsl(var(--muted))}
.lk-nav-links a:hover{color:hsl(var(--fg))}
@media(max-width:760px){.lk-nav-links{display:none}}

/* Buttons (shadcn/ui sharp proportions + universal .btn aliases for local LLMs) */
.lk-btn,.btn{
  display:inline-flex;align-items:center;justify-content:center;gap:8px;
  height:42px;padding:0 20px;border-radius:999px;
  font:600 14px var(--font-sans);cursor:pointer;border:1px solid transparent;
  text-decoration:none;white-space:nowrap;
  transition:transform .16s ease,background .16s ease,border-color .16s ease,box-shadow .16s ease,filter .16s ease;
}
.lk-btn:hover,.btn:hover{transform:translateY(-1px)}
.btn-lg,.lk-btn-lg{height:48px;padding:0 28px;font-size:15px}
.btn-sm,.lk-btn-sm{height:36px;padding:0 16px;font-size:13px}
.lk-btn-primary,.btn-primary{background:hsl(var(--fg));color:hsl(var(--bg))}
.lk-btn-primary:hover,.btn-primary:hover{box-shadow:0 12px 32px hsl(var(--fg) / 0.22)}
.lk-btn-accent,.btn-accent{
  background:linear-gradient(135deg, hsl(var(--accent)), hsl(var(--accent-2)));
  color:#050811;font-weight:700;
  box-shadow:0 10px 30px hsl(var(--accent) / 0.28);
}
.lk-btn-accent:hover,.btn-accent:hover{filter:brightness(1.08);box-shadow:0 14px 38px hsl(var(--accent) / 0.42)}
.lk-btn-glass,.btn-glass,.btn-ghost,.btn-secondary{
  background:hsl(var(--surface) / 0.58);color:hsl(var(--fg));
  border-color:hsl(var(--fg) / 0.16);backdrop-filter:blur(12px);
}
.lk-btn-glass:hover,.btn-glass:hover,.btn-ghost:hover,.btn-secondary:hover{
  background:hsl(var(--surface-2) / 0.85);border-color:hsl(var(--fg) / 0.34);
}

/* Full-Bleed Multi-Modal Video / Image Hero */
.lk-hero{
  position:relative;min-height:92vh;display:flex;align-items:center;
  padding:110px 0 80px;overflow:hidden;isolation:isolate;
}
.lk-hero-media{
  position:absolute;inset:0;width:100%;height:100%;object-fit:cover;z-index:-2;
  filter:brightness(0.72) contrast(1.06) saturate(1.1);
}
.lk-hero-scrim{
  position:absolute;inset:0;z-index:-1;
  background:
    radial-gradient(65% 55% at 50% 35%, transparent 0%, hsl(var(--bg) / 0.55) 75%, hsl(var(--bg)) 100%),
    linear-gradient(180deg, hsl(var(--bg) / 0.45) 0%, transparent 35%, hsl(var(--bg)) 98%);
}
.lk-hero-content{max-width:780px}
.lk-eyebrow{
  display:inline-flex;align-items:center;gap:8px;
  padding:6px 14px;border-radius:999px;margin-bottom:22px;
  background:hsl(var(--surface) / 0.72);border:1px solid hsl(var(--border));
  backdrop-filter:blur(12px);font-size:12.5px;font-weight:600;color:hsl(var(--accent));
}
.lk-h1{
  font-size:clamp(2.65rem, 6.2vw, 5.1rem);
  font-weight:700;line-height:1.03;letter-spacing:-0.04em;margin-bottom:20px;
}
.lk-grad{
  background:linear-gradient(135deg, hsl(var(--accent)), hsl(var(--accent-2)));
  -webkit-background-clip:text;background-clip:text;color:transparent;
}
.lk-lead{
  font-size:clamp(1.02rem, 1.8vw, 1.25rem);color:hsl(var(--muted));
  max-width:600px;margin-bottom:32px;line-height:1.62;
}
.lk-actions{display:flex;flex-wrap:wrap;gap:12px;align-items:center}

/* Typography Headings */
.lk-h2{font-size:clamp(1.85rem, 3.6vw, 3rem);font-weight:700;letter-spacing:-0.03em;line-height:1.1;margin-bottom:14px}
.lk-sub{color:hsl(var(--muted));max-width:580px;font-size:15.5px;margin-bottom:36px}

/* Bento & Visual Media Cards */
.lk-bento{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:18px}
.lk-col-4{grid-column:span 4}.lk-col-6{grid-column:span 6}.lk-col-8{grid-column:span 8}.lk-col-12{grid-column:span 12}
@media(max-width:900px){.lk-col-4,.lk-col-6,.lk-col-8{grid-column:span 12}}
.lk-card{
  position:relative;border-radius:var(--radius);overflow:hidden;
  background:hsl(var(--surface));border:1px solid hsl(var(--border));
  transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease;
}
.lk-card:hover{transform:translateY(-3px);border-color:hsl(var(--fg) / 0.22);box-shadow:0 24px 60px rgba(0,0,0,0.35)}
.lk-card-media{width:100%;aspect-ratio:16/10;object-fit:cover;background:hsl(var(--surface-2))}
.lk-card-body{padding:22px 24px}
.lk-card-tag{font:600 11px var(--font-mono);text-transform:uppercase;letter-spacing:.08em;color:hsl(var(--accent));margin-bottom:8px;display:block}
.lk-card-body h3{font-size:19px;font-weight:650;letter-spacing:-0.02em;margin-bottom:8px}
.lk-card-body p{font-size:14px;color:hsl(var(--muted));line-height:1.55}

/* Stats Strip */
.lk-stats{
  display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px;
  padding:28px;border-radius:var(--radius);
  background:hsl(var(--surface) / 0.7);border:1px solid hsl(var(--border));
}
.lk-stat b{display:block;font-size:clamp(1.6rem,3vw,2.4rem);font-weight:700;letter-spacing:-0.03em}
.lk-stat span{font-size:13px;color:hsl(var(--muted))}

/* Modal & Ambient Sound Pill */
.lk-sound-fab{
  position:fixed;bottom:22px;right:22px;z-index:45;
  display:inline-flex;align-items:center;gap:8px;
  padding:10px 16px;border-radius:999px;cursor:pointer;
  background:hsl(var(--surface) / 0.82);color:hsl(var(--fg));
  border:1px solid hsl(var(--border));backdrop-filter:blur(14px);
  font:600 13px var(--font-sans);box-shadow:0 12px 32px rgba(0,0,0,0.4);
}
.lk-modal-backdrop{
  position:fixed;inset:0;z-index:80;display:none;align-items:center;justify-content:center;padding:20px;
  background:rgba(0,0,0,0.72);backdrop-filter:blur(12px);
}
.lk-modal-backdrop.open{display:flex}
.lk-modal{
  width:100%;max-width:480px;background:hsl(var(--surface));border:1px solid hsl(var(--border));
  border-radius:20px;padding:26px;box-shadow:0 30px 90px rgba(0,0,0,0.65);
}
.lk-footer{padding:44px 0;border-top:1px solid hsl(var(--border));color:hsl(var(--muted));font-size:13.5px}
"""

GLB_4D_VIEWER_JS = r"""/* LocalKoder Offline 4D Animated GLB WebGL2 Player (Zero-CDN · 60 FPS)
 * Mount automatically on any:
 *   <div class="lk-4d-viewer" data-glb="media/models/scene.glb" data-height="460" data-title="4D Live Model"></div>
 * Supports GLB keyframe animations (translation, quaternion rotation, scale), emissive glow,
 * mouse drag-to-orbit, Shift-drag pan, scroll-to-zoom, gentle turntable, and Play/Pause 4D controls.
 */
(function(){
  if (window.__LK_4D_VIEWER_INIT) return;
  window.__LK_4D_VIEWER_INIT = true;

  function m4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }
  function trsToMat(t, q, s) {
    const [x, y, z, w] = q;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    return new Float32Array([
      (1 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0,
      (xy - wz) * s[1], (1 - (xx + zz)) * s[1], (yz + wx) * s[1], 0,
      (xz + wy) * s[2], (yz - wx) * s[2], (1 - (xx + yy)) * s[2], 0,
      t[0], t[1], t[2], 1,
    ]);
  }
  function parseGlb4D(buf) {
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== 0x46546C67) throw new Error('Invalid GLB file');
    const jLen = dv.getUint32(12, true);
    const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jLen)));
    const bin = new Uint8Array(buf, 20 + jLen + 8);
    const acc = (idx) => {
      const a = gltf.accessors[idx], bv = gltf.bufferViews[a.bufferView];
      const off = (bv.byteOffset || 0) + (a.byteOffset || 0);
      const comps = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[a.type] || 1;
      const n = a.count * comps;
      if (a.componentType === 5126) return new Float32Array(bin.buffer, bin.byteOffset + off, n);
      if (a.componentType === 5125) return new Uint32Array(bin.buffer, bin.byteOffset + off, n);
      if (a.componentType === 5123) return new Uint16Array(bin.buffer, bin.byteOffset + off, n);
      return new Uint8Array(bin.buffer, bin.byteOffset + off, n);
    };
    const nodes = (gltf.nodes || []).map((nd) => ({
      t: nd.translation ? nd.translation.slice() : [0, 0, 0],
      q: nd.rotation ? nd.rotation.slice() : [0, 0, 0, 1],
      s: nd.scale ? nd.scale.slice() : [1, 1, 1],
      matrix: nd.matrix ? new Float32Array(nd.matrix) : null,
      children: nd.children || [],
      mesh: nd.mesh,
      world: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
    }));
    const meshDefs = (gltf.meshes || []).map((m) => (m.primitives || []).filter((p) => p.attributes && p.attributes.POSITION !== undefined).map((pr) => {
      const pos = acc(pr.attributes.POSITION);
      const norm = pr.attributes.NORMAL !== undefined ? acc(pr.attributes.NORMAL) : new Float32Array(pos.length);
      if (pr.attributes.NORMAL === undefined) { for (let i = 1; i < norm.length; i += 3) norm[i] = 1; }
      const idx = pr.indices !== undefined ? acc(pr.indices) : null;
      const mat = pr.material !== undefined ? (gltf.materials || [])[pr.material] : null;
      const pbr = (mat && mat.pbrMetallicRoughness) || {};
      const col = pbr.baseColorFactor || [0.55, 0.88, 1.0, 1.0];
      const em = (mat && mat.emissiveFactor) || [0, 0, 0];
      return { pos, norm, idx, color: [col[0], col[1], col[2]], emissive: [em[0], em[1], em[2]] };
    }));
    const tracks = [];
    let duration = 0;
    for (const anim of (gltf.animations || [])) {
      for (const ch of (anim.channels || [])) {
        if (!ch.target || ch.target.node === undefined) continue;
        const samp = anim.samplers[ch.sampler];
        const times = acc(samp.input);
        const vals = acc(samp.output);
        if (times.length && times[times.length - 1] > duration) duration = times[times.length - 1];
        tracks.push({ node: ch.target.node, path: ch.target.path, times, vals });
      }
    }
    const sc = (gltf.scenes || [])[gltf.scene || 0];
    const roots = (sc && sc.nodes) || [];
    const baseState = nodes.map((n) => ({ t: n.t.slice(), q: n.q.slice(), s: n.s.slice() }));
    const I = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    function evalWorld(tSec) {
      for (let i = 0; i < nodes.length; i++) {
        nodes[i].t[0]=baseState[i].t[0]; nodes[i].t[1]=baseState[i].t[1]; nodes[i].t[2]=baseState[i].t[2];
        nodes[i].q[0]=baseState[i].q[0]; nodes[i].q[1]=baseState[i].q[1]; nodes[i].q[2]=baseState[i].q[2]; nodes[i].q[3]=baseState[i].q[3];
        nodes[i].s[0]=baseState[i].s[0]; nodes[i].s[1]=baseState[i].s[1]; nodes[i].s[2]=baseState[i].s[2];
      }
      if (duration > 0.001) {
        const lt = ((tSec % duration) + duration) % duration;
        for (const tr of tracks) {
          const ts = tr.times, vs = tr.vals, nd = nodes[tr.node];
          if (!nd || !ts.length) continue;
          let k = 0;
          while (k + 1 < ts.length && ts[k + 1] <= lt) k++;
          const k2 = Math.min(k + 1, ts.length - 1);
          const span = Math.max(1e-5, ts[k2] - ts[k]);
          const f = k === k2 ? 0 : Math.max(0, Math.min(1, (lt - ts[k]) / span));
          if (tr.path === 'translation' || tr.path === 'scale') {
            const dst = tr.path === 'translation' ? nd.t : nd.s;
            for (let c = 0; c < 3; c++) dst[c] = vs[k * 3 + c] * (1 - f) + vs[k2 * 3 + c] * f;
          } else if (tr.path === 'rotation') {
            let dot = 0;
            for (let c = 0; c < 4; c++) dot += vs[k * 4 + c] * vs[k2 * 4 + c];
            const sgn = dot < 0 ? -1 : 1;
            let len = 0;
            for (let c = 0; c < 4; c++) { nd.q[c] = vs[k * 4 + c] * (1 - f) + sgn * vs[k2 * 4 + c] * f; len += nd.q[c] * nd.q[c]; }
            len = Math.sqrt(len) || 1;
            for (let c = 0; c < 4; c++) nd.q[c] /= len;
          }
        }
      }
      const visit = (ni, pm) => {
        const nd = nodes[ni]; if (!nd) return;
        const lm = nd.matrix ? nd.matrix : trsToMat(nd.t, nd.q, nd.s);
        nd.world = m4Mul(pm, lm);
        for (const ch of nd.children) visit(ch, nd.world);
      };
      for (const r of roots) visit(r, I);
    }
    evalWorld(0);
    const min = [1e9, 1e9, 1e9], max = [-1e9, -1e9, -1e9];
    for (let ni = 0; ni < nodes.length; ni++) {
      const nd = nodes[ni]; if (nd.mesh === undefined) continue;
      const wm = nd.world;
      for (const pr of meshDefs[nd.mesh]) {
        const p = pr.pos;
        for (let i = 0; i < p.length; i += 3) {
          const vx = wm[0]*p[i] + wm[4]*p[i+1] + wm[8]*p[i+2] + wm[12];
          const vy = wm[1]*p[i] + wm[5]*p[i+1] + wm[9]*p[i+2] + wm[13];
          const vz = wm[2]*p[i] + wm[6]*p[i+1] + wm[10]*p[i+2] + wm[14];
          if (vx < min[0]) min[0] = vx; if (vy < min[1]) min[1] = vy; if (vz < min[2]) min[2] = vz;
          if (vx > max[0]) max[0] = vx; if (vy > max[1]) max[1] = vy; if (vz > max[2]) max[2] = vz;
        }
      }
    }
    const center = [(min[0]+max[0])/2, (min[1]+max[1])/2, (min[2]+max[2])/2];
    const radius = Math.max(0.6, Math.hypot(max[0]-min[0], max[1]-min[1], max[2]-min[2]) * 0.5);
    return { nodes, meshDefs, duration, hasAnim: tracks.length > 0, evalWorld, center, radius };
  }

  async function mountViewer(el) {
    if (el.dataset.lk4dMounted) return;
    el.dataset.lk4dMounted = '1';
    const glbUrl = el.getAttribute('data-glb') || '';
    const height = parseInt(el.getAttribute('data-height') || '460', 10) || 460;
    const title = el.getAttribute('data-title') || 'Interactive 4D Blender Model';
    el.style.cssText = `position:relative;width:100%;height:${height}px;border-radius:20px;overflow:hidden;background:radial-gradient(circle at 50% 35%,#13203d 0%,#060912 75%);border:1px solid rgba(56,189,248,0.28);box-shadow:0 20px 60px rgba(0,0,0,0.55);`;
    el.innerHTML = `<canvas style="width:100%;height:100%;display:block;cursor:grab;touch-action:none"></canvas>
      <div style="position:absolute;top:14px;left:14px;display:flex;align-items:center;gap:8px;padding:6px 12px;border-radius:999px;background:rgba(6,10,20,0.82);border:1px solid rgba(56,189,248,0.4);color:#e2e8f0;font:600 12px ui-monospace,Menlo,monospace;backdrop-filter:blur(10px)">
        <span style="width:8px;height:8px;border-radius:50%;background:#34d399;box-shadow:0 0 8px #34d399"></span>
        <span>${title}</span>
      </div>
      <div style="position:absolute;bottom:14px;left:14px;right:14px;display:flex;justify-content:space-between;align-items:center;gap:8px;pointer-events:none">
        <span style="padding:5px 11px;border-radius:999px;background:rgba(6,10,20,0.78);border:1px solid rgba(255,255,255,0.12);color:#94a3b8;font:500 11.5px -apple-system,system-ui,sans-serif;backdrop-filter:blur(8px)">Drag to rotate · Scroll to zoom · Shift+Drag to pan</span>
        <div style="display:flex;gap:6px;pointer-events:auto">
          <button data-act="play" style="background:rgba(15,23,42,0.86);border:1px solid rgba(45,212,191,0.45);color:#99f6e4;border-radius:999px;padding:5px 12px;font:600 11.5px -apple-system,system-ui,sans-serif;cursor:pointer">⏸ 4D Motion</button>
          <button data-act="reset" style="background:rgba(15,23,42,0.86);border:1px solid rgba(255,255,255,0.18);color:#e2e8f0;border-radius:999px;padding:5px 11px;font:600 11.5px -apple-system,system-ui,sans-serif;cursor:pointer">↻ Reset</button>
        </div>
      </div>`;
    const cvs = el.querySelector('canvas');
    const gl = cvs.getContext('webgl2', { antialias: true }) || cvs.getContext('webgl', { antialias: true });
    if (!gl || !glbUrl) return;
    const resp = await fetch(glbUrl);
    if (!resp.ok) throw new Error('GLB HTTP ' + resp.status);
    const scene = parseGlb4D(await resp.arrayBuffer());

    const vs = `attribute vec3 aPos; attribute vec3 aNorm; uniform mat4 uVP; uniform mat4 uM; varying vec3 vN;
      void main(){ vN = normalize(mat3(uM) * aNorm); gl_Position = uVP * uM * vec4(aPos, 1.0); }`;
    const fs = `precision mediump float; varying vec3 vN; uniform vec3 uCol; uniform vec3 uEm; uniform vec3 uEye; uniform float uPulse;
      void main(){
        vec3 n = normalize(vN);
        vec3 l1 = normalize(vec3(-0.6, 0.85, 0.7));
        vec3 l2 = normalize(vec3(0.75, 0.35, -0.5));
        float d1 = max(dot(n, l1), 0.0) * 0.75 + max(dot(-n, l1), 0.0) * 0.25;
        float d2 = max(dot(n, l2), 0.0) * 0.45;
        float rim = pow(1.0 - abs(dot(n, normalize(uEye))), 2.1) * (0.48 + 0.16 * uPulse);
        vec3 c = uCol * (0.24 + d1 + d2) + uEm * (0.85 + 0.22 * uPulse) + vec3(0.12, 0.78, 1.0) * rim;
        gl_FragColor = vec4(c / (c + vec3(0.62)), 1.0);
      }`;
    const comp = (t, s) => { const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); return sh; };
    const prog = gl.createProgram();
    gl.attachShader(prog, comp(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, comp(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(prog);

    const gpuMeshes = scene.meshDefs.map((prims) => prims.map((m) => {
      const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, m.pos, gl.STATIC_DRAW);
      const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, m.norm, gl.STATIC_DRAW);
      let ib = null, itype = 0, count = m.pos.length / 3;
      if (m.idx) {
        ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.idx, gl.STATIC_DRAW);
        itype = (m.idx instanceof Uint32Array) ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
        count = m.idx.length;
      }
      return { pb, nb, ib, itype, count, color: m.color, emissive: m.emissive };
    }));

    let yaw = 0.45, pitch = 0.22, dist = scene.radius * 2.55, target = scene.center.slice();
    let playing = true, dragging = false, lx = 0, ly = 0, shPan = false, animT = 0, lastNow = performance.now();

    el.querySelector('[data-act="play"]').onclick = (e) => {
      playing = !playing;
      e.target.textContent = playing ? '⏸ 4D Motion' : '▶ Play 4D';
    };
    el.querySelector('[data-act="reset"]').onclick = () => {
      yaw = 0.45; pitch = 0.22; dist = scene.radius * 2.55; target = scene.center.slice();
    };
    cvs.addEventListener('pointerdown', (e) => {
      dragging = true; lx = e.clientX; ly = e.clientY; shPan = e.shiftKey || e.button === 1;
      cvs.style.cursor = 'grabbing'; try { cvs.setPointerCapture(e.pointerId); } catch (_) {}
    });
    cvs.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
      if (shPan) { target[0] -= dx * 0.004 * dist; target[1] += dy * 0.004 * dist; }
      else { yaw -= dx * 0.009; pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.009)); }
    });
    const endD = () => { dragging = false; cvs.style.cursor = 'grab'; };
    cvs.addEventListener('pointerup', endD); cvs.addEventListener('pointercancel', endD);
    cvs.addEventListener('wheel', (e) => {
      e.preventDefault(); dist = Math.max(0.6, Math.min(40, dist * (e.deltaY > 0 ? 1.08 : 0.92)));
    }, { passive: false });

    const aPos = gl.getAttribLocation(prog, 'aPos'), aNorm = gl.getAttribLocation(prog, 'aNorm');
    const uVP = gl.getUniformLocation(prog, 'uVP'), uM = gl.getUniformLocation(prog, 'uM');
    const uCol = gl.getUniformLocation(prog, 'uCol'), uEm = gl.getUniformLocation(prog, 'uEm');
    const uEye = gl.getUniformLocation(prog, 'uEye'), uPulse = gl.getUniformLocation(prog, 'uPulse');

    function frame(now) {
      const dt = Math.min(0.05, Math.max(0, (now - lastNow) / 1000));
      lastNow = now;
      if (playing && !document.hidden) {
        animT += dt;
        if (!dragging) yaw += dt * 0.28;
      }
      if (!document.hidden && el.isConnected) {
        scene.evalWorld(animT);
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const w = Math.max(200, Math.round(cvs.clientWidth * dpr)), h = Math.max(160, Math.round(cvs.clientHeight * dpr));
        if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
        gl.viewport(0, 0, w, h);
        gl.clearColor(0.024, 0.036, 0.072, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.useProgram(prog);
        const [tx, ty, tz] = target;
        const ex = tx + dist * Math.cos(pitch) * Math.sin(yaw);
        const ey = ty + dist * Math.sin(pitch);
        const ez = tz + dist * Math.cos(pitch) * Math.cos(yaw);
        const fz = [ex - tx, ey - ty, ez - tz], fl = Math.hypot(...fz) || 1; fz[0] /= fl; fz[1] /= fl; fz[2] /= fl;
        const rx = [fz[2], 0, -fz[0]], rl = Math.hypot(...rx) || 1; rx[0] /= rl; rx[2] /= rl;
        const uy = [fz[1] * rx[2] - fz[2] * rx[1], fz[2] * rx[0] - fz[0] * rx[2], fz[0] * rx[1] - fz[1] * rx[0]];
        const view = [rx[0], uy[0], fz[0], 0, rx[1], uy[1], fz[1], 0, rx[2], uy[2], fz[2], 0, -(rx[0]*ex + rx[1]*ey + rx[2]*ez), -(uy[0]*ex + uy[1]*ey + uy[2]*ez), -(fz[0]*ex + fz[1]*ey + fz[2]*ez), 1];
        const f = 1 / Math.tan(Math.PI / 7.2), asp = w / Math.max(1, h), n = 0.05, fa = 250;
        const proj = [f/asp,0,0,0, 0,f,0,0, 0,0,(fa+n)/(n-fa),-1, 0,0,(2*fa*n)/(n-fa),0];
        const vp = m4Mul(proj, view);
        gl.uniformMatrix4fv(uVP, false, vp);
        gl.uniform3f(uEye, ex - tx, ey - ty, ez - tz);
        gl.uniform1f(uPulse, 0.5 + 0.5 * Math.sin(animT * 2.4));
        for (const nd of scene.nodes) {
          if (nd.mesh === undefined) continue;
          gl.uniformMatrix4fv(uM, false, nd.world);
          for (const m of gpuMeshes[nd.mesh]) {
            gl.bindBuffer(gl.ARRAY_BUFFER, m.pb); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
            gl.bindBuffer(gl.ARRAY_BUFFER, m.nb); gl.enableVertexAttribArray(aNorm); gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, 0, 0);
            gl.uniform3fv(uCol, m.color); gl.uniform3fv(uEm, m.emissive);
            if (m.ib) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.ib); gl.drawElements(gl.TRIANGLES, m.count, m.itype, 0); }
            else gl.drawArrays(gl.TRIANGLES, 0, m.count);
          }
        }
      }
      if (el.isConnected) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  function scan() { document.querySelectorAll('.lk-4d-viewer[data-glb]').forEach((el) => { mountViewer(el).catch((e) => console.warn('lk-4d-viewer:', e)); }); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', scan);
  else scan();
  window.mountLocalKoder4DViewers = scan;
})();
"""

