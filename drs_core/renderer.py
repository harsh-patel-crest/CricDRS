"""Optional analysis plots and a Three.js viewer using a CDN."""
from __future__ import annotations
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, Circle
from .metrology import DEFAULT_PITCH_LENGTH, STUMP_HEIGHT, WICKET_OUTER_HALF_W, STUMP_CENTER_HALF_W, BALL_RADIUS_M
from .portrait import render_broadcast_drs_video


def _proj(pts_3d: np.ndarray, K, dist, rvec, tvec, scale: float = 1.0) -> np.ndarray:
    pr, _ = cv2.projectPoints(np.asarray(pts_3d, dtype=np.float64), rvec, tvec, K, dist)
    return pr.reshape(-1, 2) * scale


def render_diagnostics_figure(
    frames: list[np.ndarray],
    cal: dict,
    drs: dict,
    out_png_path: str,
    pad_info: dict | None = None,
):
    """Four-panel fit diagnostics."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=140)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes.ravel():
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9")
        for sp in ax.spines.values():
            sp.set_color("#30363d")

    mid_kf = cal["mid_kf"]
    K, dist = cal["K"], cal["dist"]
    L = cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH)

    # Panel 1: 12-Keypoint Stump Calibration
    ax1 = axes[0, 0]
    fr_cal = cv2.cvtColor(frames[mid_kf["frame"]], cv2.COLOR_BGR2RGB)
    ax1.imshow(fr_cal)
    pts = mid_kf["pts_2d"]
    rep = mid_kf["reproj_2d"]
    ax1.scatter(pts[:, 0], pts[:, 1], c="#00e5ff", s=34, label="Detected (TFLite)", zorder=4)
    ax1.scatter(rep[:, 0], rep[:, 1], c="#ff4d6d", s=18, marker="x", label="PnP-LM Reproj", zorder=5)
    ax1.set_title(
        f"1. 12-Keypoint Stump Metrology (f={cal['f_locked']:.1f}px, RMSE={cal['median_rmse_px']:.2f}px)",
        color="#f0f6fc", fontsize=11, fontweight="bold"
    )
    ax1.legend(loc="lower right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#f0f6fc", fontsize=8)
    ax1.set_xlim(cal["W"] * 0.25, cal["W"] * 0.75)
    ax1.set_ylim(cal["H"] * 0.92, cal["H"] * 0.35)

    # Panel 2: Zoomed 2D Track Fit vs. Top-K Inliers
    ax2 = axes[0, 1]
    fr_imp = cv2.cvtColor(frames[drs["impact_frame"]], cv2.COLOR_BGR2RGB)
    ax2.imshow(fr_imp)
    inls = drs["inliers"]
    pre_obs = np.array([[d["u"], d["v"]] for d in inls if d["phase"] == "pre"])
    post_obs = np.array([[d["u"], d["v"]] for d in inls if d["phase"] == "post"])
    rv_i, tv_i = cal["rvecs"][drs["impact_frame"]], cal["tvecs"][drs["impact_frame"]]
    p_pre = _proj(drs["curves_3d"]["pre_bounce"], K, dist, rv_i, tv_i)
    p_post = _proj(drs["curves_3d"]["post_to_impact"], K, dist, rv_i, tv_i)
    p_proj = _proj(drs["curves_3d"]["projected_to_stumps"], K, dist, rv_i, tv_i)
    ax2.plot(p_pre[:, 0], p_pre[:, 1], color="#00e5ff", lw=2.2, label="RK4 Pre-Bounce Fit")
    ax2.plot(p_post[:, 0], p_post[:, 1], color="#ffb703", lw=2.2, label="RK4 Post-Bounce Fit")
    ax2.plot(p_proj[:, 0], p_proj[:, 1], color="#ff4d6d", lw=2.2, ls="--", label="Projected to Stumps")
    if len(pre_obs):
        ax2.scatter(pre_obs[:, 0], pre_obs[:, 1], c="#72efdd", s=38, edgecolors="k", zorder=5, label=f"Pre Inliers ({len(pre_obs)})")
    if len(post_obs):
        ax2.scatter(post_obs[:, 0], post_obs[:, 1], c="#ffd166", s=45, edgecolors="k", zorder=6, label=f"Post Inliers ({len(post_obs)})")
    if pad_info:
        pb = pad_info["pad_box"]
        ax2.add_patch(Rectangle((pb[0], pb[1]), pb[2] - pb[0], pb[3] - pb[1], fill=False, ec="#a371f7", lw=1.6, ls=":", label="Batter Pad Gate"))
    all_u = np.concatenate([p_pre[:, 0], p_proj[:, 0]])
    all_v = np.concatenate([p_pre[:, 1], p_proj[:, 1]])
    ax2.set_xlim(all_u.min() - 60, all_u.max() + 60)
    ax2.set_ylim(all_v.max() + 50, all_v.min() - 50)
    ax2.set_title(
        f"2. 2D Reprojection Fit (RMSE={drs['rmse_px']:.2f}px, Max={drs['max_err_px']:.2f}px)",
        color="#f0f6fc", fontsize=11, fontweight="bold"
    )
    ax2.legend(loc="lower right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#f0f6fc", fontsize=8)

    # Panel 3: Top-Down 2D Pitch Map
    ax3 = axes[1, 0]
    ax3.add_patch(Rectangle((-1.52, 0.0), 3.04, L, color="#c2a47c", alpha=0.22))
    ax3.add_patch(Rectangle((-WICKET_OUTER_HALF_W, 0.0), 2 * WICKET_OUTER_HALF_W, L, color="#38bdf8", alpha=0.20, label="LBW Corridor (±11.4cm)"))
    # Length zones (Yorker, Full, Good, Short)
    for y_z, lbl in [(L - 2.0, "Yorker"), (L - 5.0, "Full"), (L - 8.0, "Good"), (L - 11.0, "Short")]:
        ax3.axhline(y_z, color="#484f58", ls=":", lw=1)
        ax3.text(-1.15, y_z + 0.15, lbl, color="#8b949e", fontsize=8)
    c_pre = np.array(drs["curves_3d"]["pre_bounce"])
    c_post = np.array(drs["curves_3d"]["post_to_impact"])
    c_proj = np.array(drs["curves_3d"]["projected_to_stumps"])
    ax3.plot(c_pre[:, 0], c_pre[:, 1], color="#00e5ff", lw=2.2)
    ax3.plot(c_post[:, 0], c_post[:, 1], color="#ffb703", lw=2.5)
    ax3.plot(c_proj[:, 0], c_proj[:, 1], color="#ff4d6d", lw=2.5, ls="--")
    rb, rimp, rst = drs["r_bounce"], drs["r_impact"], drs["r_stumps"]
    ax3.scatter([rb[0]], [rb[1]], c="#00f5d4", s=85, edgecolors="w", zorder=6, label=f"Bounce ({drs['bounce_dist_from_stumps_m']:.2f}m)")
    ax3.scatter([rimp[0]], [rimp[1]], c="#ffb703", s=85, edgecolors="w", zorder=6, label=f"Impact ({drs['impact_dist_from_stumps_m']:.2f}m)")
    ax3.scatter([rst[0]], [rst[1]], c="#ff4d6d", s=95, edgecolors="w", zorder=7, label=f"Stumps (X={rst[0]*100:+.1f}cm)")
    ax3.set_xlim(-1.25, 1.25)
    ax3.set_ylim(-0.5, L + 0.8)
    ax3.set_xlabel("Lateral X (m)   [← OFF (RHB)   |   LEG (RHB) →]", color="#c9d1d9", fontsize=9)
    ax3.set_ylabel("Pitch Y (m from bowler's stumps)", color="#c9d1d9", fontsize=9)
    ax3.set_title(
        f"3. Top-Down Pitch Map  ({drs['release_speed_kmh']:.1f} → {drs['arrival_speed_kmh']:.1f} km/h | Seam {drs['seam_deviation_deg']:+.1f}°)",
        color="#f0f6fc", fontsize=11, fontweight="bold"
    )
    ax3.legend(loc="lower right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#f0f6fc", fontsize=8)

    # Panel 4: Stump-Plane Arrival + 1σ / 2σ Jacobian Uncertainty Ellipses
    ax4 = axes[1, 1]
    # Draw official 3 stumps + bails
    for xs in (-STUMP_CENTER_HALF_W, 0.0, STUMP_CENTER_HALF_W):
        ax4.add_patch(Rectangle((xs - 0.0175, 0.0), 0.035, STUMP_HEIGHT, color="#e9d8a6", alpha=0.85))
    ax4.add_patch(Rectangle((-WICKET_OUTER_HALF_W, 0.0), 2 * WICKET_OUTER_HALF_W, STUMP_HEIGHT, fill=False, ec="#f0f6fc", lw=1.6, ls="--", label="Stump box (centre test)"))
    ax4.add_patch(Rectangle((-WICKET_OUTER_HALF_W - BALL_RADIUS_M, 0.0), 2 * (WICKET_OUTER_HALF_W + BALL_RADIUS_M), STUMP_HEIGHT + BALL_RADIUS_M, fill=False, ec="#ffb703", lw=1.2, ls=":", label="Umpire's Call Margin"))

    # Covariance ellipses
    cov = np.array(drs["uncertainty"]["cov_xz"], dtype=np.float64)
    vals, vecs = np.linalg.eigh(cov)
    ang = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))
    for n_sig, al, ls in [(1, 0.30, "-"), (2, 0.14, "--")]:
        w_e = 2.0 * n_sig * np.sqrt(max(1e-8, vals[1]))
        h_e = 2.0 * n_sig * np.sqrt(max(1e-8, vals[0]))
        ax4.add_patch(Ellipse((rst[0], rst[2]), w_e, h_e, angle=ang, facecolor="#ff4d6d", edgecolor="#ff4d6d", alpha=al, lw=1.5, ls=ls))

    ax4.add_patch(Circle((rst[0], rst[2]), BALL_RADIUS_M, facecolor="#e63946", edgecolor="#ffffff", lw=1.8, zorder=7, label="Predicted Ball (7.2cm)"))
    v = drs["verdict"]
    ax4.set_xlim(-0.55, 0.55)
    ax4.set_ylim(-0.05, 1.05)
    ax4.set_aspect("equal", adjustable="box")
    ax4.set_xlabel("Stump Plane X (m)   [← OFF (RHB) | LEG →]", color="#c9d1d9", fontsize=9)
    ax4.set_ylabel("Height Z (m)", color="#c9d1d9", fontsize=9)
    ax4.set_title(
        f"4. Stump Arrival & 1σ/2σ Uncertainty | {v['wickets']} (Hit Prob: {drs['uncertainty']['prob_hitting_pct']:.0f}%)",
        color="#f0f6fc", fontsize=11, fontweight="bold"
    )
    ax4.legend(loc="upper right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#f0f6fc", fontsize=8)

    fig.suptitle(
        f"CricDRS estimate  —  Pitching: {v['pitching']}  |  Impact: {v['impact']}  |  Wickets: {v['wickets']}  →  {v['decision']} ({drs['batter_hand']})",
        color="#ffffff", fontsize=13, fontweight="bold", y=0.985
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_png_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_3d_studio_html(drs: dict, cal: dict, out_html_path: str):
    """Generate a CDN-backed interactive Three.js 3D DRS Replay Studio."""
    bundle = {
        "pitch_length": cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH),
        "stump_height": STUMP_HEIGHT,
        "wicket_half_w": WICKET_OUTER_HALF_W,
        "stump_center_half_w": STUMP_CENTER_HALF_W,
        "ball_radius": BALL_RADIUS_M,
        "cam_pos": cal["median_cam_pos"].tolist(),
        "drs": drs,
    }
    data_json = json.dumps(bundle)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CricDRS — Interactive 3D LBW Replay Studio</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ background: #0a0f18; color: #f1f5f9; overflow: hidden; }}
  #canvas-wrap {{ position: fixed; inset: 0; }}
  .hud-top {{ position: fixed; top: 16px; left: 16px; background: rgba(12,18,29,0.88); border: 1px solid rgba(148,163,184,0.22); border-radius: 12px; padding: 14px 18px; backdrop-filter: blur(8px); min-width: 310px; }}
  .hud-title {{ font-size: 12px; letter-spacing: 1.4px; text-transform: uppercase; color: #38bdf8; font-weight: 700; margin-bottom: 6px; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 8px; }}
  .m-box {{ background: rgba(30,41,59,0.75); border-radius: 8px; padding: 8px 10px; }}
  .m-lbl {{ font-size: 10px; color: #94a3b8; text-transform: uppercase; }}
  .m-val {{ font-size: 16px; font-weight: 700; color: #f8fafc; margin-top: 2px; }}
  .hud-verdict {{ position: fixed; top: 16px; right: 16px; background: rgba(12,18,29,0.90); border: 1px solid rgba(148,163,184,0.22); border-radius: 12px; padding: 14px 18px; backdrop-filter: blur(8px); width: 270px; }}
  .v-row {{ display: flex; justify-content: space-between; align-items: center; margin: 8px 0; font-size: 13px; }}
  .badge {{ padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 12px; color: #fff; }}
  .b-red {{ background: #dc2626; }} .b-amb {{ background: #d97706; }} .b-grn {{ background: #16a34a; }}
  .controls {{ position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%); display: flex; align-items: center; gap: 10px; background: rgba(12,18,29,0.90); border: 1px solid rgba(148,163,184,0.22); border-radius: 999px; padding: 10px 18px; backdrop-filter: blur(8px); }}
  button {{ background: #1e293b; color: #f1f5f9; border: 1px solid #334155; border-radius: 999px; padding: 6px 13px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  button:hover, button.active {{ background: #0284c7; border-color: #38bdf8; }}
  input[type=range] {{ width: 170px; accent-color: #38bdf8; }}
</style>
</head>
<body>
<div id="canvas-wrap"></div>

<div class="hud-top">
  <div class="hud-title">CricDRS 3D Ball Tracking Studio</div>
  <div style="font-size:12px;color:#cbd5e1;" id="sub-meta"></div>
  <div class="metrics-grid">
    <div class="m-box"><div class="m-lbl">Release</div><div class="m-val" id="m-speed">--</div></div>
    <div class="m-box"><div class="m-lbl">Bounce</div><div class="m-val" id="m-bounce">--</div></div>
    <div class="m-box"><div class="m-lbl">Seam</div><div class="m-val" id="m-seam">--</div></div>
  </div>
</div>

<div class="hud-verdict">
  <div class="hud-title" id="v-title">MODEL ESTIMATE</div>
  <div class="v-row"><span>PITCHING</span><span class="badge" id="b-pitch">--</span></div>
  <div class="v-row"><span>IMPACT</span><span class="badge" id="b-imp">--</span></div>
  <div class="v-row"><span>WICKETS</span><span class="badge" id="b-wkt">--</span></div>
  <div style="border-top:1px solid #334155;margin-top:10px;padding-top:8px;display:flex;justify-content:space-between;align-items:center;">
    <span style="font-size:12px;color:#94a3b8;" id="v-prob">--</span>
    <span class="badge" id="b-dec">--</span>
  </div>
</div>

<div class="controls">
  <button id="btn-play">Pause</button>
  <input id="scrub" type="range" min="0" max="1" step="0.005" value="1" />
  <button onclick="setCam('bowler')">Bowler</button>
  <button onclick="setCam('batter')">Batter</button>
  <button onclick="setCam('side')">Side-On</button>
  <button onclick="setCam('top')">Pitch Map</button>
</div>

<script src="https://unpkg.com/three@0.160.0/build/three.min.js"></script>
<script>
const DATA = {data_json};
const D = DATA.drs;
const L = DATA.pitch_length;

function badgeCls(txt) {{
  const u = txt.toUpperCase();
  if (u === 'OUT' || u === 'HITTING' || u === 'IN LINE') return 'badge b-red';
  if (u.includes('UMPIRE')) return 'badge b-amb';
  return 'badge b-grn';
}}
document.getElementById('sub-meta').textContent = `RK4 Drag Fit • ${{D.n_pre_inliers}} pre + ${{D.n_post_inliers}} post inliers • RMSE ${{D.rmse_px.toFixed(2)}} px`;
document.getElementById('m-speed').textContent = `${{D.release_speed_kmh.toFixed(1)}} km/h`;
document.getElementById('m-bounce').textContent = `${{D.bounce_dist_from_stumps_m.toFixed(2)}} m`;
document.getElementById('m-seam').textContent = `${{D.seam_deviation_deg >= 0 ? '+' : ''}}${{D.seam_deviation_deg.toFixed(1)}}°`;
document.getElementById('v-title').textContent = `MODEL ESTIMATE (${{D.batter_hand}})`;
for (const [id, val] of [['b-pitch', D.verdict.pitching], ['b-imp', D.verdict.impact], ['b-wkt', D.verdict.wickets], ['b-dec', D.verdict.decision]]) {{
  const el = document.getElementById(id); el.textContent = val; el.className = badgeCls(id === 'b-pitch' && val === 'OUTSIDE OFF' ? 'IN LINE' : val);
}}
document.getElementById('v-prob').textContent = `Hit Prob: ${{D.uncertainty.prob_hitting_pct.toFixed(0)}}% (±${{(D.uncertainty.stumps_sigma_x_m*100).toFixed(1)}}cm)`;

// World mapping: Cricket (X, Y, Z) -> Three.js (X, Z, -Y)
const to3 = (p) => new THREE.Vector3(p[0], p[2], -p[1]);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0a0f18);
const camera = new THREE.PerspectiveCamera(42, innerWidth / innerHeight, 0.1, 120);
const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.getElementById('canvas-wrap').appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.75));
const dir = new THREE.DirectionalLight(0xffffff, 0.9);
dir.position.set(8, 18, 6);
scene.add(dir);

// Outfield & Pitch
const turf = new THREE.Mesh(new THREE.PlaneGeometry(40, 48), new THREE.MeshStandardMaterial({{ color: 0x133322, roughness: 0.95 }}));
turf.rotation.x = -Math.PI / 2; turf.position.set(0, -0.01, -L/2);
scene.add(turf);

const pitch = new THREE.Mesh(new THREE.PlaneGeometry(3.05, L + 2.6), new THREE.MeshStandardMaterial({{ color: 0xb69567, roughness: 0.9 }}));
pitch.rotation.x = -Math.PI / 2; pitch.position.set(0, 0, -L/2);
scene.add(pitch);

// LBW Corridor
const corr = new THREE.Mesh(new THREE.PlaneGeometry(DATA.wicket_half_w * 2, L), new THREE.MeshBasicMaterial({{ color: 0x38bdf8, transparent: true, opacity: 0.25, side: THREE.DoubleSide }}));
corr.rotation.x = -Math.PI / 2; corr.position.set(0, 0.005, -L/2);
scene.add(corr);

// Crease lines & Stumps
function addLine(a, b, col=0xffffff) {{
  const g = new THREE.BufferGeometry().setFromPoints([to3(a), to3(b)]);
  scene.add(new THREE.Line(g, new THREE.LineBasicMaterial({{ color: col }})));
}}
for (const y of [0, 1.22, L - 1.22, L]) addLine([-1.32, y, 0.01], [1.32, y, 0.01], 0xe2e8f0);

const stumpMat = new THREE.MeshStandardMaterial({{ color: 0xfde68a }});
for (const y of [0, L]) {{
  for (const x of [-DATA.stump_center_half_w, 0, DATA.stump_center_half_w]) {{
    const s = new THREE.Mesh(new THREE.CylinderGeometry(0.017, 0.017, DATA.stump_height, 14), stumpMat);
    s.position.set(x, DATA.stump_height / 2, -y);
    scene.add(s);
  }}
}}

// Build Trajectory Tubes
function addTube(pts, col, r=0.022) {{
  const curve = new THREE.CatmullRomCurve3(pts.map(to3));
  const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 48, r, 10, false), new THREE.MeshStandardMaterial({{ color: col, emissive: col, emissiveIntensity: 0.35 }}));
  scene.add(mesh);
}}
addTube(D.curves_3d.pre_bounce, 0x38bdf8, 0.020);
addTube(D.curves_3d.post_to_impact, 0xfbbf24, 0.023);
addTube(D.curves_3d.projected_to_stumps, 0xef4444, 0.024);

// Bounce, Impact & Stump markers
function addMarker(p, col, r=0.055) {{
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 20), new THREE.MeshStandardMaterial({{ color: col, emissive: col, emissiveIntensity: 0.4 }}));
  m.position.copy(to3(p)); scene.add(m);
}}
addMarker(D.r_bounce, 0x2dd4bf, 0.05);
addMarker(D.r_impact, 0xfbbf24, 0.055);
addMarker(D.r_stumps, 0xef4444, DATA.ball_radius * 1.15);

// 1-sigma uncertainty ring at stump plane
const uPts = [];
const sx = D.uncertainty.stumps_sigma_x_m, sz = D.uncertainty.stumps_sigma_z_m;
for (let i = 0; i <= 48; i++) {{
  const a = (i / 48) * Math.PI * 2;
  uPts.push(to3([D.r_stumps[0] + sx * Math.cos(a), L, D.r_stumps[2] + sz * Math.sin(a)]));
}}
scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(uPts), new THREE.LineBasicMaterial({{ color: 0xfb7185 }})));

// Animated Ball
const fullPts = [...D.curves_3d.pre_bounce, ...D.curves_3d.post_to_impact, ...D.curves_3d.projected_to_stumps].map(to3);
const ball = new THREE.Mesh(new THREE.SphereGeometry(DATA.ball_radius * 1.35, 20, 20), new THREE.MeshStandardMaterial({{ color: 0xdc2626, roughness: 0.35 }}));
scene.add(ball);

// Camera Presets + Simple Drag Orbit
let target = new THREE.Vector3(0, 0.5, -L * 0.65);
let theta = 0.0, phi = 1.42, radius = 20.0;
function setCam(mode) {{
  if (mode === 'bowler') {{ target.set(0, 0.5, -L * 0.62); theta = 0.02; phi = 1.44; radius = 18.5; }}
  if (mode === 'batter') {{ target.set(0, 0.45, -L * 0.85); theta = Math.PI + 0.08; phi = 1.42; radius = 6.5; }}
  if (mode === 'side')   {{ target.set(0, 0.7, -L * 0.55); theta = Math.PI / 2; phi = 1.42; radius = 17.5; }}
  if (mode === 'top')    {{ target.set(0, 0.0, -L * 0.55); theta = 0.0; phi = 0.08; radius = 24.0; }}
}}
setCam('bowler');

let drag = false, px = 0, py = 0;
renderer.domElement.addEventListener('pointerdown', e => {{ drag = true; px = e.clientX; py = e.clientY; }});
window.addEventListener('pointerup', () => drag = false);
window.addEventListener('pointermove', e => {{
  if (!drag) return;
  theta -= (e.clientX - px) * 0.007;
  phi = Math.max(0.06, Math.min(1.54, phi - (e.clientY - py) * 0.007));
  px = e.clientX; py = e.clientY;
}});
renderer.domElement.addEventListener('wheel', e => {{ radius = Math.max(3.5, Math.min(35, radius + e.deltaY * 0.01)); }});

let playing = true, prog = 0.0;
const scrub = document.getElementById('scrub');
const btnPlay = document.getElementById('btn-play');
btnPlay.onclick = () => {{ playing = !playing; btnPlay.textContent = playing ? 'Pause' : 'Play'; }};
scrub.oninput = () => {{ playing = false; btnPlay.textContent = 'Play'; prog = parseFloat(scrub.value); }};

function animate() {{
  requestAnimationFrame(animate);
  if (playing) {{ prog = (prog + 0.006) % 1.0; scrub.value = prog.toFixed(3); }}
  const idx = Math.min(fullPts.length - 1, Math.floor(prog * (fullPts.length - 1)));
  ball.position.copy(fullPts[idx]);
  camera.position.set(
    target.x + radius * Math.sin(phi) * Math.sin(theta),
    target.y + radius * Math.cos(phi),
    target.z + radius * Math.sin(phi) * Math.cos(theta)
  );
  camera.lookAt(target);
  renderer.render(scene, camera);
}}
window.addEventListener('resize', () => {{ camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); }});
animate();
</script>
</body>
</html>"""
    with open(out_html_path, "w") as fp:
        fp.write(html)
