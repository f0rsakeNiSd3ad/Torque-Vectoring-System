import { useState, useEffect, useRef, useCallback } from "react";

/* ═══════════════════════════════════════════════════════════════════
   VEHICLE PARAMETERS
═══════════════════════════════════════════════════════════════════ */
const P = {
  m: 1900, Iz: 2800, lf: 1.4, lr: 1.55, tw: 1.65,
  Cf: 85000, Cr: 92000, R: 0.33,
  MAX_T: 2200, MAX_MZ: 6000,
  MU: 0.85, g: 9.81,
};
const L = P.lf + P.lr;
const DT = 0.016; // ~62.5 Hz sim

/* ═══════════════════════════════════════════════════════════════════
   TIRE MODEL (Pacejka simplified)
═══════════════════════════════════════════════════════════════════ */
function pacejka(alpha, Fz, mu = P.MU) {
  const D = mu * Fz;
  const C = 1.3, B = 10.0, E = -1.5;
  return D * Math.sin(C * Math.atan(B * alpha - E * (B * alpha - Math.atan(B * alpha))));
}

/* ═══════════════════════════════════════════════════════════════════
   VEHICLE DYNAMICS  (7-DOF: x, y, ψ, vx, vy, r, + wheel slips)
═══════════════════════════════════════════════════════════════════ */
function dynamics(s, torques, steer) {
  const { x, y, psi, vx, vy, r } = s;
  const vxS = Math.max(vx, 0.5);

  // Wheel normal loads (simplified, static)
  const Fz_f = (P.m * P.g * P.lr) / (2 * L);
  const Fz_r = (P.m * P.g * P.lf) / (2 * L);

  // Slip angles
  const alpha_f = Math.atan2(vy + P.lf * r, vxS) - steer;
  const alpha_r = Math.atan2(vy - P.lr * r, vxS);

  // Lateral tire forces
  const Fy_f = -pacejka(alpha_f, Fz_f);
  const Fy_r = -pacejka(alpha_r, Fz_r);

  // Longitudinal forces from torques
  const Fx_FL = torques[0] / P.R, Fx_FR = torques[1] / P.R;
  const Fx_RL = torques[2] / P.R, Fx_RR = torques[3] / P.R;
  const Fx_f = Fx_FL + Fx_FR, Fx_r = Fx_RL + Fx_RR;

  // Differential yaw moment from torque vectoring
  const dT_f = torques[1] - torques[0]; // FR - FL
  const dT_r = torques[3] - torques[2]; // RR - RL
  const Mz_tv = (dT_f + dT_r) * (P.tw / 2) / P.R;

  // EOM
  const ax = (Fx_f * Math.cos(steer) + Fx_r - Fy_f * Math.sin(steer)) / P.m + vy * r;
  const ay = (Fy_f * Math.cos(steer) + Fy_r + Fx_f * Math.sin(steer)) / P.m - vx * r;
  const ar = (P.lf * (Fy_f * Math.cos(steer) + Fx_f * Math.sin(steer)) - P.lr * Fy_r + Mz_tv) / P.Iz;

  return {
    x:   x   + DT * (vx * Math.cos(psi) - vy * Math.sin(psi)),
    y:   y   + DT * (vx * Math.sin(psi) + vy * Math.cos(psi)),
    psi: psi + DT * r,
    vx:  Math.max(2, vx + DT * ax),
    vy:  vy  + DT * ay,
    r:   r   + DT * ar,
    alpha_f, alpha_r, Fy_f, Fy_r, Mz_tv, ax, ay,
  };
}

/* ═══════════════════════════════════════════════════════════════════
   ALGORITHMS
═══════════════════════════════════════════════════════════════════ */
function mpc(s, r_d, T_base) {
  let bestMz = 0, bestCost = Infinity;
  for (let mz = -P.MAX_MZ; mz <= P.MAX_MZ; mz += 400) {
    const r1 = s.r + DT * mz / P.Iz;
    const r2 = r1 + DT * mz / P.Iz;
    const r3 = r2 + DT * mz / P.Iz;
    const cost = (r_d-r1)**2*1 + (r_d-r2)**2*1.5 + (r_d-r3)**2*2 + mz**2*0.00002;
    if (cost < bestCost) { bestCost = cost; bestMz = mz; }
  }
  return bestMz;
}

function smc(s, r_d) {
  const lambda = 6, K = 5000, phi = 0.08;
  const e = r_d - s.r;
  const eDot = (r_d - s.r) / DT;
  const surf = e + lambda * eDot * DT;
  return P.Iz * (K * Math.tanh(surf / phi));
}

function dyc(s, r_d) {
  const Kp = 3500, Kd = 600;
  const e = r_d - s.r;
  return Math.max(-P.MAX_MZ, Math.min(P.MAX_MZ, Kp * e + Kd * e / DT * 0.02));
}

function fuzzy(s, r_d) {
  const e = r_d - s.r;
  const en = Math.max(-1, Math.min(1, e / 0.6));
  const muNB = Math.max(0, -en - 0.5) * 2;
  const muNS = Math.max(0, Math.min(1, (-en) * 2));
  const muZ  = Math.max(0, 1 - Math.abs(en) * 3);
  const muPS = Math.max(0, Math.min(1, en * 2));
  const muPB = Math.max(0, en - 0.5) * 2;
  const out  = (-P.MAX_MZ*muNB - P.MAX_MZ*0.5*muNS + 0*muZ + P.MAX_MZ*0.5*muPS + P.MAX_MZ*muPB);
  const wSum = muNB + muNS + muZ + muPS + muPB;
  return wSum > 0 ? out / wSum : 0;
}

function rlPolicy(s, r_d, steer) {
  // Simulated learned policy (approximates SAC-trained network)
  const e = r_d - s.r;
  const beta = Math.atan2(s.vy, Math.max(s.vx, 1));
  const v = [e, beta, steer, s.r, s.vy / s.vx];
  const w = [4500, -2200, 1800, -600, -900];
  const raw = v.reduce((a, vi, i) => a + vi * w[i], 0);
  return Math.tanh(raw / 3000) * P.MAX_MZ;
}

/* ═══════════════════════════════════════════════════════════════════
   CONTROL ALLOCATOR  (Weighted Least Squares)
═══════════════════════════════════════════════════════════════════ */
function allocate(Mz, T_driver, front_bias = 0.45) {
  const base_f = T_driver * front_bias / 2;
  const base_r = T_driver * (1 - front_bias) / 2;
  const dT_f = (Mz * P.R) / (P.tw * 2) * 0.35;
  const dT_r = (Mz * P.R) / (P.tw * 2) * 0.65;
  return [
    Math.max(-P.MAX_T, Math.min(P.MAX_T, base_f - dT_f)),
    Math.max(-P.MAX_T, Math.min(P.MAX_T, base_f + dT_f)),
    Math.max(-P.MAX_T, Math.min(P.MAX_T, base_r - dT_r)),
    Math.max(-P.MAX_T, Math.min(P.MAX_T, base_r + dT_r)),
  ];
}

/* ═══════════════════════════════════════════════════════════════════
   TRACK  (figure-8 / stadium oval)
═══════════════════════════════════════════════════════════════════ */
function makeTrack() {
  const pts = [];
  for (let i = 0; i < 300; i++) {
    const t = (i / 300) * Math.PI * 2;
    pts.push({
      x: 130 * Math.cos(t) + 35 * Math.cos(3 * t) * 0.4,
      y: 90  * Math.sin(t) + 20 * Math.sin(2 * t),
    });
  }
  return pts;
}
const TRACK = makeTrack();

function getTarget(s) {
  let best = 0, bestD = Infinity;
  TRACK.forEach((p, i) => {
    const d = (p.x - s.x) ** 2 + (p.y - s.y) ** 2;
    if (d < bestD) { bestD = d; best = i; }
  });
  const ahead = TRACK[(best + 6) % TRACK.length];
  const dx = ahead.x - s.x, dy = ahead.y - s.y;
  let err = Math.atan2(dy, dx) - s.psi;
  while (err >  Math.PI) err -= 2 * Math.PI;
  while (err < -Math.PI) err += 2 * Math.PI;
  return Math.max(-1.4, Math.min(1.4, err * 1.6));
}

/* ═══════════════════════════════════════════════════════════════════
   UI COMPONENTS
═══════════════════════════════════════════════════════════════════ */
const AMBER = "#f5a623";
const TEAL  = "#00d4aa";
const RED   = "#ff4757";
const DIM   = "#8899aa";

function SegDisplay({ value, digits = 4, unit = "", color = AMBER }) {
  const str = typeof value === "number"
    ? (value >= 0 ? "+" : "") + value.toFixed(1)
    : String(value);
  return (
    <span style={{ fontFamily: "'Courier New', monospace", color, fontSize: 22, letterSpacing: 2,
      textShadow: `0 0 12px ${color}88`, filter: "contrast(1.1)" }}>
      {str}<span style={{ fontSize: 11, marginLeft: 3, opacity: 0.7 }}>{unit}</span>
    </span>
  );
}

function ArcGauge({ value, min, max, label, unit, color, size = 100 }) {
  const pct   = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const R     = 38, cx = size / 2, cy = size / 2 + 6;
  const start = Math.PI * 0.75, sweep = Math.PI * 1.5;
  const angle = start + pct * sweep;
  const arc   = (a) => [cx + R * Math.cos(a), cy + R * Math.sin(a)];
  const [x0, y0] = arc(start);
  const [x1, y1] = arc(start + sweep);
  const [nx, ny] = arc(angle);
  const laf   = sweep * pct > Math.PI ? 1 : 0;
  const laf0  = sweep > Math.PI ? 1 : 0;
  return (
    <div style={{ textAlign: "center" }}>
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        <path d={`M ${x0} ${y0} A ${R} ${R} 0 ${laf0} 1 ${x1} ${y1}`}
          fill="none" stroke="#1a2535" strokeWidth="7" strokeLinecap="round"/>
        {pct > 0.01 && (
          <path d={`M ${x0} ${y0} A ${R} ${R} 0 ${laf} 1 ${nx} ${ny}`}
            fill="none" stroke={color} strokeWidth="7" strokeLinecap="round"
            style={{ filter: `drop-shadow(0 0 4px ${color})` }}/>
        )}
        <circle cx={nx} cy={ny} r="4" fill={color}
          style={{ filter: `drop-shadow(0 0 6px ${color})` }}/>
        <text x={cx} y={cy + 6} textAnchor="middle"
          style={{ fill: color, fontSize: 13, fontFamily: "monospace", fontWeight: 700 }}>
          {typeof value === "number" ? (Math.abs(value) < 100 ? value.toFixed(1) : Math.round(value)) : value}
        </text>
        <text x={cx} y={cy + 18} textAnchor="middle"
          style={{ fill: "#ffffff44", fontSize: 7, fontFamily: "monospace", letterSpacing: 1 }}>
          {unit}
        </text>
      </svg>
      <div style={{ color: DIM, fontSize: 8, fontFamily: "monospace", letterSpacing: 2,
        marginTop: -8, textTransform: "uppercase" }}>{label}</div>
    </div>
  );
}

function WheelTorqueViz({ torques }) {
  const max = P.MAX_T;
  const labels = ["FL", "FR", "RL", "RR"];
  const positions = [[0, 0], [1, 0], [0, 1], [1, 1]];
  return (
    <svg width="180" height="130" viewBox="0 0 180 130">
      {/* Car body */}
      <rect x="55" y="22" width="70" height="86" rx="10"
        fill="#0d1e30" stroke="#1e3a55" strokeWidth="1.5"/>
      <rect x="65" y="30" width="50" height="30" rx="6" fill="#0a1828" stroke="#1a3050" strokeWidth="1"/>
      {/* Windshield glare */}
      <line x1="68" y1="32" x2="75" y2="58" stroke="#ffffff08" strokeWidth="8" strokeLinecap="round"/>

      {labels.map((lbl, i) => {
        const t     = torques[i] || 0;
        const [col, row] = positions[i];
        const wx    = col === 0 ? 20 : 138;
        const wy    = row === 0 ? 25 : 88;
        const pct   = Math.abs(t) / max;
        const color = t > 100 ? TEAL : t < -100 ? RED : "#334455";
        const glow  = t > 100 ? `0 0 8px ${TEAL}` : t < -100 ? `0 0 8px ${RED}` : "none";
        return (
          <g key={lbl}>
            <rect x={wx} y={wy} width="22" height="17" rx="4"
              fill={color} opacity={0.15 + pct * 0.7}
              style={{ filter: glow ? `drop-shadow(${glow})` : "none" }}/>
            <rect x={wx} y={wy} width="22" height="17" rx="4"
              fill="none" stroke={color} strokeWidth="1.5" opacity={0.5 + pct * 0.5}/>
            {/* Fill bar */}
            <rect x={wx + 2} y={wy + 13} width={Math.max(0, pct * 18)} height="2" rx="1" fill={color}/>
            <text x={wx + 11} y={wy + 11} textAnchor="middle"
              style={{ fill: "#cde", fontSize: 7, fontFamily: "monospace" }}>
              {lbl}
            </text>
          </g>
        );
      })}

      {/* Torque value labels */}
      {labels.map((lbl, i) => {
        const t   = torques[i] || 0;
        const [col, row] = positions[i];
        const tx  = col === 0 ? 42 : 135;
        const ty  = row === 0 ? 47 : 110;
        return (
          <text key={`v${i}`} x={tx} y={ty} textAnchor="middle"
            style={{ fill: t > 0 ? TEAL : t < 0 ? RED : DIM,
              fontSize: 7, fontFamily: "monospace" }}>
            {t > 0 ? "+" : ""}{Math.round(t)}
          </text>
        );
      })}
    </svg>
  );
}

function AlgoButton({ name, active, onClick, desc }) {
  return (
    <button onClick={onClick} style={{
      background: active ? "#001e2e" : "transparent",
      border: `1px solid ${active ? TEAL : "#1e3550"}`,
      color: active ? TEAL : DIM,
      padding: "5px 10px", borderRadius: 4, cursor: "pointer",
      fontFamily: "monospace", fontSize: 9, letterSpacing: 1,
      textTransform: "uppercase", transition: "all 0.15s",
      boxShadow: active ? `0 0 10px ${TEAL}33` : "none",
    }}>
      {name}
    </button>
  );
}

function TorqueBar({ label, value, max, color }) {
  const pct = Math.min(1, Math.abs(value) / max);
  const pos = value >= 0;
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 5 }}>
      <div style={{ width: 18, textAlign: "right", color: DIM, fontSize: 8, fontFamily: "monospace" }}>{label}</div>
      <div style={{ flex: 1, height: 10, background: "#0a1525", borderRadius: 5, position: "relative", overflow: "hidden" }}>
        <div style={{
          position: "absolute",
          left: pos ? "50%" : `${50 - pct * 50}%`,
          width: `${pct * 50}%`,
          height: "100%",
          background: color || (pos ? TEAL : RED),
          borderRadius: 3,
          boxShadow: `0 0 6px ${pos ? TEAL : RED}88`,
          transition: "all 0.05s",
        }}/>
        <div style={{ position: "absolute", left: "50%", top: 0, width: 1, height: "100%", background: "#1e3040" }}/>
      </div>
      <div style={{ width: 48, textAlign: "right", color: pos ? TEAL : RED, fontSize: 8, fontFamily: "monospace" }}>
        {value > 0 ? "+" : ""}{value.toFixed(0)}Nm
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════
   MAIN APP
═══════════════════════════════════════════════════════════════════ */
const ALGOS = [
  { id: "mpc",   name: "MPC",         desc: "Model Predictive Control — 3-step horizon optimizer" },
  { id: "smc",   name: "SMC",         desc: "Sliding Mode Control — robust yaw surface tracking" },
  { id: "dyc",   name: "DYC+PID",     desc: "Direct Yaw Moment Control with PID" },
  { id: "fuzzy", name: "Fuzzy",       desc: "Fuzzy Logic — rule-based membership inference" },
  { id: "rl",    name: "RL Policy",   desc: "Reinforcement Learning policy (SAC-trained sim)" },
];

export default function TorqueVectoringSim() {
  const canvasRef = useRef(null);
  const stateRef  = useRef({ x: 130, y: 0, psi: Math.PI * 0.5, vx: 10, vy: 0, r: 0,
    alpha_f: 0, alpha_r: 0, Fy_f: 0, Fy_r: 0, Mz_tv: 0, ax: 0, ay: 0 });
  const trailRef  = useRef([]);
  const animRef   = useRef(null);
  const fpsRef    = useRef(0);
  const lastRef   = useRef(performance.now());
  const frameRef  = useRef(0);

  const [algo,    setAlgo]    = useState("mpc");
  const [tvOn,    setTvOn]    = useState(true);
  const [speed,   setSpeed]   = useState(55);
  const [running, setRunning] = useState(true);
  const [disp,    setDisp]    = useState({
    vx: 36, r: 0, slip: 0, Mz: 0, ay: 0, torques: [500,500,500,500], fps: 60
  });

  /* ── SIMULATION STEP ── */
  const step = useCallback(() => {
    const s = stateRef.current;
    const r_d   = getTarget(s);
    const steer = Math.max(-0.45, Math.min(0.45, r_d * 0.28));
    const T_drv = (speed / 100) * P.MAX_T * 1.1;

    let Mz = 0;
    if (tvOn) {
      switch (algo) {
        case "mpc":   Mz = mpc(s, r_d, T_drv); break;
        case "smc":   Mz = smc(s, r_d);         break;
        case "dyc":   Mz = dyc(s, r_d);         break;
        case "fuzzy": Mz = fuzzy(s, r_d);       break;
        case "rl":    Mz = rlPolicy(s, r_d, steer); break;
      }
    }
    Mz = Math.max(-P.MAX_MZ, Math.min(P.MAX_MZ, Mz));

    const torques = tvOn
      ? allocate(Mz, T_drv)
      : [T_drv / 4, T_drv / 4, T_drv / 4, T_drv / 4];

    const ns = dynamics(s, torques, steer);
    stateRef.current = ns;
    trailRef.current = [...trailRef.current.slice(-400), { x: ns.x, y: ns.y }];

    setDisp({
      vx:     ns.vx * 3.6,
      r:      ns.r,
      slip:   ns.alpha_r * 180 / Math.PI,
      Mz,
      ay:     ns.ay,
      torques,
      fps:    fpsRef.current,
    });
  }, [algo, tvOn, speed]);

  /* ── CANVAS RENDER ── */
  useEffect(() => {
    const cvs = canvasRef.current;
    if (!cvs) return;
    const ctx = cvs.getContext("2d");
    const W = cvs.width, H = cvs.height;
    const cx = W / 2, cy = H / 2;
    const sc = 1.45;
    const toS = (x, y) => [cx + x * sc, cy - y * sc];

    // Background
    ctx.fillStyle = "#060f1c";
    ctx.fillRect(0, 0, W, H);

    // Subtle grid
    ctx.strokeStyle = "#0c1e30"; ctx.lineWidth = 1;
    for (let gx = 0; gx < W; gx += 28) {
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
    }
    for (let gy = 0; gy < H; gy += 28) {
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
    }

    // Road (wide stroke)
    ctx.beginPath();
    TRACK.forEach((p, i) => {
      const [sx, sy] = toS(p.x, p.y);
      i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
    });
    ctx.closePath();
    ctx.strokeStyle = "#162540";
    ctx.lineWidth   = 22 * sc;
    ctx.stroke();

    // Road edge lines
    ctx.strokeStyle = "#1e3a60"; ctx.lineWidth = 1.5;
    ctx.beginPath();
    TRACK.forEach((p, i) => {
      const [sx, sy] = toS(p.x, p.y);
      i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
    });
    ctx.closePath(); ctx.stroke();

    // Center dashes
    ctx.strokeStyle = "#0e2540"; ctx.lineWidth = 1; ctx.setLineDash([6, 10]);
    ctx.beginPath();
    TRACK.forEach((p, i) => {
      const [sx, sy] = toS(p.x, p.y);
      i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
    });
    ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);

    // Trail
    const trail = trailRef.current;
    if (trail.length > 3) {
      for (let i = 1; i < trail.length; i++) {
        const alpha = i / trail.length;
        const [x0, y0] = toS(trail[i - 1].x, trail[i - 1].y);
        const [x1, y1] = toS(trail[i].x, trail[i].y);
        ctx.beginPath();
        ctx.strokeStyle = tvOn
          ? `rgba(0,212,170,${alpha * 0.55})`
          : `rgba(255,71,87,${alpha * 0.45})`;
        ctx.lineWidth = 2;
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
    }

    // Vehicle
    const s = stateRef.current;
    const [vx, vy] = toS(s.x, s.y);
    ctx.save();
    ctx.translate(vx, vy);
    ctx.rotate(-s.psi);

    // Car shadow
    ctx.shadowColor = tvOn ? TEAL : RED;
    ctx.shadowBlur  = 20;

    // Body
    const bw = 9, bl = 17;
    const grad = ctx.createLinearGradient(-bl, -bw, bl, bw);
    grad.addColorStop(0,   "#0e2040");
    grad.addColorStop(0.5, "#163060");
    grad.addColorStop(1,   "#0e2040");
    ctx.fillStyle = grad;
    ctx.beginPath(); ctx.roundRect(-bl, -bw, bl*2, bw*2, 4); ctx.fill();

    ctx.strokeStyle = tvOn ? TEAL : RED;
    ctx.lineWidth   = 1.5;
    ctx.shadowBlur  = 0;
    ctx.stroke();

    // Wheels
    const wpos = [[-bl+3,-bw-3],[bl-3,-bw-3],[-bl+3,bw+3],[bl-3,bw+3]];
    disp.torques.forEach((t, i) => {
      const [wx, wy] = wpos[i];
      const intensity = Math.min(1, Math.abs(t) / P.MAX_T);
      const wc = t > 200 ? `rgba(0,212,170,${0.3 + intensity*0.65})`
               : t < -200 ? `rgba(255,71,87,${0.6})`
               : "#1a2a3a";
      ctx.fillStyle = wc;
      ctx.beginPath(); ctx.roundRect(wx-5, wy-2.5, 10, 5, 2); ctx.fill();
      if (Math.abs(t) > 400) {
        ctx.strokeStyle = t > 0 ? TEAL : RED;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }
    });

    // Headlights
    ctx.fillStyle = "#ffffff55";
    ctx.beginPath(); ctx.ellipse(bl-1, -5, 2, 1.5, 0, 0, Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(bl-1,  5, 2, 1.5, 0, 0, Math.PI*2); ctx.fill();

    ctx.restore();

    // Yaw moment arc indicator
    const Mz = disp.Mz;
    if (Math.abs(Mz) > 200) {
      const rad = 26, arcSpan = Math.min(Math.PI * 0.85, Math.abs(Mz) / P.MAX_MZ * Math.PI);
      ctx.beginPath();
      ctx.strokeStyle = Mz > 0 ? TEAL : AMBER;
      ctx.lineWidth = 2.5;
      ctx.shadowColor = Mz > 0 ? TEAL : AMBER;
      ctx.shadowBlur  = 6;
      if (Mz > 0) ctx.arc(vx, vy, rad, -Math.PI/2, -Math.PI/2 + arcSpan);
      else         ctx.arc(vx, vy, rad, -Math.PI/2 - arcSpan, -Math.PI/2);
      ctx.stroke(); ctx.shadowBlur = 0;
    }

    // Speed readout on canvas
    ctx.fillStyle = tvOn ? `${TEAL}cc` : `${RED}cc`;
    ctx.font = "bold 11px monospace";
    ctx.textAlign = "left";
    ctx.fillText(`${(s.vx * 3.6).toFixed(0)} km/h`, 8, H - 10);

    // TV status
    ctx.fillStyle = tvOn ? TEAL : RED;
    ctx.font = "10px monospace";
    ctx.textAlign = "right";
    ctx.fillText(tvOn ? `TV: ${algo.toUpperCase()}` : "TV: OFF", W - 8, H - 10);

  }, [disp, tvOn, algo]);

  /* ── ANIMATION LOOP ── */
  useEffect(() => {
    if (!running) return;
    const loop = (now) => {
      const dt = now - lastRef.current;
      lastRef.current = now;
      frameRef.current++;
      if (frameRef.current % 30 === 0) fpsRef.current = Math.round(1000 / Math.max(dt, 1));
      step();
      animRef.current = requestAnimationFrame(loop);
    };
    animRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(animRef.current);
  }, [running, step]);

  const algoInfo = ALGOS.find(a => a.id === algo);

  return (
    <div style={{
      background: "#060f1c", minHeight: "100vh",
      color: "#c8ddf0", fontFamily: "'Courier New', monospace",
      padding: "14px", display: "flex", flexDirection: "column", gap: 12,
    }}>
      {/* ── HEADER ── */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
        <div>
          <div style={{ fontSize: 20, fontWeight: 900, letterSpacing: 4, color: TEAL,
            textShadow: `0 0 20px ${TEAL}66` }}>
            ⟁ TORQUE VECTORING CONTROL SYSTEM
          </div>
          <div style={{ fontSize: 9, color: "#3a5570", letterSpacing: 3, marginTop: 2 }}>
            REAL-TIME EV · AUTONOMOUS VEHICLE DYNAMICS SIMULATOR
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <div style={{ fontSize: 9, color: "#2a4560",
            border: "1px solid #1a3040", padding: "3px 8px", borderRadius: 3 }}>
            {disp.fps} FPS
          </div>
          <button onClick={() => setRunning(r => !r)} style={{
            background: running ? "#001830" : "#1a0008",
            border: `1px solid ${running ? TEAL : RED}`,
            color: running ? TEAL : RED,
            padding: "5px 14px", borderRadius: 4, cursor: "pointer",
            fontFamily: "monospace", fontSize: 10, letterSpacing: 2,
            boxShadow: `0 0 10px ${running ? TEAL : RED}33`,
          }}>
            {running ? "⏸ PAUSE" : "▶ RUN"}
          </button>
        </div>
      </div>

      {/* ── MAIN GRID ── */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 320px", gap: 12 }}>

        {/* LEFT: Canvas */}
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <canvas ref={canvasRef} width={520} height={360}
            style={{ borderRadius: 8, border: `1px solid #0e2540`,
              width: "100%", display: "block",
              boxShadow: `inset 0 0 40px #000a, 0 0 20px #000` }}/>

          {/* Torque bars */}
          <div style={{ background: "#0a1828", borderRadius: 8,
            border: "1px solid #0e2540", padding: "12px 14px" }}>
            <div style={{ display: "flex", justifyContent: "space-between",
              alignItems: "center", marginBottom: 10 }}>
              <div style={{ fontSize: 9, color: "#3a5570", letterSpacing: 2 }}>
                WHEEL TORQUE DISTRIBUTION
              </div>
              <div style={{ fontSize: 9 }}>
                <span style={{ color: DIM }}>ΔMz </span>
                <span style={{ color: disp.Mz > 0 ? TEAL : disp.Mz < 0 ? AMBER : DIM,
                  textShadow: `0 0 8px currentColor` }}>
                  {disp.Mz > 0 ? "+" : ""}{disp.Mz.toFixed(0)} Nm
                </span>
              </div>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0 20px" }}>
              {["FL","FR","RL","RR"].map((lbl, i) => (
                <TorqueBar key={lbl} label={lbl} value={disp.torques[i] || 0} max={P.MAX_T}/>
              ))}
            </div>
          </div>
        </div>

        {/* RIGHT: Controls + Gauges */}
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>

          {/* TV Toggle */}
          <div style={{
            background: "#0a1828", borderRadius: 8, padding: 12,
            border: `1px solid ${tvOn ? "#0e3a50" : "#3a1020"}`,
            boxShadow: `0 0 15px ${tvOn ? TEAL : RED}11`,
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <div>
                <div style={{ fontSize: 9, color: "#3a5570", letterSpacing: 2 }}>TORQUE VECTORING</div>
                <div style={{ fontSize: 16, fontWeight: 900, letterSpacing: 2,
                  color: tvOn ? TEAL : RED,
                  textShadow: `0 0 12px currentColor`, marginTop: 2 }}>
                  {tvOn ? "● ACTIVE" : "○ DISABLED"}
                </div>
              </div>
              <button onClick={() => setTvOn(v => !v)} style={{
                background: tvOn ? "#003020" : "#2a0010",
                border: `1px solid ${tvOn ? TEAL : RED}`,
                color: tvOn ? TEAL : RED,
                padding: "7px 16px", borderRadius: 5, cursor: "pointer",
                fontFamily: "monospace", fontSize: 10, letterSpacing: 1,
                boxShadow: `0 0 12px ${tvOn ? TEAL : RED}44`,
              }}>
                {tvOn ? "DISABLE" : "ENABLE"}
              </button>
            </div>
          </div>

          {/* Algorithm selector */}
          <div style={{ background: "#0a1828", borderRadius: 8, padding: 12, border: "1px solid #0e2540" }}>
            <div style={{ fontSize: 9, color: "#3a5570", letterSpacing: 2, marginBottom: 8 }}>
              CONTROL ALGORITHM
            </div>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
              {ALGOS.map(a => (
                <AlgoButton key={a.id} name={a.name} active={algo === a.id}
                  onClick={() => setAlgo(a.id)}/>
              ))}
            </div>
            {algoInfo && (
              <div style={{ marginTop: 8, fontSize: 8, color: "#2a5070",
                borderTop: "1px solid #0e2540", paddingTop: 8, lineHeight: 1.5 }}>
                <span style={{ color: TEAL }}>{algoInfo.name}:</span> {algoInfo.desc}
              </div>
            )}
          </div>

          {/* Speed slider */}
          <div style={{ background: "#0a1828", borderRadius: 8, padding: 12, border: "1px solid #0e2540" }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
              <div style={{ fontSize: 9, color: "#3a5570", letterSpacing: 2 }}>DRIVE DEMAND</div>
              <div style={{ fontSize: 9, color: AMBER }}>{speed}%</div>
            </div>
            <input type="range" min={20} max={100} value={speed}
              onChange={e => setSpeed(+e.target.value)}
              style={{ width: "100%", accentColor: AMBER, cursor: "pointer" }}/>
            <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4 }}>
              <span style={{ fontSize: 8, color: "#2a4050" }}>ECO</span>
              <span style={{ fontSize: 8, color: "#2a4050" }}>SPORT</span>
              <span style={{ fontSize: 8, color: "#2a4050" }}>TRACK</span>
            </div>
          </div>

          {/* Gauges */}
          <div style={{ background: "#0a1828", borderRadius: 8, padding: 12, border: "1px solid #0e2540" }}>
            <div style={{ fontSize: 9, color: "#3a5570", letterSpacing: 2, marginBottom: 8 }}>
              VEHICLE TELEMETRY
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
              <ArcGauge value={disp.vx} min={0} max={220} label="Speed" unit="km/h" color={TEAL} size={90}/>
              <ArcGauge value={disp.r * 57.3} min={-90} max={90} label="Yaw Rate" unit="°/s" color="#7c4dff" size={90}/>
              <ArcGauge value={disp.slip} min={-15} max={15} label="Slip Angle" unit="deg" color={AMBER} size={90}/>
              <ArcGauge value={disp.ay / 9.81} min={-1.5} max={1.5} label="Lateral G" unit="g" color="#ff6b9d" size={90}/>
            </div>
          </div>

          {/* Wheel vis */}
          <div style={{ background: "#0a1828", borderRadius: 8, padding: 12, border: "1px solid #0e2540" }}>
            <div style={{ fontSize: 9, color: "#3a5570", letterSpacing: 2, marginBottom: 4 }}>
              TORQUE MAP
            </div>
            <div style={{ display: "flex", justifyContent: "center" }}>
              <WheelTorqueViz torques={disp.torques}/>
            </div>
          </div>

        </div>
      </div>

      {/* ── FOOTER: system info ── */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 8 }}>
        {[
          { label: "CONTROL LOOP", value: `${disp.fps} Hz`, color: TEAL },
          { label: "MAX MOTOR", value: `${P.MAX_T} Nm`, color: AMBER },
          { label: "VEHICLE MASS", value: `${P.m} kg`, color: DIM },
          { label: "ALGORITHM", value: algo.toUpperCase(), color: "#7c4dff" },
        ].map(({ label, value, color }) => (
          <div key={label} style={{ background: "#0a1828", borderRadius: 6, padding: "8px 12px",
            border: "1px solid #0e2540", textAlign: "center" }}>
            <div style={{ fontSize: 7, color: "#2a4555", letterSpacing: 2 }}>{label}</div>
            <div style={{ fontSize: 12, color, fontWeight: 700, marginTop: 2,
              textShadow: `0 0 8px ${color}66` }}>{value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}