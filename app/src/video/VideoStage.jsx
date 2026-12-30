import React, { useEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import {
  applyPerturbation,
  loadShowcaseBundle,
  predictSpectrum,
} from '../engine/nirEngine.js'
import './video.css'

const DURATION = 19
const SIZE = 1080
const MASK_SAMPLE = 12 // index into holdout_X: a low-fat sample

const INK = '#111111'
const RED = '#C1121F'
const AXIS = '#D1D5DB'
const MUTED = '#9CA3AF'
const CNN_GRAY = '#94A3B8'
const PLSR_GRAY = '#CBD5E1'

const NM_MIN = 850
const NM_MAX = 1050
const SPEC = { left: 96, right: 1040, top: 256, bottom: 650 }
const RES = { left: 96, right: 1040, rightCompact: 800, top: 744, bottom: 996, max: 2.2 }

// Timeline anchors, in seconds.
const SWEEP_START = 1.5
const SWEEP_END = 9
const REWIND_START = 17

// Position of the probe line. While masking, everything it has passed inside a
// key band is replaced; on the way back the original values are restored.
const PROBE_KEYS = [
  [0, 850], [1.4, 1050], [9, 1050], [12, 850], [12.5, 850],
  [12.95, 869], [13.2, 914], [13.65, 936], [13.9, 1005], [14.3, 1027],
  [15.5, 1050], [16.1, 849.9], [16.3, 850], [19, 850],
]

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
const lerp = (a, b, f) => a + (b - a) * f
const smooth = (x) => {
  const f = clamp(x, 0, 1)
  return f * f * (3 - 2 * f)
}
const ramp = (t, from, to) => smooth((t - from) / (to - from))
const easeOut = (x) => 1 - (1 - clamp(x, 0, 1)) ** 3

const specX = (nm) => lerp(SPEC.left, SPEC.right, (nm - NM_MIN) / (NM_MAX - NM_MIN))
const resY = (v) => lerp(RES.bottom, RES.top, (v + RES.max) / (2 * RES.max))

function probeAt(t) {
  let i = 1
  while (i < PROBE_KEYS.length - 1 && t > PROBE_KEYS[i][0]) i++
  const [t0, nm0] = PROBE_KEYS[i - 1]
  const [t1, nm1] = PROBE_KEYS[i]
  return lerp(nm0, nm1, clamp((t - t0) / (t1 - t0), 0, 1))
}

// Runs every prediction the video shows, once, through the real engine.
function buildModel(bundle) {
  const data = bundle.datasets.tecator
  const nm = data.wavelengths_nm
  const metrics = bundle.verdict_metrics.tecator.fat
  const bands = [...metrics.top3_bands].sort((a, b) => a.start_nm - b.start_nm)
  const predictFat = (spectrum) => predictSpectrum(bundle, 'tecator', 'fat', spectrum).pred

  const samples = data.holdout_X.map((raw, index) => {
    const mean = raw.reduce((s, v) => s + v, 0) / raw.length
    const sd = Math.sqrt(raw.reduce((s, v) => s + (v - mean) ** 2, 0) / raw.length)
    const lab = data.holdout_y.fat[index]
    const pred = predictFat(raw)
    return {
      index,
      id: data.sample_ids[index],
      lab,
      pred,
      residual: pred - lab,
      mean,
      sd,
      curve: raw.map((v) => (v - mean) / sd),
    }
  }).sort((a, b) => b.lab - a.lab || a.index - b.index)

  // One state per masked channel, left to right; state 0 is the untouched scan.
  const maskRank = samples.findIndex((s) => s.index === MASK_SAMPLE)
  const target = samples[maskRank]
  const cuts = nm.filter((w) => bands.some((b) => w >= b.start_nm && w <= b.end_nm))
  const masks = [null, ...cuts].map((cut) => {
    if (cut === null) return { pred: target.pred, curve: target.curve }
    const { perturbed } = applyPerturbation(data.holdout_X[MASK_SAMPLE], {
      ablateTop3: true,
      top3Bands: bands
        .filter((b) => b.start_nm <= cut)
        .map((b) => ({ ...b, end_nm: Math.min(b.end_nm, cut) })),
      wavelengthsNm: nm,
      trainMean: data.train_mean,
    })
    return {
      pred: predictFat(perturbed),
      curve: Array.from(perturbed, (v) => (v - target.mean) / target.sd),
    }
  })

  const all = Object.values(bundle.verdict_metrics).flatMap((d) => Object.values(d))
  const reductions = all.map((m) => m.vs_cnn_deepspectra.relative_reduction_pct)
  const wins = all.filter((m) =>
    m.hl_winner.holdout_rmsep < m.cnn_deepspectra.holdout_rmsep &&
    m.hl_winner.holdout_rmsep < m.plsr_chemometrics.holdout_rmsep).length

  return {
    nm,
    bands,
    samples,
    maskRank,
    cuts,
    masks,
    rmse: {
      ours: metrics.hl_winner.holdout_rmsep,
      cnn: metrics.cnn_deepspectra.holdout_rmsep,
      plsr: metrics.plsr_chemometrics.holdout_rmsep,
    },
    fatCut: metrics.vs_cnn_deepspectra.relative_reduction_pct,
    avgCut: reductions.reduce((s, v) => s + v, 0) / reductions.length,
    wins,
    targets: all.length,
  }
}

const maskCountAt = (model, t) => {
  if (t < 12.5 || t > 16.3) return 0
  const probe = probeAt(t)
  return model.cuts.filter((w) => w <= probe).length
}

// Everything on screen is a pure function of t, so frames can be seeked freely.
function sceneAt(model, t) {
  const last = model.samples.length - 1
  const { maskRank } = model

  let rank // continuous position in the sorted sample list
  let front = last // right-most residual dot still on screen
  if (t < SWEEP_END) {
    rank = last * clamp((t - SWEEP_START) / (SWEEP_END - SWEEP_START), 0, 1)
  } else if (t < REWIND_START) {
    rank = lerp(last, maskRank, ramp(t, 12, 12.5))
  } else {
    front = last * (1 - ramp(t, REWIND_START, DURATION))
    rank = Math.min(maskRank, front)
  }

  const current = Math.round(rank)
  const sample = model.samples[current]
  const maskCount = maskCountAt(model, t)
  const mask = model.masks[maskCount]

  let curve = mask.curve
  if (!maskCount) {
    const lo = Math.floor(rank)
    const a = model.samples[lo].curve
    const b = model.samples[Math.min(last, lo + 1)].curve
    const f = smooth(rank - lo)
    curve = a.map((v, i) => lerp(v, b[i], f))
  }

  // Trailing average keeps the active dot from teleporting between mask states.
  let activeResidual = sample.residual
  if (t >= 12.5 && t < REWIND_START) {
    const n = 8
    activeResidual = 0
    for (let i = 0; i < n; i++) {
      const { pred } = model.masks[maskCountAt(model, t - i * 0.03)]
      activeResidual += clamp(pred - sample.lab, -RES.max, RES.max) / n
    }
  }

  return {
    rank,
    front,
    current,
    sample,
    maskCount,
    curve,
    activeResidual,
    pred: maskCount ? mask.pred : sample.pred,
    probe: probeAt(t),
    probeOpacity: t < 9
      ? 1 - ramp(t, 1.4, 1.7) + ramp(t, 8.7, 9)
      : 1,
    zoomOut: ramp(t, 12, 12.6) * (1 - ramp(t, 16.1, 17)),
    compact: ramp(t, 9, 10) * (1 - ramp(t, 17, 18.4)),
  }
}

function captionAt(t, maskCount) {
  if (t < SWEEP_START || t >= 18.4) return ['Scanning a held-out sample', 'never used for training']
  if (t < SWEEP_END) return ['Sweeping 54 held-out scans', 'highest fat to lowest']
  if (t < 12) return ['Typical error, same 54 scans', '±RMSE, lower is better']
  if (t < 15.5) return ['Masking 3 key bands', 'replaced by training average']
  if (t < REWIND_START) return ['Restoring the bands', maskCount ? 'original scan coming back' : 'original scan, same code']
  return ['Rewinding to sample 1', 'lowest fat to highest']
}

function Readout({ y, label, value, color }) {
  return (
    <g className="vs-readout" fill={color}>
      <text x={548} y={y}>{label}</text>
      <text x={SPEC.right} y={y} textAnchor="end">{`${value.toFixed(1)}%`}</text>
    </g>
  )
}

function Spectrum({ model, scene }) {
  const yLo = lerp(-2.1, -1.6, scene.zoomOut)
  const yHi = lerp(2.5, 5.4, scene.zoomOut)
  const y = (v) => lerp(SPEC.bottom, SPEC.top, (v - yLo) / (yHi - yLo))
  const path = (curve) =>
    curve.map((v, i) => `${specX(model.nm[i]).toFixed(2)},${y(v).toFixed(2)}`).join(' ')

  const probeX = specX(scene.probe)
  const pos = clamp((scene.probe - NM_MIN) / (NM_MAX - NM_MIN), 0, 1) * (model.nm.length - 1)
  const i = Math.min(model.nm.length - 2, Math.floor(pos))
  const probeY = y(lerp(scene.curve[i], scene.curve[i + 1], pos - i))
  const maskedTo = scene.maskCount ? model.cuts[scene.maskCount - 1] : -Infinity

  return (
    <g>
      {model.bands.map((b) => {
        const masked = b.start_nm <= maskedTo + 0.01
        const x0 = specX(b.start_nm)
        const x1 = specX(b.end_nm)
        return (
          <g key={b.start_nm}>
            <rect
              x={x0}
              y={SPEC.top}
              width={x1 - x0}
              height={SPEC.bottom - SPEC.top}
              fill={PLSR_GRAY}
              opacity={masked ? 0.5 : 0.24}
            />
            <text
              className="vs-label"
              x={(x0 + x1) / 2}
              y={SPEC.top - 12}
              textAnchor="middle"
              fill={INK}
            >
              {`${b.start_nm.toFixed(0)}–${b.end_nm.toFixed(0)} nm`}
            </text>
          </g>
        )
      })}

      {[-1, 0, 1, 2, 3, 4, 5].map((v) => {
        const ty = y(v)
        if (ty < SPEC.top) return null
        return (
          <g key={v}>
            <line x1={SPEC.left - 8} x2={SPEC.left} y1={ty} y2={ty} stroke={MUTED} strokeWidth="1.5" />
            <text className="vs-tick" x={SPEC.left - 14} y={ty + 7} textAnchor="end">{v}</text>
          </g>
        )
      })}
      <text
        className="vs-tick"
        transform={`translate(34 ${(SPEC.top + SPEC.bottom) / 2}) rotate(-90)`}
        textAnchor="middle"
      >
        Normalized absorbance
      </text>
      <path
        d={`M${SPEC.left} ${SPEC.top}V${SPEC.bottom}H${SPEC.right}`}
        fill="none"
        stroke={AXIS}
        strokeWidth="2"
      />
      {[850, 900, 950, 1000, 1050].map((v) => (
        <text
          key={v}
          className="vs-tick"
          x={specX(v)}
          y={SPEC.bottom + 28}
          textAnchor={v === 1050 ? 'end' : 'middle'}
        >
          {v === 1050 ? '1050 nm' : v}
        </text>
      ))}

      {scene.maskCount > 0 && (
        <polyline
          points={path(scene.sample.curve)}
          fill="none"
          stroke={MUTED}
          strokeWidth="2.5"
          strokeDasharray="7 7"
        />
      )}
      <polyline
        points={path(scene.curve)}
        fill="none"
        stroke={INK}
        strokeWidth="5"
        strokeLinejoin="round"
        strokeLinecap="round"
      />

      <g opacity={scene.probeOpacity}>
        <line x1={probeX} x2={probeX} y1={SPEC.top} y2={SPEC.bottom} stroke={INK} strokeWidth="2" />
        <circle cx={probeX} cy={probeY} r="8" fill="#FFFFFF" stroke={INK} strokeWidth="3" />
      </g>
    </g>
  )
}

function Residuals({ model, scene, t }) {
  const last = model.samples.length - 1
  const right = lerp(RES.right, RES.rightCompact, scene.compact)
  const dotX = (k) => lerp(RES.left + 18, right - 18, k / last)
  const close = 1 - ramp(t, 17, 18.2)
  const spreads = [
    { key: 'plsr', name: 'PLSR', color: PLSR_GRAY, alpha: 0.28, from: 9, labelY: resY(model.rmse.plsr) + 2 },
    { key: 'cnn', name: '1D-CNN', color: CNN_GRAY, alpha: 0.24, from: 9.5, labelY: resY(model.rmse.cnn) + 16 },
    { key: 'ours', name: 'Ours', color: RED, alpha: 0.12, from: 10.1, labelY: resY(model.rmse.ours) + 9 },
  ]
  const summary = ramp(t, 10.7, 11.3) * close
  const offScale = scene.maskCount > 0 && scene.pred - scene.sample.lab > RES.max
  const activeX = dotX(scene.current)
  const pulse = t < SWEEP_START ? clamp((t - 0.9) / 0.6, 0, 1) : 0

  return (
    <g>
      <text className="vs-label" x={RES.left} y={RES.top - 18} fill={INK}>
        Predicted − Lab (fat, % points)
      </text>

      {spreads.map((s) => {
        const open = ramp(t, s.from, s.from + 0.9) * close
        if (open <= 0) return null
        const half = model.rmse[s.key] * open
        const y0 = resY(half)
        const y1 = resY(-half)
        const dash = s.key === 'ours' ? '9 6' : undefined
        return (
          <g key={s.key}>
            {/* White underlay keeps nested tints from mixing. */}
            <rect x={RES.left} y={y0} width={right - RES.left} height={y1 - y0} fill="#FFFFFF" />
            <rect x={RES.left} y={y0} width={right - RES.left} height={y1 - y0} fill={s.color} opacity={s.alpha} />
            {[y0, y1].map((ly, i) => (
              <line key={i} x1={RES.left} x2={right} y1={ly} y2={ly} stroke={s.color} strokeWidth="2.5" strokeDasharray={dash} />
            ))}
            <text
              className="vs-label"
              x={RES.rightCompact + 14}
              y={s.labelY}
              fill={s.key === 'ours' ? RED : INK}
              opacity={open}
            >
              {`${s.name.padEnd(6, '\u00a0')} ±${model.rmse[s.key].toFixed(2)}`}
            </text>
          </g>
        )
      })}

      {summary > 0 && (
        <g opacity={summary}>
          <text className="vs-delta" x={RES.rightCompact + 14} y={resY(0) + 50} fill={RED}>
            {`−${model.fatCut.toFixed(1)}%`}
          </text>
          <text className="vs-label" x={RES.rightCompact + 14} y={resY(0) + 78} fill={INK}>vs 1D-CNN</text>
          <text className="vs-label" x={RES.rightCompact + 14} y={resY(0) + 108} fill={INK}>
            {`Avg −${model.avgCut.toFixed(1)}%`}
          </text>
          <text className="vs-tick" x={RES.rightCompact + 14} y={resY(0) + 134}>
            {`(${model.wins}/${model.targets} targets)`}
          </text>
        </g>
      )}

      {[2, 1, 0, -1, -2].map((v) => (
        <text key={v} className="vs-tick" x={RES.left - 14} y={resY(v) + 7} textAnchor="end">
          {v > 0 ? `+${v}` : v < 0 ? `−${-v}` : '0'}
        </text>
      ))}
      <line x1={RES.left} x2={RES.left} y1={RES.top} y2={RES.bottom} stroke={AXIS} strokeWidth="2" />
      <line x1={RES.left} x2={right} y1={resY(0)} y2={resY(0)} stroke={INK} strokeWidth="2" />

      {model.samples.map((s, k) => {
        const bornAt = SWEEP_START + ((k - 0.5) / last) * (SWEEP_END - SWEEP_START)
        const fall = k === 0 ? 1 : easeOut((t - bornAt) / 0.3)
        const shown = Math.min(fall, clamp(scene.front - k + 1, 0, 1))
        if (shown <= 0) return null
        const value = k === scene.current ? scene.activeResidual : s.residual
        const y = lerp(RES.top - 8, resY(value), fall)
        return <circle key={s.id} cx={dotX(k)} cy={y} r="7" fill={RED} opacity={shown} />
      })}

      <circle
        cx={activeX}
        cy={resY(scene.activeResidual)}
        r={13 + 16 * Math.sin(Math.PI * pulse)}
        fill="none"
        stroke={RED}
        strokeWidth="2.5"
      />
      {offScale && (
        <text className="vs-label" x={activeX - 26} y={RES.top + 10} textAnchor="end" fill={RED}>
          {`+${(scene.pred - scene.sample.lab).toFixed(1)}, off scale ↑`}
        </text>
      )}
    </g>
  )
}

function Scene({ model, t }) {
  const scene = sceneAt(model, t)
  const [action, detail] = captionAt(t, scene.maskCount)
  return (
    <svg className="vs-svg" viewBox={`0 0 ${SIZE} ${SIZE}`} width={SIZE} height={SIZE}>
      <text className="vs-meta" x={40} y={74}>
        {`Meat Fat · Sample ${scene.current + 1} / ${model.samples.length} (#${scene.sample.id})`}
      </text>
      <text className="vs-action" x={40} y={122}>{action}</text>
      <text className="vs-meta" x={40} y={162}>{detail}</text>
      <Readout y={104} label="Code:" value={scene.pred} color={RED} />
      <Readout y={186} label="Lab:" value={scene.sample.lab} color={INK} />
      <Spectrum model={model} scene={scene} />
      <Residuals model={model} scene={scene} t={t} />
      <text className="vs-foot" x={SIZE / 2} y={1050} textAnchor="middle">
        175 lines NumPy/SciPy · 0 neural nets · 0.45 ms CPU (p95) · 6/6 lower error than 1D-CNN &amp; PLSR
      </text>
    </svg>
  )
}

export default function VideoStage() {
  const [model, setModel] = useState(null)
  const [time, setTime] = useState(0)
  const [scale, setScale] = useState(1)
  const readyRef = useRef(false)
  const manualRef = useRef(false)

  useEffect(() => {
    let active = true
    loadShowcaseBundle('./data')
      .then((bundle) => active && setModel(buildModel(bundle)))
      .catch((err) => console.error('Failed to load NIR showcase bundle:', err))
    return () => { active = false }
  }, [])

  useEffect(() => {
    const fit = () => setScale(Math.min(window.innerWidth, window.innerHeight) / SIZE || 1)
    fit()
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [])

  useEffect(() => {
    window.__HL_VIDEO__ = {
      duration: DURATION,
      isReady: () => readyRef.current,
      seekTo: (sec) => {
        manualRef.current = true
        const t = Math.max(0, Number(sec) || 0) % DURATION
        flushSync(() => setTime(t))
      },
    }
    return () => { delete window.__HL_VIDEO__ }
  }, [])

  // Autoplay until something drives the timeline through seekTo.
  useEffect(() => {
    if (!model) return undefined
    readyRef.current = true
    let raf = 0
    let start = null
    const tick = (now) => {
      if (manualRef.current) return
      if (start === null) start = now
      setTime(((now - start) / 1000) % DURATION)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [model])

  return (
    <div className="vs-viewport">
      <div className="vs-stage" style={{ transform: `scale(${scale})` }}>
        {model && <Scene model={model} t={time} />}
      </div>
    </div>
  )
}
