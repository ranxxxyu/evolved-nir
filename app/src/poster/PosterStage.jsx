import React, { useEffect, useRef, useState } from 'react'
import {
  applyPerturbation,
  loadShowcaseBundle,
  predictSpectrum,
} from '../engine/nirEngine.js'
import './poster.css'

const COMPARE_ROWS = [
  {
    group: 'meat',
    id: 'protein',
    en: 'Protein',
    zh: '蛋白质',
    ours: 0.36717205236210204,
    cnn: 1.2726570156277373,
    plsr: 0.6204866828375445,
    fmt: (v) => v.toFixed(3),
    plsrLabelPos: 'top',
    cnnLabelPos: 'top',
  },
  {
    group: 'meat',
    id: 'fat',
    en: 'Fat',
    zh: '脂肪',
    ours: 0.5552766698748135,
    cnn: 1.3494097663027478,
    plsr: 1.660302475937931,
    fmt: (v) => v.toFixed(3),
    plsrLabelPos: 'top',
    cnnLabelPos: 'top',
  },
  {
    group: 'meat',
    id: 'moisture',
    en: 'Moisture',
    zh: '水分',
    ours: 0.7625417826067958,
    cnn: 1.4168976889583937,
    plsr: 1.638736914009349,
    fmt: (v) => v.toFixed(3),
    plsrLabelPos: 'bottom',
    cnnLabelPos: 'top',
  },
  {
    group: 'diesel',
    id: 'density',
    en: 'Density (D4052)',
    zh: '密度 (D4052)',
    ours: 0.0025450115139225202,
    cnn: 0.006237629804549894,
    plsr: 0.00360939773636197,
    fmt: (v) => v.toFixed(5),
    plsrLabelPos: 'top',
    cnnLabelPos: 'top',
  },
  {
    group: 'diesel',
    id: 'bp50',
    en: 'Boiling Pt (BP50)',
    zh: '沸点 (BP50)',
    ours: 4.556038958008221,
    cnn: 9.098434377854439,
    plsr: 4.954794591058176,
    fmt: (v) => v.toFixed(3),
    plsrLabelPos: 'right-bottom',
    cnnLabelPos: 'top',
  },
  {
    group: 'diesel',
    id: 'visc',
    en: 'Viscosity',
    zh: '黏度',
    ours: 0.18749690649832837,
    cnn: 0.33402254566517064,
    plsr: 0.2095082343775327,
    fmt: (v) => v.toFixed(3),
    plsrLabelPos: 'right-bottom',
    cnnLabelPos: 'top',
  },
]

const COMPARE_COPY = {
  en: {
    title: 'Prediction Error Relative to Our 175-Line Code',
    subtitle: 'Locked holdout RMSEP · Meat (n=54) & Diesel (n=25) · Lower is better',
    legendOurs: 'Ours (1.0×)',
    legendCnn: '1D-CNN',
    legendPlsr: 'PLSR',
    refLabel: '1.0× (Ours)',
    meatGroup: 'MEAT (n = 54)',
    dieselGroup: 'DIESEL (n = 25)',
    oursPrefix: 'Ours',
    axisLabel: 'Error Multiple (Baseline RMSEP / Ours RMSEP)',
    footer:
      '175 lines NumPy/SciPy · 0 neural nets · 0.45 ms CPU (p95) · $1.62 API cost · 6/6 lower RMSEP than 1D-CNN & PLSR',
  },
  zh: {
    title: '相对 175 行纯数学代码的预测误差倍数',
    subtitle: '锁定盲测 RMSEP · 肉类 (n=54) 与柴油 (n=25) · 越低越好',
    legendOurs: '本模型 (1.0×)',
    legendCnn: '1D-CNN',
    legendPlsr: 'PLSR',
    refLabel: '1.0× (本模型)',
    meatGroup: '肉类成分 (n = 54)',
    dieselGroup: '柴油品质 (n = 25)',
    oursPrefix: '本模型',
    axisLabel: '误差倍数（基线 RMSEP / 本模型 RMSEP）',
    footer:
      '175 行纯 NumPy/SciPy · 零神经网络 · 0.45 ms CPU (P95) · $1.62 演化成本 · 6/6 误差低于 1D-CNN 与 PLSR',
  },
}

const CODE_COPY = {
  en: {
    title: 'How much fat is in this meat?',
    subtitle: (sampleId) => `Tecator NIR spectrum · Holdout Sample #${sampleId} (850–1050 nm)`,
    labLabel: 'Lab',
    codeLabel: 'Code',
    maskedLabel: 'Top-3 bands masked',
    yAxis: 'Absorbance',
    xAxis: 'Wavelength (nm)',
    measuredNote: 'Measured',
    maskedNote: 'Masked (train mean)',
    codeHeader: 'best_candidate.py  ·  predict() & explain_bands()',
    footer:
      '175 lines total · pure NumPy/SciPy · 0.45 ms CPU (p95) · -54.9% avg error vs 1D-CNN (6/6 targets)',
  },
  zh: {
    title: '一块肉里有多少脂肪？',
    subtitle: (sampleId) => `Tecator 近红外光谱 · 盲测样本 #${sampleId} (850–1050 nm)`,
    labLabel: '化验真值',
    codeLabel: '代码预测',
    maskedLabel: '遮挡 3 个波段',
    yAxis: '吸光度',
    xAxis: '波长 (nm)',
    measuredNote: '实测光谱',
    maskedNote: '遮挡后（训练均值）',
    codeHeader: 'best_candidate.py  ·  predict() 与 explain_bands()',
    footer:
      '共 175 行代码 · 纯 NumPy/SciPy · 0.45 ms CPU (P95) · 较 1D-CNN 平均误差 -54.9%（6/6 目标）',
  },
}

const CODE_LINES = [
  { code: 'def predict(X_test, state):', comment: '' },
  { code: '    X, c, out = despike(X_test, state), state["c"], np.zeros(len(X_test))', comment: '' },
  { code: '    Z, level = rows(X), np.searchsorted(state["rough"], roughness(X))', comment: '  # 0 = clean' },
  { code: '    d = slip(Z, c, state["Q"])', comment: '                                         # shift (ch)' },
  { code: '    if still.any(): out[still] = evaluate(Z[still], state["clean"])', comment: '' },
  { code: '    return state["my"] + state["sy"] * out', comment: '' },
  { code: 'up, down = (evaluate(state["c"] + s * bumps, state["clean"]) for s in (1.0, -1.0))', comment: '' },
  { code: 'score = np.abs(up - down) * state["sy"]', comment: '                                # top-3 bands' },
]

const SAMPLE_IDX = 12

function ComparePoster({ lang }) {
  const copy = lang === 'zh' ? COMPARE_COPY.zh : COMPARE_COPY.en

  const svgW = 1048
  const svgH = 770
  const plotLeft = 248
  const plotRight = 1018
  const plotTop = 58
  const axisY = 700
  const xMin = 0.5
  const xMax = 3.8
  const xOf = (ratio) => plotLeft + ((ratio - xMin) / (xMax - xMin)) * (plotRight - plotLeft)
  const ticks = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]

  const rowYs = [138, 224, 310, 444, 530, 616]
  const meatHeaderY = 92
  const dividerY = 368
  const dieselHeaderY = 402
  const xRef = xOf(1.0)

  const renderDotLabel = (x, y, text, pos, fill) => {
    if (pos === 'bottom') {
      return (
        <text x={x} y={y + 24} textAnchor="middle" className="ps-svg-val" fill={fill}>
          {text}
        </text>
      )
    }
    if (pos === 'right-bottom') {
      return (
        <text x={x + 11} y={y + 22} textAnchor="start" className="ps-svg-val" fill={fill}>
          {text}
        </text>
      )
    }
    return (
      <text x={x} y={y - 14} textAnchor="middle" className="ps-svg-val" fill={fill}>
        {text}
      </text>
    )
  }

  return (
    <>
      <header className="ps-head">
        <div className="ps-head-text">
          <h1 className="ps-title">{copy.title}</h1>
          <p className="ps-subtitle">{copy.subtitle}</p>
        </div>
        <div className="ps-legend">
          <span className="ps-leg-item ps-leg-ours">
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <circle cx="7" cy="7" r="5.5" fill="#C1121F" />
            </svg>
            {copy.legendOurs}
          </span>
          <span className="ps-leg-item">
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <circle cx="7" cy="7" r="5" fill="#374151" />
            </svg>
            {copy.legendCnn}
          </span>
          <span className="ps-leg-item">
            <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
              <circle cx="7" cy="7" r="4.6" fill="#FFFFFF" stroke="#6B7280" strokeWidth="2.2" />
            </svg>
            {copy.legendPlsr}
          </span>
        </div>
      </header>

      <main className="ps-compare-main">
        <svg
          className="ps-plot-svg"
          viewBox={`0 0 ${svgW} ${svgH}`}
          width={svgW}
          height={svgH}
          role="img"
          aria-label={copy.title}
        >
          {/* Vertical grid lines */}
          {ticks.map((t) => {
            const tx = xOf(t)
            const isRef = t === 1.0
            return (
              <g key={t}>
                <line
                  x1={tx}
                  y1={plotTop}
                  x2={tx}
                  y2={axisY}
                  stroke={isRef ? '#C1121F' : '#E5E7EB'}
                  strokeWidth={isRef ? 1.6 : 1}
                  strokeDasharray={isRef ? '5 5' : undefined}
                />
                <line
                  x1={tx}
                  y1={axisY}
                  x2={tx}
                  y2={axisY + 6}
                  stroke={isRef ? '#C1121F' : '#111111'}
                  strokeWidth={1.2}
                />
                <text
                  x={tx}
                  y={axisY + 26}
                  textAnchor="middle"
                  className={isRef ? 'ps-svg-tick ps-svg-tick-ref' : 'ps-svg-tick'}
                >
                  {t.toFixed(1)}×
                </text>
              </g>
            )
          })}

          {/* Reference 1.0x top label */}
          <text
            x={xRef}
            y={plotTop - 16}
            textAnchor="middle"
            className="ps-svg-ref-label"
          >
            {copy.refLabel}
          </text>

          {/* Group labels & divider */}
          <text x={0} y={meatHeaderY} className="ps-svg-group">
            {copy.meatGroup}
          </text>
          <line
            x1={0}
            y1={dividerY}
            x2={plotRight}
            y2={dividerY}
            stroke="#D1D5DB"
            strokeWidth={1}
            strokeDasharray="4 4"
          />
          <text x={0} y={dieselHeaderY} className="ps-svg-group">
            {copy.dieselGroup}
          </text>

          {/* Bottom axis baseline & label */}
          <line
            x1={plotLeft}
            y1={axisY}
            x2={plotRight}
            y2={axisY}
            stroke="#111111"
            strokeWidth={1.2}
          />
          <text
            x={(plotLeft + plotRight) / 2}
            y={axisY + 56}
            textAnchor="middle"
            className="ps-svg-axis-title"
          >
            {copy.axisLabel}
          </text>

          {/* Data rows */}
          {COMPARE_ROWS.map((row, idx) => {
            const y = rowYs[idx]
            const cnnRatio = row.cnn / row.ours
            const plsrRatio = row.plsr / row.ours
            const xCnn = xOf(cnnRatio)
            const xPlsr = xOf(plsrRatio)
            const xMaxDot = Math.max(xCnn, xPlsr)

            return (
              <g key={row.id}>
                {/* Subtle row guide */}
                <line
                  x1={plotLeft}
                  y1={y}
                  x2={plotRight}
                  y2={y}
                  stroke="#F3F4F6"
                  strokeWidth={1}
                />

                {/* Left target label + exact Ours RMSEP */}
                <text x={0} y={y - 3} className="ps-svg-row-name">
                  {lang === 'zh' ? row.zh : row.en}
                </text>
                <text x={0} y={y + 18} className="ps-svg-row-sub">
                  {copy.oursPrefix} {row.fmt(row.ours)}
                </text>

                {/* Connecting horizontal stem */}
                <line
                  x1={xRef}
                  y1={y}
                  x2={xMaxDot}
                  y2={y}
                  stroke="#D1D5DB"
                  strokeWidth={1.6}
                />

                {/* PLSR hollow circle */}
                <circle
                  cx={xPlsr}
                  cy={y}
                  r={6.5}
                  fill="#FFFFFF"
                  stroke="#6B7280"
                  strokeWidth={2.3}
                />
                {renderDotLabel(
                  xPlsr,
                  y,
                  `${plsrRatio.toFixed(2)}×`,
                  row.plsrLabelPos,
                  '#6B7280',
                )}

                {/* 1D-CNN dark gray solid circle */}
                <circle cx={xCnn} cy={y} r={6.8} fill="#374151" />
                {renderDotLabel(
                  xCnn,
                  y,
                  `${cnnRatio.toFixed(2)}×`,
                  row.cnnLabelPos,
                  '#111111',
                )}

                {/* Ours crimson solid circle */}
                <circle cx={xRef} cy={y} r={7.5} fill="#C1121F" />
              </g>
            )
          })}
        </svg>
      </main>

      <footer className="ps-foot">{copy.footer}</footer>
    </>
  )
}

function CodePoster({ lang, data, error }) {
  const copy = lang === 'zh' ? CODE_COPY.zh : CODE_COPY.en

  const svgW = 1048
  const svgH = 486
  const padL = 74
  const padR = 24
  const padT = 56
  const padB = 54
  const plotW = svgW - padL - padR
  const plotH = svgH - padT - padB

  const renderChart = () => {
    if (error) {
      return <div className="ps-error">Failed to load spectrum bundle: {error}</div>
    }
    if (!data) {
      return <div className="ps-loading">Loading spectrum...</div>
    }

    const { wavelengths, spectrum, maskedSpectrum, ablatedMask, bands } = data
    const wlMin = wavelengths[0]
    const wlMax = wavelengths[wavelengths.length - 1]

    let yMin = Infinity
    let yMax = -Infinity
    for (let i = 0; i < spectrum.length; i++) {
      yMin = Math.min(yMin, spectrum[i], maskedSpectrum[i])
      yMax = Math.max(yMax, spectrum[i], maskedSpectrum[i])
    }
    const ySpan = Math.max(0.1, yMax - yMin)
    const yLo = Math.floor((yMin - ySpan * 0.1) * 10) / 10
    const yHi = Math.ceil((yMax + ySpan * 0.12) * 10) / 10

    const xOf = (wl) => padL + ((wl - wlMin) / (wlMax - wlMin)) * plotW
    const yOf = (val) => padT + ((yHi - val) / (yHi - yLo)) * plotH

    const cleanPoints = wavelengths
      .map((wl, i) => `${xOf(wl).toFixed(2)},${yOf(spectrum[i]).toFixed(2)}`)
      .join(' ')

    // Build contiguous masked segments so dashed crimson overlay appears only over masked bands
    const maskedSegments = []
    let seg = []
    for (let i = 0; i < wavelengths.length; i++) {
      if (ablatedMask[i]) {
        if (seg.length === 0 && i > 0) {
          seg.push(`${xOf(wavelengths[i - 1]).toFixed(2)},${yOf(spectrum[i - 1]).toFixed(2)}`)
        }
        seg.push(`${xOf(wavelengths[i]).toFixed(2)},${yOf(maskedSpectrum[i]).toFixed(2)}`)
      } else if (seg.length > 0) {
        seg.push(`${xOf(wavelengths[i]).toFixed(2)},${yOf(spectrum[i]).toFixed(2)}`)
        maskedSegments.push(seg.join(' '))
        seg = []
      }
    }
    if (seg.length > 0) maskedSegments.push(seg.join(' '))

    const xTicks = [850, 900, 950, 1000, 1050]
    const yTickCount = 4
    const yTicks = Array.from({ length: yTickCount }, (_, idx) => {
      const frac = idx / (yTickCount - 1)
      return yLo + frac * (yHi - yLo)
    })

    const sortedBands = [...bands].sort((a, b) => a.start_nm - b.start_nm)

    return (
      <svg
        className="ps-plot-svg"
        viewBox={`0 0 ${svgW} ${svgH}`}
        width={svgW}
        height={svgH}
        role="img"
        aria-label={copy.title}
      >
        {/* Horizontal subtle grid lines & Y ticks */}
        {yTicks.map((val, idx) => {
          const y = yOf(val)
          return (
            <g key={idx}>
              <line
                x1={padL}
                y1={y}
                x2={svgW - padR}
                y2={y}
                stroke="#F3F4F6"
                strokeWidth={1}
              />
              <line
                x1={padL - 5}
                y1={y}
                x2={padL}
                y2={y}
                stroke="#111111"
                strokeWidth={1.1}
              />
              <text
                x={padL - 10}
                y={y + 4}
                textAnchor="end"
                className="ps-svg-tick"
              >
                {val.toFixed(2)}
              </text>
            </g>
          )
        })}

        {/* Top-3 band highlight columns + top minimal labels */}
        {sortedBands.map((band) => {
          const x1 = xOf(band.start_nm)
          const x2 = xOf(band.end_nm)
          const label = `${Math.round(band.start_nm)}–${Math.round(band.end_nm)} nm`
          return (
            <g key={label}>
              <rect
                x={x1}
                y={padT}
                width={Math.max(2, x2 - x1)}
                height={plotH}
                fill="rgba(193, 18, 31, 0.085)"
              />
              <line
                x1={x1}
                y1={padT}
                x2={x2}
                y2={padT}
                stroke="#C1121F"
                strokeWidth={2}
              />
              <text
                x={(x1 + x2) / 2}
                y={padT - 12}
                textAnchor="middle"
                className="ps-svg-band-label"
              >
                {label}
              </text>
            </g>
          )
        })}

        {/* Axes */}
        <line
          x1={padL}
          y1={padT}
          x2={padL}
          y2={padT + plotH}
          stroke="#111111"
          strokeWidth={1.2}
        />
        <line
          x1={padL}
          y1={padT + plotH}
          x2={svgW - padR}
          y2={padT + plotH}
          stroke="#111111"
          strokeWidth={1.2}
        />

        {/* X ticks */}
        {xTicks.map((wl) => {
          const x = xOf(wl)
          return (
            <g key={wl}>
              <line
                x1={x}
                y1={padT + plotH}
                x2={x}
                y2={padT + plotH + 6}
                stroke="#111111"
                strokeWidth={1.1}
              />
              <text
                x={x}
                y={padT + plotH + 24}
                textAnchor="middle"
                className="ps-svg-tick"
              >
                {wl}
              </text>
            </g>
          )
        })}

        {/* Axis titles */}
        <text
          x={padL + plotW / 2}
          y={svgH - 4}
          textAnchor="middle"
          className="ps-svg-axis-title"
        >
          {copy.xAxis}
        </text>
        <text
          x={18}
          y={padT + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 18 ${padT + plotH / 2})`}
          className="ps-svg-axis-title"
        >
          {copy.yAxis}
        </text>

        {/* Real measured NIR spectrum */}
        <polyline
          fill="none"
          stroke="#111111"
          strokeWidth={2.4}
          strokeLinejoin="round"
          points={cleanPoints}
        />

        {/* Masked band local dashed crimson trace */}
        {maskedSegments.map((pts, idx) => (
          <polyline
            key={idx}
            fill="none"
            stroke="#C1121F"
            strokeWidth={2.1}
            strokeOpacity={0.75}
            strokeDasharray="6 4"
            strokeLinejoin="round"
            points={pts}
          />
        ))}

        {/* Inline minimal curve key at bottom-right inside plot (no box) */}
        <g transform={`translate(${svgW - padR - 270}, ${padT + plotH - 22})`}>
          <line x1={0} y1={0} x2={22} y2={0} stroke="#111111" strokeWidth={2.4} />
          <text x={28} y={4} className="ps-svg-inline-key">
            {copy.measuredNote}
          </text>
          <line
            x1={116}
            y1={0}
            x2={138}
            y2={0}
            stroke="#C1121F"
            strokeWidth={2.1}
            strokeDasharray="5 3"
          />
          <text x={144} y={4} className="ps-svg-inline-key">
            {copy.maskedNote}
          </text>
        </g>
      </svg>
    )
  }

  const labText = data ? `${data.labValue.toFixed(1)}%` : '—'
  const cleanText = data ? `${data.cleanPred.toFixed(1)}%` : '—'
  const maskedText = data ? `${data.maskedPred.toFixed(1)}%` : '—'

  return (
    <>
      <header className="ps-head ps-head-code">
        <div className="ps-head-text">
          <h1 className="ps-title">{copy.title}</h1>
          <p className="ps-subtitle">{copy.subtitle(data ? data.sampleId : 69)}</p>
        </div>
        <div className="ps-readouts">
          <div className="ps-readout-row">
            <span className="ps-readout-label">{copy.labLabel}:</span>
            <span className="ps-readout-val">{labText}</span>
          </div>
          <div className="ps-readout-row ps-readout-accent">
            <span className="ps-readout-label">{copy.codeLabel}:</span>
            <span className="ps-readout-val">{cleanText}</span>
          </div>
          <div className="ps-readout-row ps-readout-muted">
            <span className="ps-readout-label">{copy.maskedLabel}:</span>
            <span className="ps-readout-val">{maskedText}</span>
          </div>
        </div>
      </header>

      <section className="ps-code-chart">{renderChart()}</section>

      <section className="ps-code-block" aria-label={copy.codeHeader}>
        <div className="ps-code-caption">{copy.codeHeader}</div>
        <pre className="ps-code-pre">
          {CODE_LINES.map((line, i) => (
            <div className="ps-code-line" key={i}>
              <span className="ps-code-src">{line.code}</span>
              {line.comment ? <span className="ps-code-cmt">{line.comment}</span> : null}
            </div>
          ))}
        </pre>
      </section>

      <footer className="ps-foot">{copy.footer}</footer>
    </>
  )
}

export default function PosterStage({ variant = 'compare', lang = 'en' }) {
  const mode = variant === 'code' ? 'code' : 'compare'
  const [scale, setScale] = useState(1)
  const [codeData, setCodeData] = useState(null)
  const [codeError, setCodeError] = useState(null)
  const ready = mode === 'compare' || Boolean(codeData)
  const readyRef = useRef(ready)
  readyRef.current = ready

  useEffect(() => {
    window.__HL_POSTER__ = { isReady: () => Boolean(readyRef.current) }
    return () => {
      delete window.__HL_POSTER__
    }
  }, [])

  useEffect(() => {
    const updateScale = () => {
      const s = Math.min(window.innerWidth / 1200, window.innerHeight / 1200)
      setScale(s > 0 ? s : 1)
    }
    updateScale()
    window.addEventListener('resize', updateScale)
    return () => window.removeEventListener('resize', updateScale)
  }, [])

  useEffect(() => {
    if (mode !== 'code') return undefined
    let cancelled = false

    loadShowcaseBundle('./data')
      .then((bundle) => {
        if (cancelled) return
        const tecator = bundle.datasets.tecator
        const wavelengths = tecator.wavelengths_nm
        const spectrum = tecator.holdout_X[SAMPLE_IDX]
        const labValue = tecator.holdout_y.fat[SAMPLE_IDX]
        const sampleId = tecator.sample_ids[SAMPLE_IDX]
        const bands = (bundle.verdict_metrics ?? bundle.metrics)?.tecator?.fat?.top3_bands ?? [
          { start_nm: 914.646, end_nm: 934.848 },
          { start_nm: 1005.556, end_nm: 1025.758 },
          { start_nm: 850.0, end_nm: 868.182 },
        ]

        const cleanRes = predictSpectrum(bundle, 'tecator', 'fat', spectrum)
        const { perturbed, ablatedMask } = applyPerturbation(spectrum, {
          ablateTop3: true,
          top3Bands: bands,
          wavelengthsNm: wavelengths,
          trainMean: tecator.train_mean,
        })
        const maskedRes = predictSpectrum(bundle, 'tecator', 'fat', perturbed)

        setCodeData({
          wavelengths,
          spectrum,
          maskedSpectrum: perturbed,
          ablatedMask,
          bands,
          labValue,
          sampleId,
          cleanPred: cleanRes.pred,
          maskedPred: maskedRes.pred,
        })
      })
      .catch((err) => {
        if (!cancelled) setCodeError(String(err))
      })

    return () => {
      cancelled = true
    }
  }, [mode])

  return (
    <div className="ps-viewport">
      <div
        className={`ps-canvas ${lang === 'zh' ? 'ps-lang-zh' : 'ps-lang-en'} ps-variant-${mode}`}
        style={{ transform: `scale(${scale})` }}
      >
        {mode === 'code' ? (
          <CodePoster lang={lang} data={codeData} error={codeError} />
        ) : (
          <ComparePoster lang={lang} />
        )}
      </div>
    </div>
  )
}
