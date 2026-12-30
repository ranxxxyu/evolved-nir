import React, { useDeferredValue, useMemo, useState } from 'react';
import { applyPerturbation, evaluateHoldoutBatch, predictSpectrum } from '../engine/nirEngine.js';
import {
  CLEAN, PRESETS, SLIDERS, findMetric, formatPercent, percentChange,
} from '../data/showcaseData.js';

const SEED = 20261229;
const TIMING_RUNS = 10;
const W = 1000;
const H = 320;
const PAD = { left: 48, right: 16, top: 34, bottom: 42 };

const sameSettings = (a, b) => Object.keys(CLEAN).every((k) => a[k] === b[k]);

function toEngineOptions(settings, data, bands) {
  const spikeIdx = Math.floor(data.wavelengths_nm.length * 0.42);
  return {
    shiftChannels: settings.shift,
    noiseSigma: settings.noise,
    spikeIdx,
    // Spike height is in multiples of this channel's spread across the training set.
    spikeAmp: settings.spike * data.train_std[spikeIdx],
    ablateTop3: settings.mask,
    top3Bands: bands,
    wavelengthsNm: data.wavelengths_nm,
    trainMean: data.train_mean,
    seed: SEED,
  };
}

function SpectrumChart({ wavelengths, bands, lines, masked }) {
  const [hover, setHover] = useState(null);
  const x0 = wavelengths[0];
  const x1 = wavelengths[wavelengths.length - 1];
  const { paths, x, y, yTicks } = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const l of lines) {
      for (const v of l.values) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    }
    const margin = 0.06 * (hi - lo);
    lo -= margin;
    hi += margin;
    const sx = (v) => PAD.left + ((v - x0) / (x1 - x0)) * (W - PAD.left - PAD.right);
    const sy = (v) => H - PAD.bottom - ((v - lo) / (hi - lo)) * (H - PAD.top - PAD.bottom);
    return {
      x: sx,
      y: sy,
      yTicks: [0.1, 0.5, 0.9].map((t) => lo + t * (hi - lo)),
      paths: lines.map((l) =>
        Array.from(l.values, (v, i) => `${sx(wavelengths[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(' ')
      ),
    };
  }, [lines, wavelengths, x0, x1]);

  const onMove = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const t = (px - PAD.left) / (W - PAD.left - PAD.right);
    const last = wavelengths.length - 1;
    setHover(Math.min(last, Math.max(0, Math.round(t * last))));
  };
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => x0 + t * (x1 - x0));

  return (
    <figure className="chart">
      <figcaption>
        <ul className="legend">
          {lines.map((l) => (
            <li key={l.id}>
              <i className={`swatch line-${l.id}`} />
              {l.label}
              {hover != null && <b>{l.values[hover].toFixed(3)}</b>}
            </li>
          ))}
          <li>
            <i className={`swatch band ${masked ? 'masked' : ''}`} />
            {masked ? 'Masked bands' : 'Top-3 bands'}
          </li>
        </ul>
        <span className="chart-readout">
          {hover != null ? `${wavelengths[hover].toFixed(0)} nm` : ''}
        </span>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`Absorbance spectrum from ${x0.toFixed(0)} to ${x1.toFixed(0)} nanometres`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
      >
        {bands.map((b, i) => {
          const left = x(Math.max(x0, b.start_nm));
          const right = x(Math.min(x1, b.end_nm));
          return (
            <g key={b.start_nm} className={`band ${masked ? 'masked' : ''}`}>
              <rect x={left} y={PAD.top} width={right - left} height={H - PAD.top - PAD.bottom} />
              <text x={(left + right) / 2} y={PAD.top - 10}>#{i + 1}</text>
            </g>
          );
        })}
        {yTicks.map((v) => (
          <g key={v} className="axis">
            <line x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} />
            <text x={PAD.left - 8} y={y(v) + 4} textAnchor="end">{v.toFixed(2)}</text>
          </g>
        ))}
        {xTicks.map((v, i) => (
          <text key={v} className="tick" x={x(v)} y={H - 22}
            textAnchor={i === 0 ? 'start' : i === 4 ? 'end' : 'middle'}>
            {v.toFixed(0)}
          </text>
        ))}
        <text className="tick axis-title" x={W / 2} y={H - 4} textAnchor="middle">Wavelength (nm)</text>
        {lines.map((l, i) => (
          <polyline key={l.id} className={`line-${l.id}`} points={paths[i]} />
        ))}
        {hover != null && (
          <line className="crosshair" x1={x(wavelengths[hover])} x2={x(wavelengths[hover])}
            y1={PAD.top} y2={H - PAD.bottom} />
        )}
      </svg>
    </figure>
  );
}

export default function PlaygroundCard({ bundle, dataset, target }) {
  const [sample, setSample] = useState(0);
  const [settings, setSettings] = useState(CLEAN);
  const deferred = useDeferredValue(settings);

  const metric = findMetric(dataset, target);
  const data = bundle.datasets[dataset];
  // Archived band edges use 3 decimals; unrounded edges would mask 2-3 extra channels.
  const bands = useMemo(
    () =>
      data.explain_bands[target].map((b) => ({
        start_nm: Number(b.start_nm.toFixed(3)),
        end_nm: Number(b.end_nm.toFixed(3)),
      })),
    [data, target]
  );
  const count = data.holdout_X.length;
  const original = data.holdout_X[sample];
  const actual = data.holdout_y[target][sample];
  const isClean = sameSettings(settings, CLEAN);

  const { input, result, ms, cleanPred } = useMemo(() => {
    const options = toEngineOptions(settings, data, bands);
    const { perturbed } = applyPerturbation(original, { ...options, seed: SEED + sample });
    let r;
    // Browser clocks are coarse, so time several real runs and report the mean.
    const start = performance.now();
    for (let i = 0; i < TIMING_RUNS; i++) r = predictSpectrum(bundle, dataset, target, perturbed);
    const elapsed = (performance.now() - start) / TIMING_RUNS;
    return {
      input: perturbed,
      result: r,
      ms: elapsed,
      cleanPred: predictSpectrum(bundle, dataset, target, original).pred,
    };
  }, [bundle, dataset, target, data, bands, original, sample, settings]);

  const cleanRmsep = useMemo(
    () => evaluateHoldoutBatch(bundle, dataset, target).rmsep,
    [bundle, dataset, target]
  );
  const rmsep = useMemo(
    () =>
      sameSettings(deferred, CLEAN)
        ? cleanRmsep
        : evaluateHoldoutBatch(bundle, dataset, target, toEngineOptions(deferred, data, bands)).rmsep,
    [bundle, dataset, target, data, bands, deferred, cleanRmsep]
  );

  const lines = useMemo(() => {
    const base = { id: 'original', label: 'Original', values: original };
    if (isClean) return [base];
    const disturbed = {
      id: 'input',
      label: settings.mask ? 'Masked input' : 'Disturbed input',
      values: input,
    };
    if (settings.mask) return [base, disturbed];
    return [
      base,
      disturbed,
      { id: 'repaired', label: 'After model repair', values: result.correctedSpectrum },
    ];
  }, [original, input, result, isClean, settings.mask]);

  const show = (v) => v.toFixed(metric.sampleDigits);
  const change = percentChange(rmsep, cleanRmsep);
  const moved = `${show(Math.abs(result.pred - cleanPred))} ${metric.unit}`;
  const step = (d) => setSample((s) => (s + d + count) % count);

  let story = 'The unmodified reading, straight from the held-out set.';
  if (settings.mask) {
    story = `The three bands the model is most sensitive to now hold the training average. The prediction moved by ${moved}.`;
  } else if (!isClean) {
    story = `The model tries to repair the reading before predicting. Its answer moved by ${moved} compared with the clean reading.`;
  }

  return (
    <section className="card" aria-labelledby="playground-title">
      <div className="card-head">
        <div>
          <h2 id="playground-title">Try it: {metric.group} · {metric.label}</h2>
          <p>The model runs live in your browser on real held-out spectra.</p>
        </div>
        <div className="sampler">
          <button type="button" className="button-quiet" onClick={() => step(-1)}>Prev</button>
          <span>Sample {sample + 1} / {count}</span>
          <button type="button" className="button-quiet" onClick={() => step(1)}>Next Sample</button>
        </div>
      </div>

      <div className="presets">
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            className="preset"
            aria-pressed={sameSettings(settings, p.settings)}
            onClick={() => setSettings(p.settings)}
          >
            <strong>{p.label}</strong>
            <span>{p.hint}</span>
          </button>
        ))}
      </div>

      <dl className="readouts">
        <div className="primary">
          <dt>Predicted</dt>
          <dd>{show(result.pred)} <small>{metric.unit}</small></dd>
        </div>
        <div>
          <dt>Actual</dt>
          <dd>{show(actual)} <small>{metric.unit}</small></dd>
        </div>
        <div>
          <dt>Error</dt>
          <dd>{show(Math.abs(result.pred - actual))} <small>{metric.unit}</small></dd>
        </div>
        <div>
          <dt>JS inference</dt>
          <dd>{ms.toFixed(2)} <small>ms</small></dd>
        </div>
        <div className={settings.mask ? 'alarm' : ''}>
          <dt>RMSEP, all {count} samples</dt>
          <dd>
            {rmsep.toFixed(metric.digits)}
            {!isClean && <small> {formatPercent(change, Math.abs(change) < 100 ? 1 : 0)}</small>}
          </dd>
        </div>
      </dl>

      <p className="story" aria-live="polite">{story}</p>

      <SpectrumChart
        wavelengths={data.wavelengths_nm}
        bands={bands}
        lines={lines}
        masked={settings.mask}
      />

      <details className="tuning">
        <summary>Fine-tune perturbations</summary>
        <div className="sliders">
          {SLIDERS.map((s) => (
            <label key={s.key}>
              <span>
                {s.label}
                <output>{settings[s.key].toFixed(s.digits)} {s.unit}</output>
              </span>
              <input
                type="range"
                min={s.min}
                max={s.max}
                step={s.step}
                value={settings[s.key]}
                onChange={(e) => {
                  const value = Number(e.target.value);
                  setSettings((prev) => ({ ...prev, [s.key]: value }));
                }}
              />
            </label>
          ))}
        </div>
      </details>
    </section>
  );
}
