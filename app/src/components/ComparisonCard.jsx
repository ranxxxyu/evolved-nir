import React from 'react';
import { GROUPS, MODELS, formatPercent, percentChange } from '../data/showcaseData.js';

function MetricTile({ metric, active, onSelect }) {
  const { ours, cnn, plsr } = metric.rmsep;
  const max = Math.max(ours, cnn, plsr);
  return (
    <button type="button" className="metric" aria-pressed={active} onClick={onSelect}>
      <span className="metric-head">
        <span className="metric-name">
          {metric.label} <small>{metric.unit}</small>
        </span>
        <span className="metric-gain">
          <strong>{formatPercent(percentChange(ours, cnn))}</strong> vs 1D-CNN
        </span>
      </span>
      <span className="bars">
        {MODELS.map((m) => (
          <span key={m.id} className={`bar-row ${m.id}`}>
            <span className="bar-label">{m.id === 'ours' ? 'Ours' : m.label}</span>
            <span className="bar-track">
              <span className="bar" style={{ width: `${(100 * metric.rmsep[m.id]) / max}%` }} />
            </span>
            <span className="bar-value">{metric.rmsep[m.id].toFixed(metric.digits)}</span>
          </span>
        ))}
      </span>
      <span className="metric-foot">{formatPercent(percentChange(ours, plsr))} vs PLSR</span>
    </button>
  );
}

export default function ComparisonCard({ selected, onSelect }) {
  return (
    <section className="card" aria-labelledby="comparison-title">
      <div className="card-head">
        <div>
          <h2 id="comparison-title">Prediction error on samples the model never saw</h2>
          <p>Shorter is better. Pick a measurement to try it below.</p>
        </div>
        <ul className="legend">
          {MODELS.map((m) => (
            <li key={m.id}>
              <i className={`swatch ${m.id}`} />
              {m.label}
            </li>
          ))}
        </ul>
      </div>
      {GROUPS.map((g) => (
        <div key={g.dataset} className="group">
          <h3>
            {g.label} <small>{g.note}</small>
          </h3>
          <div className="metrics">
            {g.metrics.map((m) => (
              <MetricTile
                key={m.target}
                metric={m}
                active={selected.dataset === g.dataset && selected.target === m.target}
                onSelect={() => onSelect({ dataset: g.dataset, target: m.target })}
              />
            ))}
          </div>
        </div>
      ))}
      <p className="footnote">
        Error is RMSEP, in each measurement’s own unit. Bars are scaled within each tile.
      </p>
    </section>
  );
}
