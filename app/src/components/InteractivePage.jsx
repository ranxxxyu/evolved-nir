import React, { useEffect, useState } from 'react';
import { loadShowcaseBundle } from '../engine/nirEngine.js';
import { BADGES } from '../data/showcaseData.js';
import ComparisonCard from './ComparisonCard.jsx';
import PlaygroundCard from './PlaygroundCard.jsx';
import CodeModal from './CodeModal.jsx';

export default function InteractivePage() {
  const [bundle, setBundle] = useState(null);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState({ dataset: 'tecator', target: 'fat' });
  const [codeOpen, setCodeOpen] = useState(false);

  useEffect(() => {
    let cancelled = false;
    loadShowcaseBundle('./data')
      .then((b) => !cancelled && setBundle(b))
      .catch((e) => !cancelled && setError(e?.message || String(e)));
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="page">
      <header className="header">
        <div className="header-row">
          <div>
            <h1>175 Lines of Math vs Deep Learning</h1>
            <p className="subtitle">
              Shine infrared light on meat or diesel, and read out what it is made of in real time.
            </p>
          </div>
          <button
            type="button"
            className="button-quiet"
            disabled={!bundle}
            onClick={() => setCodeOpen(true)}
          >
            View 175-Line Code
          </button>
        </div>
        <ul className="badges">
          {BADGES.map((b) => (
            <li key={b.value}>
              <strong>{b.value}</strong>
              <span>{b.label}</span>
            </li>
          ))}
        </ul>
      </header>

      <main>
        <ComparisonCard selected={selected} onSelect={setSelected} />
        {bundle ? (
          <PlaygroundCard
            key={selected.dataset}
            bundle={bundle}
            dataset={selected.dataset}
            target={selected.target}
          />
        ) : (
          <section className="card status" role={error ? 'alert' : 'status'}>
            {error ? `Could not load the model: ${error}` : 'Loading the model…'}
          </section>
        )}
      </main>

      {codeOpen && <CodeModal source={bundle.source_code} onClose={() => setCodeOpen(false)} />}
    </div>
  );
}
