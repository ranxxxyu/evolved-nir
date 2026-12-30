import React, { useEffect, useRef, useState } from 'react';

export default function CodeModal({ source, onClose }) {
  const ref = useRef(null);
  const [copyLabel, setCopyLabel] = useState('Copy');

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog.open) dialog.showModal();
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = '';
    };
  }, []);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(source);
      setCopyLabel('Copied');
    } catch {
      setCopyLabel('Copy failed');
    }
  };

  return (
    <dialog
      ref={ref}
      className="code-modal"
      aria-labelledby="code-title"
      onClose={onClose}
      onClick={(e) => e.target === ref.current && ref.current.close()}
    >
      <div className="code-body">
        <div className="code-head">
          <div>
            <h2 id="code-title">The entire model</h2>
            <p>175 lines of code, not counting comments, docstrings and blank lines.</p>
          </div>
          <div className="code-actions">
            <button type="button" className="button-quiet" onClick={copy}>
              {copyLabel}
            </button>
            <button type="button" className="button-quiet" onClick={() => ref.current.close()}>
              Close
            </button>
          </div>
        </div>
        <pre tabIndex={0}>
          <code>
            {source.trimEnd().split('\n').map((line, i) => (
              <span key={i} className="code-line">
                {line}
                {'\n'}
              </span>
            ))}
          </code>
        </pre>
      </div>
    </dialog>
  );
}
