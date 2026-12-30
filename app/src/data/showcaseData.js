// RMSEP values are copied at full precision from the archived locked-holdout results.
// Percentages are derived from them, never typed in by hand.

export const BADGES = [
  { value: '175 Lines', label: 'pure NumPy / SciPy' },
  { value: '$1.62 Evolved', label: 'total search cost' },
  { value: '0.45 ms CPU', label: 'P95 latency, Python' },
  { value: '-54.9% vs 1D-CNN', label: 'average error, 6 tests' },
];

export const MODELS = [
  { id: 'ours', label: 'Our 175-Line Code' },
  { id: 'cnn', label: '1D-CNN' },
  { id: 'plsr', label: 'PLSR' },
];

export const GROUPS = [
  {
    dataset: 'tecator',
    label: 'Meat',
    note: 'Tecator, 54 held-out samples',
    metrics: [
      { target: 'fat', label: 'Fat', unit: '%', digits: 3, sampleDigits: 2,
        rmsep: { ours: 0.5552766698748135, cnn: 1.3494097663027478, plsr: 1.660302475937931 } },
      { target: 'protein', label: 'Protein', unit: '%', digits: 3, sampleDigits: 2,
        rmsep: { ours: 0.36717205236210204, cnn: 1.2726570156277373, plsr: 0.6204866828375445 } },
      { target: 'moisture', label: 'Moisture', unit: '%', digits: 3, sampleDigits: 2,
        rmsep: { ours: 0.7625417826067958, cnn: 1.4168976889583937, plsr: 1.638736914009349 } },
    ],
  },
  {
    dataset: 'diesel',
    label: 'Diesel Fuel',
    note: '25 held-out samples',
    metrics: [
      { target: 'd4052', label: 'Density', unit: 'g/mL', digits: 5, sampleDigits: 4,
        rmsep: { ours: 0.0025450115139225202, cnn: 0.006237629804549894, plsr: 0.00360939773636197 } },
      { target: 'bp50', label: 'Boiling Point', unit: '°C', digits: 3, sampleDigits: 1,
        rmsep: { ours: 4.556038958008221, cnn: 9.098434377854439, plsr: 4.954794591058176 } },
      { target: 'visc', label: 'Viscosity', unit: 'cSt', digits: 3, sampleDigits: 3,
        rmsep: { ours: 0.18749690649832837, cnn: 0.33402254566517064, plsr: 0.2095082343775327 } },
    ],
  },
];

export function findMetric(dataset, target) {
  const group = GROUPS.find((g) => g.dataset === dataset);
  return { ...group.metrics.find((m) => m.target === target), group: group.label };
}

export function percentChange(value, baseline) {
  return 100 * (value / baseline - 1);
}

export function formatPercent(value, digits = 1) {
  const text = value.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  return `${value > 0 ? '+' : ''}${text}%`;
}

export const CLEAN = { shift: 0, spike: 0, noise: 0, mask: false };

export const PRESETS = [
  { id: 'clean', label: 'Clean Spectrum', hint: 'The original reading', settings: CLEAN },
  { id: 'fault', label: 'Sensor Fault', hint: 'Spike + Shift',
    settings: { shift: 1.4, spike: 3, noise: 0, mask: false } },
  { id: 'mask', label: 'Mask Top-3 Bands', hint: 'Hide what the model relies on',
    settings: { ...CLEAN, mask: true } },
];

export const SLIDERS = [
  { key: 'shift', label: 'Shift', unit: 'ch', min: -3, max: 3, step: 0.1, digits: 1 },
  { key: 'noise', label: 'Noise', unit: 'σ', min: 0, max: 0.01, step: 0.0005, digits: 4 },
  { key: 'spike', label: 'Spike', unit: '×', min: 0, max: 5, step: 0.1, digits: 1 },
];
