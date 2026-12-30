import React from 'react';
import InteractivePage from './components/InteractivePage.jsx';
import PosterStage from './poster/PosterStage.jsx';
import VideoStage from './video/VideoStage.jsx';

const params = new URLSearchParams(window.location.search);
const poster = params.get('poster');
const lang = params.get('lang') === 'zh' ? 'zh' : 'en';

export default function App() {
  if (params.get('video') === '1') return <VideoStage />;
  if (poster === 'compare' || poster === 'code') return <PosterStage variant={poster} lang={lang} />;
  // Legacy links: ?poster=en and ?poster=zh
  if (poster === 'en' || poster === 'zh') return <PosterStage variant="compare" lang={poster} />;
  return <InteractivePage />;
}
