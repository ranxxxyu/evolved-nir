// Single-spectrum port of the archived multiscale_local candidate.
const EDGE = 5
const THIRD = [-.05, .3, -.75, 1, -.75, .3, -.05]
const clamp = (x, a, b) => Math.min(b, Math.max(a, x))

export async function loadShowcaseBundle(baseUrl = './data') {
  async function get(file, type) {
    const response = await fetch(baseUrl.replace(/\/$/, '') + '/' + file)
    if (!response.ok) throw new Error(file + ' HTTP ' + response.status)
    return response[type]()
  }
  const json = await get('nir_v2_showcase.json', 'json')
  return createBundleFromBuffers(json, await get(json.weights_manifest.binary_file, 'arrayBuffer'))
}

export function createBundleFromBuffers(jsonObj, arrayBuffer) {
  const manifest = jsonObj.weights_manifest
  if (arrayBuffer.byteLength !== manifest.byte_length) throw new Error('Weight size mismatch')
  function unpack(v) {
    if (Array.isArray(v)) return v.map(unpack)
    if (!v || typeof v !== 'object') return v
    if (v.shape) {
      const n = v.shape.reduce((a,b) => a*b, 1)
      const hi = new Float32Array(arrayBuffer, v.offset, n)
      if (v.residual_offset == null) return hi
      const lo = new Float32Array(arrayBuffer, v.residual_offset, n)
      return Float64Array.from(hi, (x,i)=>x+lo[i])
    }
    return Object.fromEntries(Object.entries(v).map(([k,x]) => [k, unpack(x)]))
  }
  return {...jsonObj, models: unpack(manifest.models)}
}

function rows(x) {
  let mean = 0, ss = 0
  for (let i=0; i<x.length; i++) mean += x[i]
  mean /= x.length
  const z = new Float64Array(x.length)
  for (let i=0; i<x.length; i++) {
    z[i] = x[i]-mean
    ss += z[i]*z[i]
  }
  const sd = Math.sqrt(ss/x.length + 1e-300)
  for (let i=0; i<x.length; i++) z[i] /= sd
  return {z,mean,sd}
}

function roughness(x) {
  let ss = 0
  for (let i=EDGE+3; i<x.length-EDGE; i++) {
    const d = x[i]-3*(x[i-1]-x[i-2])-x[i-3]
    ss += d*d
  }
  return Math.sqrt(ss/(20*(x.length-2*EDGE-3)))
}

// Row-major vector-matrix product. Accumulate in double precision.
function multiply(x, matrix) {
  const n = matrix.length/x.length
  const out = new Float64Array(n)
  for (let i=0, k=0; i<x.length; i++) {
    const a = x[i]
    for (let j=0; j<n; j++) out[j] += a*matrix[k++]
  }
  return out
}

function project(x, H) {
  const tmp = multiply(x,H)
  const out = new Float64Array(x.length)
  for (let i=0,k=0; i<x.length; i++) {
    let sum = 0
    for (let j=0; j<tmp.length; j++) sum += tmp[j]*H[k++]
    out[i] = sum
  }
  return out
}

function despike(x,s) {
  let count = 0
  for (; count<3; count++) {
    const d = x.map((v,i)=>v-s.m[i])
    const fit = project(d,s.H)
    let best = -1, index = -1, correction = 0
    for (let j=0; j<x.length; j++) {
      const a = (d[j]-fit[j])/s.diag[j]
      const size = Math.abs(a)
      if (size <= s.spike[j]) continue
      let local = 0
      for (let k=0; k<7; k++) {
        const p = Math.abs(j+k-3)
        local += THIRD[k]*x[p<x.length ? p : 2*x.length-2-p]
      }
      const score = size*Math.sqrt(s.diag[j])
      if (Math.abs(local-a)<.8*size && score>best) {
        best = score
        index = j
        correction = a
      }
    }
    if (index<0) break
    x[index] -= correction
  }
  return count
}

function slope(x) {
  const n = x.length
  const g = new Float64Array(n)
  g[0] = x[1]-x[0]
  g[n-1] = x[n-1]-x[n-2]
  for (let i=1; i<n-1; i++) g[i] = .5*(x[i+1]-x[i-1])
  return g
}

function resample(x,d) {
  const g = slope(x), n = x.length
  const out = new Float64Array(n)
  for (let j=0; j<n; j++) {
    const raw = j-d, pos = clamp(raw,0,n-1)
    const i = Math.min(Math.floor(pos),n-2), f = pos-i
    const u = g[i], v = g[i+1], b = x[i+1]
    const a = x[i]+(raw-pos)*(f>.5 ? v : u)
    const quad = 3*(b-a)-2*u-v, cubic = 2*(a-b)+u+v
    out[j] = a+f*(u+f*(quad+f*cubic))
  }
  return out
}

function slip(z,s) {
  let d = 0
  for (let step=0; step<2; step++) {
    const y = step ? resample(z,d) : z
    const g = slope(y).subarray(EDGE,z.length-EDGE)
    const fit = project(g,s.Q)
    let num = 0, den = 0
    for (let i=0; i<g.length; i++) {
      const w = g[i]-fit[i]
      num += w*(y[i+EDGE]-s.c[i+EDGE])
      den += w*g[i]
    }
    d = clamp(d+num/(den+1e-300),-3,3)
  }
  return d
}

function view(x,{kernel,edge,step}) {
  const r = kernel.length>>1
  const out = new Float64Array(Math.ceil((x.length-2*edge)/step))
  for (let j=edge,i=0; j<x.length-edge; j+=step) {
    let sum = 0
    for (let k=0; k<kernel.length; k++) sum += kernel[k]*x[clamp(j+k-r,0,x.length-1)]
    out[i++] = sum
  }
  return rows(out).z
}

function evaluate(x,views) {
  let out = 0
  for (const s of views) {
    const a = multiply(view(x,s),s.V)
    for (let i=0; i<a.length; i++) a[i] -= s.m[i]
    const distances = new Float64Array(s.A.length/a.length)
    for (let i=0,k=0; i<distances.length; i++) {
      let d = 0
      for (let j=0; j<a.length; j++) {
        const diff = a[j]-s.A[k++]
        d += diff*diff
      }
      distances[i] = d
    }
    for (let k=0; k<s.lengths.length; k++) {
      const l2 = s.lengths[k]**2, dual = s.duals[k]
      let sum = 0
      for (let i=0; i<dual.length; i++) sum += (l2*Math.exp(-distances[i]/(2*l2))+100)*dual[i]
      out += sum
    }
  }
  return out
}

export function predictSpectrum(bundle,dataset,target,spectrum) {
  const start = performance.now()
  const s = bundle.models[dataset+'.'+target]
  if (!s || spectrum.length!==s.c.length) throw new Error('Invalid model or spectrum length')
  const x = Float64Array.from(spectrum)
  const spikesRepaired = despike(x,s)
  const {z,mean,sd} = rows(x)
  const rough = roughness(x), d = slip(z,s)
  const level = rough>s.rough[1] ? 2 : rough>s.rough[0] ? 1 : 0
  let regime = 'clean', corrected = z, views = s.clean
  if (level) {
    regime = 'noisy_'+level
    const model = s.noisy[level-1]
    const smoothed = project(z.map((v,i)=>v-s.c[i]),model.W)
    corrected = smoothed.map((v,i)=>v+s.c[i])
    views = model.views
  } else if (Math.abs(d)>s.slip) {
    regime = 'slipped'
    corrected = resample(z,d)
    views = s.slipped
  }
  const pred = s.my+s.sy*evaluate(corrected,views)
  const correctedSpectrum = corrected.map(v=>mean+sd*v)
  return {pred,elapsedMs:performance.now()-start,regime,slipChannels:d,spikesRepaired,
    roughness:rough,despikedSpectrum:x,correctedSpectrum}
}

export function applyPerturbation(spectrum, opts={}) {
  const {spikeAmp=0,spikeIdx=Math.floor(spectrum.length/2),noiseSigma=0,shiftChannels=0,
    ablateTop3=false,top3Bands,wavelengthsNm,trainMean,seed=7} = opts
  // A positive simulated slip samples x[i+d]; the registration step samples x[i-d].
  const perturbed = shiftChannels ? resample(spectrum,-shiftChannels) : Float64Array.from(spectrum)
  const ablatedMask = new Uint8Array(spectrum.length)
  let state = seed>>>0
  function random() {
    state = (Math.imul(1664525,state)+1013904223)>>>0
    return (state+.5)/4294967296
  }
  for (let i=0; i<perturbed.length; i++) {
    if (noiseSigma) perturbed[i] += noiseSigma*Math.sqrt(-2*Math.log(random()))*Math.cos(2*Math.PI*random())
    if (i===spikeIdx) perturbed[i] += spikeAmp
    if (ablateTop3 && top3Bands.some(b=>wavelengthsNm[i]>=b.start_nm && wavelengthsNm[i]<=b.end_nm)) {
      ablatedMask[i] = 1
      // The archived audit zeros the deviation from the training mean.
      perturbed[i] = trainMean ? trainMean[i] : 0
    }
  }
  return {perturbed,ablatedMask}
}

export function evaluateHoldoutBatch(bundle,dataset,target,perturbOpts=null) {
  const data = bundle.datasets[dataset]
  const preds = [], regimeCounts = {clean:0,slipped:0,noisy_1:0,noisy_2:0}
  let ss = 0, elapsed = 0
  for (const [i,x] of data.holdout_X.entries()) {
    const input = perturbOpts ? applyPerturbation(x,{
      trainMean:data.train_mean,wavelengthsNm:data.wavelengths_nm,top3Bands:bundle.verdict_metrics[dataset][target].top3_bands,
      ...perturbOpts,seed:(perturbOpts.seed??7)+i
    }).perturbed : x
    const result = predictSpectrum(bundle,dataset,target,input)
    preds.push(result.pred)
    regimeCounts[result.regime]++
    ss += (result.pred-data.holdout_y[target][i])**2
    elapsed += result.elapsedMs
  }
  return {rmsep:Math.sqrt(ss/preds.length),preds,meanElapsedMs:elapsed/preds.length,regimeCounts}
}

