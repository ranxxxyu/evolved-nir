import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createBundleFromBuffers, evaluateHoldoutBatch, predictSpectrum, applyPerturbation } from '../app/src/engine/nirEngine.js'

const read = path => readFileSync(new URL(path, import.meta.url))
const official = JSON.parse(read('../results/holdout_verdict.json'))
const json = JSON.parse(read('../app/public/data/nir_v2_showcase.json'))
const bytes = read('../app/public/data/nir_v2_weights.bin')
const bundle = createBundleFromBuffers(json, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length))
const relative = (x,y) => Math.abs(x-y)/Math.max(Math.abs(y),1e-12)
const failures = []
const check = (ok,msg) => { if (!ok) failures.push(msg) }
const summary = []
for (const [dataset, report] of Object.entries(official.same_instrument)) {
  const data = json.datasets[dataset]
  assert.equal(data.holdout_X.length, report.n)
  for (const [target, ref] of Object.entries(report.models.hl_winner)) {
    const key = dataset + '.' + target
    const batch = opts => evaluateHoldoutBatch(bundle,dataset,target,opts)
    const py = data.python_holdout_preds[target]
    const truth = data.holdout_y[target]
    const python = Math.sqrt(py.reduce((s,p,i)=>s+(p-truth[i])**2,0)/report.n)
    batch()
    const {rmsep,preds,meanElapsedMs} = batch()
    assert.equal(preds.length,report.n)
    const maxRel = Math.max(...preds.map((p,i)=>relative(p,py[i])))
    const maxAbs = Math.max(...preds.map((p,i)=>Math.abs(p-py[i])))
    const archive = ref.holdout_rmsep
    summary.push({key,archive,python,rmsep,maxRel,maxAbs,meanElapsedMs})
    check(relative(python,archive)<5e-4 && relative(rmsep,archive)<5e-4 &&
      relative(rmsep,python)<5e-4 && maxRel<1e-3,key+' parity')
    const ab = official.interpretability.per_target[key]
    const masked = batch({ablateTop3:true})
    const increase = 100*(masked.rmsep/rmsep-1)
    console.log(key,'ablation %',increase,'official',ab.rmsep_increase_pct)
    check(increase>0 && relative(masked.rmsep,ab.rmsep_ablated)<1e-3,key+' ablation')
    const x = data.holdout_X[0]
    const infer = opts => {
      const {perturbed} = applyPerturbation(x,opts)
      const result = predictSpectrum(bundle,dataset,target,perturbed)
      assert.ok([result.pred,result.roughness,result.slipChannels,...result.correctedSpectrum].every(Number.isFinite))
      return result
    }
    const clean = infer({})
    assert.equal(clean.regime,'clean')
    const mask = applyPerturbation(x,{ablateTop3:true,top3Bands:ab.top3_bands,
      trainMean:data.train_mean,wavelengthsNm:data.wavelengths_nm})
    assert.equal(mask.ablatedMask.reduce((a,b)=>a+b),ab.ablated_channels)
    mask.perturbed.forEach((v,i)=>assert.equal(v,mask.ablatedMask[i]?data.train_mean[i]:x[i]))
    const [low, high] = bundle.models[key].rough
    const mild = infer({noiseSigma:(low+high)/2,seed:42})
    check(mild.regime === 'noisy_1',key+' mild noise')
    const noisy = infer({noiseSigma:0.01,seed:42})
    const shifted = infer({shiftChannels:1.5})
    const spiked = infer({spikeIdx:50,spikeAmp:0.2})
    check(noisy.roughness>clean.roughness && noisy.regime === 'noisy_2',key+' noise')
    check(shifted.regime==='slipped' && shifted.slipChannels>0,key+' shift')
    check(spiked.spikesRepaired>0 && Math.abs(spiked.despikedSpectrum[50]-x[50])<0.02,key+' spike')
  }
}
console.table(summary)
assert.equal(summary.length,6)
assert.deepEqual(failures,[])
