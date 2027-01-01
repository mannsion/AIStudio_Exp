import { test } from 'bun:test'
import {
  MERGE_ARCHITECTURES, architectureForFamily, architectureView, discoverBlocks, normalizeKey,
} from '../../src/plugins/model-studio/domain/merge/architectures.ts'
import {
  alphaForKey, applyPreset, bandAverages, cellValue, compileRules, curve, emptyWeights, scaleWeights, setBand, setBlock, setCell, setElement, weightsText,
} from '../../src/plugins/model-studio/domain/merge/matrix.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** The tensor names of a Krea 2 diffusion model, as its files list them (verified from the user's files). */
function krea2Keys(prefix = ''): string[] {
  const keys: string[] = ['first.weight', 'first.bias', 'tmlp.0.weight', 'tmlp.0.bias', 'tmlp.2.weight', 'tproj.1.weight', 'txtmlp.0.scale', 'txtmlp.1.weight', 'txtmlp.3.weight', 'txtfusion.projector.weight']
  for (const n of [0, 1]) {
    for (const kind of ['layerwise_blocks', 'refiner_blocks']) keys.push(`txtfusion.${kind}.${n}.attn.wq.weight`, `txtfusion.${kind}.${n}.attn.wv.weight`, `txtfusion.${kind}.${n}.mlp.up.weight`, `txtfusion.${kind}.${n}.prenorm.scale`)
  }
  for (let n = 0; n < 28; n++) {
    for (const name of ['wq', 'wk', 'wv', 'wo', 'gate']) keys.push(`blocks.${n}.attn.${name}.weight`)
    keys.push(`blocks.${n}.attn.qknorm.qnorm.scale`, `blocks.${n}.attn.qknorm.knorm.scale`)
    for (const name of ['gate', 'up', 'down']) keys.push(`blocks.${n}.mlp.${name}.weight`)
    keys.push(`blocks.${n}.mod.lin.weight`, `blocks.${n}.prenorm.scale`, `blocks.${n}.postnorm.scale`)
  }
  keys.push('last.linear.weight', 'last.modulation.lin.weight', 'last.norm.scale')
  return keys.map((key) => prefix + key)
}

const krea2View = () => architectureView('krea2', 'model', discoverBlocks('krea2', 'model', krea2Keys('model.diffusion_model.')))

test('Krea 2 blocks are discovered from a real key list, with or without the prefix', () => {
  for (const prefix of ['', 'model.diffusion_model.', 'diffusion_model.']) {
    const ids = discoverBlocks('krea2', 'model', krea2Keys(prefix))
    assert(ids.length === 38, `38 blocks, got ${ids.length}`)
    assert(ids[0] === 'first' && ids[ids.length - 1] === 'last')
    assert(ids.includes('block.0') && ids.includes('block.27') && !ids.includes('block.28'))
    assert(ids.includes('txt.layer.1') && ids.includes('txt.refiner.0') && ids.includes('txt.projector') && ids.includes('txtmlp'))
  }
  assert(normalizeKey('model.diffusion_model.blocks.0.mlp.up.weight', ['model.diffusion_model.', 'diffusion_model.']) === 'blocks.0.mlp.up.weight')
})

test('Krea 2 view: bands, elements and what applies where', () => {
  const view = krea2View()
  const band = (id: string) => view.bands.find((item) => item.id === id)!
  assert(view.bands.map((item) => item.id).join() === 'input,time,text,early,middle,late,output')
  assert(band('early').blocks.length === 10 && band('middle').blocks.length === 9 && band('late').blocks.length === 9)
  assert(band('early').blocks[9] === 'block.9' && band('middle').blocks[0] === 'block.10' && band('late').blocks[8] === 'block.27')
  assert(band('text').blocks.length === 6 && band('time').blocks.join() === 'tmlp,tproj')
  assert(view.applicable['block.0'].join() === 'attn_qk,attn_v,attn_out,mlp,mod,norm')
  assert(view.applicable['txt.layer.0'].join() === 'attn_qk,attn_v,attn_out,mlp,norm', 'text blocks have no modulation')
  assert(view.applicable['first'].join() === 'all' && view.applicable['last'].join() === 'all')
  assert(view.elements.some((element) => element.id === 'all') && view.elements.find((element) => element.id === 'attn_qk')!.pattern === 'attn\\.(?:wq|wk|qknorm)\\.')
  const first = view.blocks.find((block) => block.id === 'block.0')!
  const last = view.blocks.find((block) => block.id === 'block.27')!
  assert(first.position === 0 && last.position === 1 && first.main)
  assert(view.blocks.find((block) => block.id === 'first')!.position === 0 && view.blocks.find((block) => block.id === 'last')!.position === 1)
  const ids = view.presets.map((preset) => preset.id)
  for (const id of ['flat', 'ramp_in', 'composition', 'style', 'text', 'detail', 'lighting', 'knowledge']) assert(ids.includes(id), id)
  assert(!ids.includes('in_only'))
  // a VAE or text encoder offers the shape presets only
  const vae = architectureView('krea2', 'vae', discoverBlocks('krea2', 'vae', ['decoder.up.0.block.0.conv1.weight', 'decoder.up.1.block.0.conv1.weight', 'decoder.up.2.block.0.conv1.weight', 'decoder.conv_out.weight']))
  assert(vae.presets.map((preset) => preset.id).join() === 'flat,ramp_in,ramp_out,middle')
  assert(vae.blocks.map((block) => block.id).join() === 'decoder.up.0,decoder.up.1,decoder.up.2,decoder.conv_out')
})

test('rules: an element that differs gets its own rule before the block rule', () => {
  const view = krea2View()
  let weights = emptyWeights(view, 0.5)
  assert(compileRules(view, weights).length === 38 && compileRules(view, weights).every(([, value]) => value === 0.5), 'all equal: one rule per block')
  weights = setCell(view, weights, 'block.0', 'attn_qk', 0.3)
  const rules = compileRules(view, weights)
  assert(rules.length === 39)
  const element = rules.findIndex(([pattern]) => pattern === '^blocks\\.0\\..*?attn\\.(?:wq|wk|qknorm)\\.')
  const block = rules.findIndex(([pattern]) => pattern === '^blocks\\.0\\.')
  assert(element >= 0 && block > element && rules[element][1] === 0.3 && rules[block][1] === 0.5)
  assert(alphaForKey(rules, 0.9, 'blocks.0.attn.wq.weight') === 0.3 && alphaForKey(rules, 0.9, 'blocks.0.attn.qknorm.knorm.scale') === 0.3)
  assert(alphaForKey(rules, 0.9, 'blocks.0.attn.wv.weight') === 0.5 && alphaForKey(rules, 0.9, 'blocks.0.mlp.up.weight') === 0.5)
  assert(alphaForKey(rules, 0.9, 'blocks.10.attn.wq.weight') === 0.5 && alphaForKey(rules, 0.9, 'blocks.1.attn.wq.weight') === 0.5, 'blocks.1 is not blocks.10')
  assert(alphaForKey(rules, 0.9, 'something.else.weight') === 0.9, 'outside every block: the default')
})

test('setters touch only what they name', () => {
  const view = krea2View()
  const base = emptyWeights(view, 0)
  const band = setBand(view, base, 'late', 1)
  assert(cellValue(band, 'block.19', 'mlp') === 1 && cellValue(band, 'block.27', 'mod') === 1 && cellValue(band, 'block.18', 'mlp') === 0)
  assert(cellValue(base, 'block.19', 'mlp') === 0, 'the original is not changed')
  const block = setBlock(view, base, 'block.3', 0.7)
  assert(cellValue(block, 'block.3', 'norm') === 0.7 && cellValue(block, 'block.4', 'norm') === 0)
  const row = setElement(view, base, 'mod', 0.4)
  assert(cellValue(row, 'block.0', 'mod') === 0.4 && cellValue(row, 'block.27', 'mod') === 0.4 && cellValue(row, 'block.0', 'mlp') === 0)
  assert(cellValue(row, 'txt.layer.0', 'mod') === 0, 'modulation does not apply to text blocks')
  assert(setCell(view, base, 'txt.layer.0', 'mod', 1) === base, 'a cell that does not exist is refused')
  const scaled = scaleWeights(band, 0.5)
  assert(cellValue(scaled, 'block.20', 'mlp') === 0.5 && scaled.default === 0)
})

test('presets fill the matrix by role and element', () => {
  const view = krea2View()
  const start = emptyWeights(view, 0.25)
  const at = (id: string, block: string, element: string, value?: number) => cellValue(applyPreset(view, start, id, value), block, element)
  assert(at('flat', 'block.5', 'mlp', 0.6) === 0.6 && at('flat', 'first', 'all', 0.6) === 0.6)
  assert(at('composition', 'first', 'all') === 1 && at('composition', 'block.9', 'mlp') === 1 && at('composition', 'block.10', 'mlp') === 0 && at('composition', 'last', 'all') === 0)
  assert(at('style', 'block.19', 'mlp') === 1 && at('style', 'last', 'all') === 1 && at('style', 'block.18', 'mlp') === 0)
  assert(at('text', 'txt.layer.0', 'attn_qk') === 1 && at('text', 'txtmlp', 'all') === 1 && at('text', 'block.0', 'attn_qk') === 0)
  assert(at('detail', 'block.12', 'mlp') === 1 && at('detail', 'block.12', 'attn_v') === 0 && at('detail', 'block.3', 'mlp') === 0 && at('detail', 'block.25', 'mlp') === 1)
  assert(at('lighting', 'block.3', 'mod') === 1 && at('lighting', 'block.3', 'mlp') === 0 && at('lighting', 'tmlp', 'all') === 1 && at('lighting', 'first', 'all') === 0)
  assert(at('knowledge', 'block.3', 'mlp') === 1 && at('knowledge', 'block.3', 'attn_qk') === 0)
  assert(at('ramp_in', 'block.0', 'mlp') === 0 && at('ramp_in', 'block.27', 'mlp') === 1 && at('ramp_in', 'block.13', 'mlp') > 0.4)
  assert(at('ramp_out', 'block.0', 'mlp') === 1 && at('ramp_out', 'block.27', 'mlp') === 0)
  assert(at('middle', 'block.13', 'mlp') > 0.95 && at('middle', 'block.0', 'mlp') < 0.1 && at('middle', 'first', 'all') === 0)
  assert(applyPreset(view, start, 'nope') === start, 'an unknown preset changes nothing')
  assert(applyPreset(view, start, 'flat', 0.6).default === 0.25, 'the default is kept')
})

test('curves run over a band or over the repeated blocks', () => {
  const view = krea2View()
  const base = emptyWeights(view, 0)
  const line = curve(view, base, { from: 0, to: 1, shape: 'linear' })
  assert(cellValue(line, 'block.0', 'mlp') === 0 && cellValue(line, 'block.27', 'mlp') === 1 && cellValue(line, 'first', 'all') === 0)
  const middle = cellValue(line, 'block.13', 'mlp')
  assert(middle > 0.45 && middle < 0.5)
  const bell = curve(view, base, { band: 'middle', from: 0, to: 1, shape: 'bell' })
  assert(cellValue(bell, 'block.10', 'mlp') === 0 && cellValue(bell, 'block.14', 'mlp') === 1 && cellValue(bell, 'block.20', 'mlp') === 0)
  const step = curve(view, base, { band: 'early', from: 0.2, to: 0.8, shape: 'step' })
  assert(cellValue(step, 'block.0', 'mlp') === 0.2 && cellValue(step, 'block.9', 'mlp') === 0.8)
  const smooth = curve(view, base, { band: 'late', from: 0, to: 1, shape: 'smooth' })
  assert(cellValue(smooth, 'block.19', 'mlp') === 0 && cellValue(smooth, 'block.27', 'mlp') === 1 && cellValue(smooth, 'block.23', 'mlp') === 0.5)
})

test('summaries say what the matrix holds', () => {
  const view = krea2View()
  const weights = setBand(view, emptyWeights(view, 0.5), 'late', 0.9)
  const averages = bandAverages(view, weights)
  assert(averages.find((item) => item.band === 'late')!.value === 0.9 && averages.find((item) => item.band === 'early')!.value === 0.5)
  const text = weightsText(view, weights)
  assert(text.includes('default 0.5') && text.includes('Early (block.0 … block.9): 0.5') && text.includes('Late (block.19 … block.27): 0.9'))
  const ramp = weightsText(view, applyPreset(view, weights, 'ramp_in'))
  assert(ramp.includes('avg') && ramp.includes('0 to'))
})

test('SDXL: checkpoint prefixes, the catch-all element is the baseline', () => {
  const keys = [
    'model.diffusion_model.time_embed.0.weight', 'model.diffusion_model.label_emb.0.0.weight', 'model.diffusion_model.input_blocks.0.0.weight',
    'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight', 'model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight',
    'model.diffusion_model.input_blocks.4.0.in_layers.0.weight', 'model.diffusion_model.middle_block.1.transformer_blocks.0.ff.net.0.proj.weight',
    'model.diffusion_model.output_blocks.2.0.skip_connection.weight', 'model.diffusion_model.out.0.weight',
    'conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight', 'first_stage_model.encoder.conv_in.weight',
  ]
  const ids = discoverBlocks('sdxl', 'model', keys)
  assert(ids.join() === 'time_embed,label_emb,in.0,in.4,mid,out.2,out', ids.join())
  const view = architectureView('sdxl', 'model', ids)
  assert(view.applicable['in.4'].join() === 'attn1,attn2,ff,resnet,proj,norm,other' && view.applicable['time_embed'].join() === 'all' && view.applicable['out'].join() === 'all')
  assert(view.bands.map((band) => band.id).join() === 'in,mid,out,other' && view.bands[3].blocks.join() === 'time_embed,label_emb,out')
  const weights = setCell(view, emptyWeights(view, 0), 'in.4', 'attn2', 1)
  const rules = compileRules(view, weights)
  assert(rules.some(([pattern, value]) => pattern === '^input_blocks\\.4\\..*?\\.attn2\\.' && value === 1))
  assert(rules.some(([pattern, value]) => pattern === '^input_blocks\\.4\\.' && value === 0))
  assert(alphaForKey(rules, 0.5, 'input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight') === 1)
  assert(alphaForKey(rules, 0.5, 'input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight') === 0)
  assert(alphaForKey(rules, 0.5, 'input_blocks.4.0.in_layers.0.weight') === 0)
  // the text encoder and the VAE are discovered without the checkpoint prefixes
  const layers = Array.from({ length: 12 }, (_, n) => `conditioner.embedders.0.transformer.text_model.encoder.layers.${n}.mlp.fc1.weight`)
  const resblocks = Array.from({ length: 4 }, (_, n) => `conditioner.embedders.1.model.transformer.resblocks.${n}.mlp.c_fc.weight`)
  const text = discoverBlocks('sdxl', 'text_encoder', [...layers, ...resblocks])
  assert(text.length === 16 && text[0] === 'embedders.0.transformer.text_model.encoder.layers.0' && text[15] === 'embedders.1.model.transformer.resblocks.3', text.join())
  assert(MERGE_ARCHITECTURES.sdxl.prefixes.vae === 'first_stage_model.' && MERGE_ARCHITECTURES.sdxl.layout === 'checkpoint')
  // SuperMerger-style presets
  const only = applyPreset(view, emptyWeights(view, 0), 'out_only')
  assert(cellValue(only, 'out.2', 'attn2') === 1 && cellValue(only, 'in.4', 'attn2') === 0 && cellValue(only, 'mid', 'ff') === 0)
})

test('Qwen-Image 2.1 and FLUX.1 blocks and elements', () => {
  const qwenKeys = [
    'img_in.weight', 'txt_in.weight', 'time_text_embed.timestep_embedder.linear_1.weight', 'modulation.weight', 'norm_out.linear.weight', 'proj_out.weight',
    ...Array.from({ length: 32 }, (_, n) => `transformer_blocks.${n}.attn.to_q.weight`),
  ]
  const qwenIds = discoverBlocks('qwen-image-2.1', 'model', qwenKeys)
  assert(qwenIds.length === 6 + 32 && qwenIds[4] === 'block.0')
  const qwen = architectureView('qwen-image-2.1', 'model', qwenIds)
  assert(qwen.bands.find((band) => band.id === 'early')!.blocks.length === 11 && qwen.bands.find((band) => band.id === 'middle')!.blocks.length === 11 && qwen.bands.find((band) => band.id === 'late')!.blocks.length === 10)
  assert(qwen.applicable['block.3'].join() === 'attn_qk,attn_v,attn_out,mlp')
  assert(cellValue(applyPreset(qwen, emptyWeights(qwen, 0), 'text'), 'txt_in', 'all') === 1, 'txt_in is the text region')
  const fluxKeys = [
    'img_in.weight', 'time_in.in_layer.weight', 'guidance_in.in_layer.weight', 'vector_in.in_layer.weight', 'txt_in.weight', 'final_layer.linear.weight',
    ...Array.from({ length: 19 }, (_, n) => `double_blocks.${n}.img_attn.qkv.weight`),
    ...Array.from({ length: 38 }, (_, n) => `single_blocks.${n}.linear1.weight`),
  ]
  const fluxIds = discoverBlocks('flux1', 'model', fluxKeys)
  const flux = architectureView('flux1', 'model', fluxIds)
  assert(fluxIds.length === 6 + 19 + 38 && flux.bands.map((band) => band.id).join() === 'input,double,single_early,single_late,output')
  assert(flux.applicable['double.0'].join() === 'img_attn,txt_attn,img_mlp,txt_mlp,img_mod,txt_mod' && flux.applicable['single.0'].join() === 'linear1,linear2,mod,norm')
  assert(flux.bands.find((band) => band.id === 'single_late')!.blocks.length === 19)
})

test('FLUX 3 Klein resolves its streams and single blocks', () => {
  const layer = (prefix: string) => ['qkv', 'attn_out', 'mlp_in', 'mlp_out'].map((name) => `${prefix}.${name}.weight`).concat(`${prefix}.norm.query_norm.scale`, `${prefix}.norm.key_norm.scale`)
  const keys = [
    'emb_in.image.weight', 'emb_in.image_cond.weight', 'time_in.in_layer.weight', 'time_in.out_layer.weight', 'ref_time_in.in_layer.weight', 'txt_in.weight',
    ...['image', 'image_cond', 'txt'].flatMap((s) => [`early_stream_modulations.${s}.lin.weight`, `single_stream_modulations.${s}.lin.weight`]),
    ...Array.from({ length: 5 }, (_, n) => [...layer(`content_mode_blocks.image.${n}`), ...layer(`content_mode_blocks.image_cond.${n}`), ...layer(`txt_mode_blocks.${n}`)]).flat(),
    ...Array.from({ length: 28 }, (_, n) => layer(`single_blocks.${n}`)).flat(),
    'final_layer.image.adaLN_modulation.1.weight', 'final_layer.image.linear.weight',
  ]
  const ids = discoverBlocks('flux3-klein', 'model', keys)
  const view = architectureView('flux3-klein', 'model', ids)
  assert(ids.filter((id) => id.startsWith('single.')).length === 28 && ids.includes('single.27') && ids.includes('content.cond.4') && ids.includes('content.txt.0'), ids.join())
  assert(view.bands.map((band) => band.id).join() === 'input,modulation,content,single_early,single_late,output', view.bands.map((band) => band.id).join())
  assert(view.bands.find((band) => band.id === 'single_early')!.blocks.length === 14 && view.bands.find((band) => band.id === 'single_late')!.blocks.length === 14)
  assert(view.bands.find((band) => band.id === 'content')!.blocks.length === 15)
  assert(view.applicable['single.5'].join() === 'attn_qkv,attn_out,mlp,norm' && view.applicable['early_mod'].join() === 'mod')
  const single = view.blocks.find((block) => block.id === 'single.5')!
  assert(new RegExp(single.pattern).test('single_blocks.5.qkv.weight') && !new RegExp(single.pattern).test('single_blocks.15.qkv.weight'))
  const image = view.blocks.find((block) => block.id === 'content.image.2')!
  assert(new RegExp(image.pattern).test('content_mode_blocks.image.2.mlp_in.weight') && !new RegExp(image.pattern).test('content_mode_blocks.image_cond.2.mlp_in.weight'))
  assert(architectureForFamily('flux3-klein', () => null) === 'flux3-klein' && MERGE_ARCHITECTURES['flux3-klein'].clipType === 'flux3')
})

test('other architectures get blocks from their tensor names', () => {
  const keys = ['embed.weight', ...Array.from({ length: 5 }, (_, n) => `blocks.${n}.attn.weight`), 'final.weight']
  const ids = discoverBlocks('generic', 'model', keys)
  assert(ids.join() === 'embed,blocks.0,blocks.1,blocks.2,blocks.3,blocks.4,final', ids.join())
  const view = architectureView('generic', 'model', ids)
  assert(view.bands.map((band) => band.id).join() === 'input,early,middle,late,output')
  assert(view.bands[1].blocks.length === 2 && view.bands[2].blocks.length === 2 && view.bands[3].blocks.length === 1)
  assert(view.elements.length === 1 && view.elements[0].id === 'all' && view.presets.every((preset) => !['detail', 'text', 'lighting'].includes(preset.id)))
  const rules = compileRules(view, emptyWeights(view, 1))
  assert(rules.length === 7 && rules.some(([pattern]) => pattern === '^embed(?:\\.|$)') && rules.some(([pattern]) => pattern === '^blocks\\.3\\.'))
  assert(alphaForKey(rules, 0, 'blocks.3.attn.weight') === 1 && alphaForKey(rules, 0, 'embed.weight') === 1)
})

test('families map to architectures through their parents', () => {
  const parents = (family: string) => ({ 'krea2-turbo': 'krea2', illustrious: 'sdxl', 'noob-vpred': 'noobai', noobai: 'illustrious' } as Record<string, string>)[family] ?? null
  assert(architectureForFamily('krea2', parents) === 'krea2' && architectureForFamily('krea2-turbo', parents) === 'krea2')
  assert(architectureForFamily('noob-vpred', parents) === 'sdxl' && architectureForFamily('flux1-kontext', parents) === 'flux1')
  assert(architectureForFamily('qwen-image-2.1', parents) === 'qwen-image-2.1' && architectureForFamily('wan', parents) === 'generic' && architectureForFamily(null, parents) === 'generic')
  assert(architectureForFamily('loop', (family) => (family === 'loop' ? 'loop2' : 'loop')) === 'generic', 'a cycle ends')
})
