import { test } from 'bun:test'
import { deepStrictEqual, equal, ok, throws } from 'node:assert/strict'
import type { PromptStyle } from '../../src/lib/engines/types.ts'
import { NEGATION, bodyOf, designWords, type Body } from '../../src/plugins/characters/domain/words.ts'

const STYLES: PromptStyle[] = ['prose', 'phrases', 'tags']
const BODIES: Body[] = ['bare', 'underwear']
const brief = (body: Body, description = 'A woman with silver hair and pale skin', style = 'anime') => ({ description, style, body })

test('bare only where the workspace allows adult content, else plain underwear', () => {
  equal(bodyOf(true), 'bare')
  equal(bodyOf(false), 'underwear')
  for (const style of STYLES) {
    const bare = designWords(brief(bodyOf(true)), { style, negative: true })
    const dressed = designWords(brief(bodyOf(false)), { style, negative: true })
    ok(/naked|nude/i.test(bare.prompt), `${style} bare: ${bare.prompt}`)
    ok(!/underwear/i.test(bare.prompt), `${style} bare names underwear`)
    ok(/underwear/i.test(dressed.prompt), `${style} underwear: ${dressed.prompt}`)
    ok(!/naked|nude/i.test(dressed.prompt), `${style} underwear is bare`)
    ok(/nude/.test(dressed.negative ?? ''), `${style}: the dressed negative leaves nudity out`)
    ok(/underwear/.test(bare.negative ?? ''), `${style}: the bare negative leaves underwear out`)
  }
})

test('an engine without a negative prompt gets no words of negation and no negative', () => {
  for (const style of STYLES) for (const body of BODIES) {
    const words = designWords(brief(body), { style, negative: false })
    equal(words.negative, null)
    ok(!NEGATION.test(words.prompt), `${style} ${body}: ${words.prompt.match(NEGATION)?.[0]} in ${words.prompt}`)
    // the man's and the bald description too
    for (const description of ['A broad-shouldered man with a beard', 'A bald muscular alien woman']) {
      const other = designWords(brief(body, description), { style, negative: false })
      ok(!NEGATION.test(other.prompt), `${style} ${body} ${description}: ${other.prompt.match(NEGATION)?.[0]}`)
    }
  }
  const withNegative = designWords(brief('underwear'), { style: 'prose', negative: true })
  ok(withNegative.negative && /child/.test(withNegative.negative), 'the negative leaves children out')
})

test('the T pose, the hands, the feet, the face, the hair, the framing and the background are said in every style', () => {
  const prose = designWords(brief('underwear'), { style: 'prose', negative: false }).prompt
  for (const part of ['T-pose, arms stretched straight out to the sides at shoulder height', 'spread apart with a clear gap between each finger', 'the feet shoulder-width apart', 'Relaxed neutral expression', 'Completely bald for this picture', 'long telephoto lens', 'front view', 'Plain white background', 'Barefoot']) {
    ok(prose.includes(part), `prose lacks "${part}"`)
  }
  const phrases = designWords(brief('underwear'), { style: 'phrases', negative: false }).prompt
  for (const part of ['standing in a T-pose', 'arms straight out to the sides at shoulder height', 'all fingers spread apart', 'feet shoulder-width apart', 'relaxed neutral expression', 'long telephoto lens', 'plain white background', 'barefoot']) {
    ok(phrases.includes(part), `phrases lack "${part}"`)
  }
  const tags = designWords(brief('underwear'), { style: 'tags', negative: false }).prompt
  for (const part of ['t-pose', 'arms outstretched', 'spread fingers', 'legs apart', 'barefoot', 'front view', 'white background', 'bald', 'bare scalp']) ok(tags.includes(part), `tags lack "${part}"`)
  ok(!tags.includes('. '), 'tags are comma-joined')
  ok(designWords(brief('underwear', 'A bald man'), { style: 'prose', negative: false }).prompt.includes('Completely bald'))
})

test('the description and the style words lead; the default build is said only when no build is asked', () => {
  const plain = designWords(brief('underwear'), { style: 'prose', negative: false }).prompt
  // the hair is the hair picture's alone: the body picture is bald and says nothing of it
  ok(plain.startsWith('A woman with pale skin.'), plain)
  ok(plain.includes('Completely bald for this picture') && !plain.includes('silver'), plain)
  ok(plain.includes('anime.'))
  ok(plain.includes('hourglass'))
  const asked = designWords(brief('underwear', 'A stocky woman with short arms'), { style: 'prose', negative: false }).prompt
  ok(!asked.includes('hourglass'))
  ok(designWords(brief('underwear', 'A man'), { style: 'prose', negative: false }).prompt.includes('trunks'))
})

test('the portrait names the body picture as each engine reads it and says the close-up in positive words', async () => {
  const { editWordsOf, portraitWords } = await import('../../src/plugins/characters/domain/words.ts')
  const h3 = portraitWords(editWordsOf('minimax-h3-image', 'prose'))
  ok(h3.startsWith('A head-and-shoulders close-up portrait of the same character as in <Picture 1>'), h3)
  const qwen = portraitWords(editWordsOf('qwen-image', 'prose'))
  ok(qwen.startsWith('Make a head-and-shoulders close-up portrait of the same character as in image 1.'), qwen)
  ok(portraitWords(editWordsOf('flux3-klein', 'prose')).includes('<ref_image_0>'))
  ok(portraitWords(editWordsOf('fibo2', 'prose')).includes('<image_1>'))
  for (const words of [h3, qwen, portraitWords(editWordsOf('qwen-image', 'phrases'))]) {
    for (const part of ['same face', 'completely bald', 'same skin', 'centred', '60%', 'eye level', 'eyes open looking at the camera', 'Bare shoulders', 'lain background']) {
      ok(words.toLowerCase().includes(part.toLowerCase()), `portrait lacks "${part}": ${words}`)
    }
    ok(!NEGATION.test(words), `negation in ${words}`)
  }
  ok(!portraitWords(editWordsOf('qwen-image', 'tags')).includes('. '), 'tag style is comma-joined')
})

test('the build the brief states goes to the skeleton as a hint; words that say both or neither give none', async () => {
  const { sexHint } = await import('../../src/plugins/characters/domain/words.ts')
  equal(sexHint('A wiry green-skinned goblin man, bald, with long pointed ears'), 'male')
  equal(sexHint('A slim anime woman in her twenties'), 'female')
  equal(sexHint('A tall slender alien with pale blue skin'), null)
  equal(sexHint('A woman and a man'), null)
})

const MARA = 'A realistic athletic woman in her thirties with shoulder-length wavy auburn hair, light freckled skin, green eyes, a straight nose and a strong jaw'
const GRAK = 'A wiry green-skinned goblin man, bald, with long pointed ears, a big hooked nose, a wide mouth, sharp cheekbones, a small pot belly, long arms and big hands and feet'

test('the brief\'s own body is said again last; a big nose or large eyes ask for no build', async () => {
  const { bodyTraits } = await import('../../src/plugins/characters/domain/words.ts')
  deepStrictEqual(bodyTraits(GRAK), { builds: ['wiry'], parts: ['a small pot belly', 'long arms and big hands and feet'] })
  deepStrictEqual(bodyTraits('A slim anime woman in her twenties with a short dark bob, pale skin, a round face and large eyes'), { builds: ['slim'], parts: [] })
  deepStrictEqual(bodyTraits('A woman with large eyes and a big smile'), { builds: [], parts: [] })
  const grak = designWords(brief('bare', GRAK, 'stylised fantasy creature, 3D render'), { style: 'prose', negative: false }).prompt
  ok(grak.endsWith('The body, exactly as described: wiry, a small pot belly, long arms and big hands and feet.'), grak.slice(-160))
  ok(!grak.includes('A soft smooth body'), 'a wiry body is not softened')
  for (const style of ['phrases', 'tags'] as const) {
    const words = designWords(brief('bare', GRAK), { style, negative: false }).prompt
    ok(words.includes('a small pot belly') && words.includes('long arms and big hands and feet'), `${style}: ${words}`)
  }
  // a face word asks for no build: the default build is said
  ok(designWords(brief('underwear', 'A woman with large eyes and a big smile'), { style: 'prose', negative: false }).prompt.includes('hourglass'))
})

test('the arms are said full length and the frame holds the whole span; short arms leave the negative when the brief says its arms', () => {
  const prose = designWords(brief('underwear'), { style: 'prose', negative: true })
  ok(prose.prompt.includes('the span from fingertip to fingertip is at least as wide as the figure is tall'))
  ok(prose.prompt.includes('from fingertip to fingertip, the whole figure inside the frame'))
  ok(prose.negative!.includes('short arms'))
  ok(!designWords(brief('underwear', 'A stocky woman with short arms'), { style: 'prose', negative: true }).negative!.includes('short arms'))
})

test('the body picture ties the hair back in its colour and leaves its style out; a close cut is kept as it is', async () => {
  const { bodyDescription, hairOf } = await import('../../src/plugins/characters/domain/words.ts')
  deepStrictEqual(hairOf(MARA), { bald: false, words: 'shoulder-length wavy auburn hair', colour: 'auburn', close: false })
  deepStrictEqual(hairOf('A slim anime woman in her twenties with a short dark bob, pale skin'), { bald: false, words: 'a short dark bob', colour: 'dark', close: false })
  deepStrictEqual(hairOf('A man with long red hair and green eyes'), { bald: false, words: 'long red hair', colour: 'red', close: false })
  equal(hairOf(GRAK).bald, true)
  equal(hairOf('A man with a black buzz cut').close, true)
  equal(bodyDescription(MARA), 'A realistic athletic woman in her thirties with light freckled skin, green eyes, a straight nose and a strong jaw')
  equal(bodyDescription('A man with long red hair and green eyes'), 'A man with green eyes')
  equal(bodyDescription(GRAK), GRAK)
  equal(bodyDescription('A man with a black buzz cut'), 'A man')
  // the body picture is bald for every character: no word of the brief's hair reaches it, and the bald head is said in positive words
  for (const style of STYLES) {
    for (const description of [MARA, 'A man with a black buzz cut', 'A tall woman', GRAK]) {
      const words = designWords(brief('bare', description), { style, negative: false }).prompt
      ok(!/shoulder-length|wavy|auburn|buzz cut|pulled tight|knot/.test(words), `${style}: the brief's hair is left out of the body picture: ${words}`)
      ok(/bald/i.test(words) && /bare scalp/.test(words), `${style}: bald, said outright: ${words}`)
    }
  }
  ok(designWords(brief('bare', MARA), { style: 'prose', negative: false }).prompt.includes('Completely bald for this picture: a smooth clean bare scalp'))
  const negative = designWords(brief('bare', MARA), { style: 'prose', negative: true }).negative!
  for (const part of ['hair', 'hairstyle', 'wig']) ok(negative.split(', ').includes(part), `the negative words lack "${part}"`)
})

test('only the hair picture draws the hair the brief describes, the face clear of it; the portrait is bald', async () => {
  const { editWordsOf, hairOf, portraitWords } = await import('../../src/plugins/characters/domain/words.ts')
  const h3 = portraitWords(editWordsOf('minimax-h3-image', 'prose'), hairOf(MARA), [], '', 'hair')
  ok(h3.includes('The character has shoulder-length wavy auburn hair, styled exactly as described, the forehead, both eyes and both cheeks clear of hair.'), h3)
  ok(!/bald/i.test(h3), 'the hair picture is not bald')
  const qwen = portraitWords(editWordsOf('qwen-image', 'prose'), hairOf(MARA), [], '', 'hair')
  ok(qwen.includes('Give the character shoulder-length wavy auburn hair'), qwen)
  ok(portraitWords(editWordsOf('qwen-image', 'phrases'), hairOf(MARA), [], '', 'hair').includes('shoulder-length wavy auburn hair'))
  ok(portraitWords(editWordsOf('qwen-image', 'prose'), hairOf('A woman with red hair and bangs'), [], '', 'hair').includes('both eyes and both cheeks clear of hair') )
  ok(!portraitWords(editWordsOf('qwen-image', 'prose'), hairOf('A woman with red hair and bangs'), [], '', 'hair').includes('the forehead, both eyes'))
  // a close cut is the hair model's too: its hair picture shows it whole, with no talk of falling over the shoulders
  const buzz = portraitWords(editWordsOf('qwen-image', 'prose'), hairOf('A man with a black buzz cut'), [], '', 'hair')
  ok(buzz.includes('Give the character a black buzz cut') && buzz.includes('its hairline are inside the picture') && !buzz.includes('falls freely'), buzz)
  // the portrait (the face's close-up) is bald whatever the brief's hair, and so is a hair picture asked of a brief with no hair
  for (const description of [MARA, GRAK, 'A man with a black buzz cut', 'A tall woman']) {
    const portrait = portraitWords(editWordsOf('qwen-image', 'prose'), hairOf(description))
    ok(portrait.includes('the same bald head') && portrait.includes('Keep the head completely bald'), description)
    ok(!/auburn|wavy|buzz cut/.test(portrait), `the brief's hair is left out of the portrait: ${portrait}`)
  }
  ok(portraitWords(editWordsOf('qwen-image', 'prose'), hairOf('A tall woman'), [], '', 'hair').includes('Keep the head completely bald'))
  for (const words of [h3, qwen, buzz, portraitWords(editWordsOf('qwen-image', 'prose'), hairOf(MARA)), portraitWords(editWordsOf('minimax-h3-image', 'prose')), portraitWords(editWordsOf('qwen-image', 'phrases'))]) ok(!NEGATION.test(words), `negation in ${words}`)
})

test('the portrait says the brief\'s head again: the body picture\'s face is too small to read it from', async () => {
  const { editWordsOf, hairOf, headTraits, portraitWords } = await import('../../src/plugins/characters/domain/words.ts')
  const BRAKK = 'A huge muscular orc man with grey-green skin, a bald head, a heavy brow, small deep-set yellow eyes, a broad flat nose, two short tusks rising from the lower jaw, a thick neck, broad shoulders, thick arms and legs'
  deepStrictEqual(headTraits(BRAKK), ['grey-green skin', 'a bald head', 'a heavy brow', 'small deep-set yellow eyes', 'a broad flat nose', 'two short tusks rising from the lower jaw', 'a thick neck'])
  deepStrictEqual(headTraits(MARA), ['light freckled skin', 'green eyes', 'a straight nose', 'a strong jaw'])
  deepStrictEqual(headTraits('A woman with long red hair and green eyes'), ['green eyes'])
  deepStrictEqual(headTraits(GRAK), ['long pointed ears', 'a big hooked nose', 'a wide mouth', 'sharp cheekbones'])
  deepStrictEqual(headTraits('A tall man'), [])
  const caption = portraitWords(editWordsOf('minimax-h3-image', 'prose'), hairOf(BRAKK), headTraits(BRAKK))
  ok(caption.includes('The character has grey-green skin, a bald head, a heavy brow, small deep-set yellow eyes, a broad flat nose, two short tusks rising from the lower jaw, a thick neck.'), caption)
  const instruction = portraitWords(editWordsOf('qwen-image', 'prose'), hairOf(BRAKK), headTraits(BRAKK))
  ok(instruction.includes('Draw the head exactly as described: grey-green skin, a bald head'), instruction)
  ok(portraitWords(editWordsOf('qwen-image', 'phrases'), hairOf(BRAKK), headTraits(BRAKK)).includes('same face, grey-green skin, a bald head'))
  // with no traits the words are as before
  equal(portraitWords(editWordsOf('qwen-image', 'prose'), hairOf('A tall man'), headTraits('A tall man')), portraitWords(editWordsOf('qwen-image', 'prose'), hairOf('A tall man')))
})

const SECOND = 'Adult woman, early twenties, Body, tall 170 cm, hourglass figure, full breasts, narrow waist, wider hips, long legs, bare body, Face, soft oval face, large bright expressive eyes, small straight nose, full lips, Skin, smooth, clear, healthy glow, Hair, long thick luxurious hair past the shoulders in soft waves with face-framing layers'

test('a brief written as labelled sections reads as one list: no label is a trait, a part\'s items join the part', async () => {
  const { bodyDescription, bodyTraits, hairOf, headTraits } = await import('../../src/plugins/characters/domain/words.ts')
  deepStrictEqual(bodyTraits(SECOND).parts, ['hourglass figure', 'full breasts', 'narrow waist', 'wider hips', 'long legs', 'bare body'])
  deepStrictEqual(headTraits(SECOND), ['soft oval face', 'large bright expressive eyes', 'small straight nose', 'full lips', 'smooth clear skin with healthy glow'])
  equal(hairOf(SECOND).words, 'long thick luxurious hair past the shoulders in soft waves with face-framing layers')
  equal(bodyDescription(SECOND), 'Adult woman, early twenties, tall 170 cm, hourglass figure, full breasts, narrow waist, wider hips, long legs, bare body, soft oval face, large bright expressive eyes, small straight nose, full lips, smooth clear skin with healthy glow')
  for (const style of STYLES) {
    const words = designWords(brief('bare', SECOND, 'hi-res CGI anime style'), { style, negative: false }).prompt
    for (const label of ['Body,', 'Face,', 'Skin,', 'Hair,', 'with early', 'with Adult']) ok(!words.includes(label), `${style}: "${label}" in ${words}`)
    ok(words.includes('smooth clear skin with healthy glow') && words.includes('hi-res CGI anime style'), `${style}: ${words}`)
  }
})

test('a brief written as sentences or a bulleted list reads as a woman and her traits', async () => {
  const { bodyDescription, descriptionParts, hairOf } = await import('../../src/plugins/characters/domain/words.ts')
  const prose = 'A tall, slender elf woman with pointed ears. She has long silver hair and pale skin. She is in her twenties. Her outfit is a green cloak.'
  const parts = descriptionParts(prose)
  equal(parts.lead, 'A tall, slender elf woman')
  deepStrictEqual(parts.rest, ['pointed ears', 'long silver hair and pale skin', 'in her twenties', 'Her outfit is a green cloak'])
  equal(hairOf('Body: tall. Hair: long, black. Eyes: green.').words, 'long black hair')
  // a lead of adjectives alone runs on to the noun
  equal(descriptionParts('A tall, slender woman, red hair, green eyes').lead, 'A tall, slender woman')
  equal(bodyDescription('A tall, slender woman, red hair, green eyes'), 'A tall, slender woman, green eyes')
  // a lead with the age said after it, never "with about 20 years old"
  equal(bodyDescription('An anime woman, 24 years old, red hair, green eyes, narrow waist'), 'An anime woman, 24 years old, green eyes, narrow waist')
})

test('the portrait says the look again and keeps the whole bald head in the frame', async () => {
  const { editWordsOf, hairOf, headTraits, portraitWords } = await import('../../src/plugins/characters/domain/words.ts')
  const SUKKI = 'Adult woman, early twenties, hourglass figure, soft oval face, large bright expressive eyes, long thick luxurious hair past the shoulders in soft waves'
  const words = portraitWords(editWordsOf('qwen-image', 'prose'), hairOf(SUKKI), headTraits(SUKKI), 'hi-res CGI anime style, polished 3D render look')
  ok(words.includes('The portrait is drawn in the same art style and with the same rendering as image 1: hi-res CGI anime style, polished 3D render look.'), words)
  ok(words.includes('the whole head and the top of the shoulders in the frame') && words.includes('Keep the head completely bald') && !words.includes('luxurious hair'), words)
  const plain = portraitWords(editWordsOf('qwen-image', 'prose'), hairOf('A tall man'), [], '')
  ok(plain.includes('in the same art style and with the same rendering as image 1.'), plain)
  ok(portraitWords(editWordsOf('qwen-image', 'phrases'), hairOf(SUKKI), [], 'anime').includes('same art style and rendering as image 1, anime'))
})


test('the hair picture wears the brief\'s hair down and whole; the portrait is bald', async () => {
  const { editWordsOf, hairOf, portraitWords } = await import('../../src/plugins/characters/domain/words.ts')
  const LONG = 'A woman with long thick hair past the shoulders in soft waves, green eyes'
  const edit = editWordsOf('qwen-image', 'prose')
  // the portrait as the design stage asks for it: bald as the body picture is, framed on the face
  const portrait = portraitWords(edit, undefined, [], 'anime')
  ok(portrait.includes('the same face, the same bald head and the same skin'))
  ok(portrait.includes('fills about 60% of the picture\'s height'))
  ok(!portrait.includes('long thick hair'))
  // the hair picture: the brief's hair, the head and shoulders in the frame, nothing about a tight frame
  const hair = portraitWords(edit, hairOf(LONG), [], 'anime', 'hair')
  ok(hair.includes('long thick hair past the shoulders in soft waves'))
  ok(hair.includes('The head, the shoulders and the top of the chest are in the frame'))
  ok(hair.includes('The hair is shown whole'))
  ok(!hair.includes('framed tightly') && !hair.includes('60%'))
  ok(hair.startsWith('Make a head-and-shoulders portrait of the same character as in image 1.'))
  // the other prompt styles and the caption form say the same
  const phrases = portraitWords(editWordsOf('qwen-image', 'phrases'), hairOf(LONG), [], '', 'hair')
  ok(phrases.includes('the whole hairstyle inside the picture') && !phrases.includes('framed tightly'))
  const caption = portraitWords(editWordsOf('minimax-h3-image', 'prose'), hairOf(LONG), [], '', 'hair')
  ok(caption.startsWith('A head-and-shoulders portrait of the same character'))
  // the face frame is the default and unchanged
  equal(portraitWords(edit, hairOf(LONG), [], 'anime'), portraitWords(edit, hairOf(LONG), [], 'anime', 'face'))
})

test('only the user\'s own words stop work: asksToStop', async () => {
  const { asksToStop } = await import('../../src/plugins/characters/domain/words.ts')
  for (const text of ['stop the sculpt', 'Cancel it.', 'please halt everything']) if (!asksToStop(text)) throw new Error(`should ask to stop: ${text}`)
  for (const text of ['Make a new character named Hana and follow the work', 'do not stop until the rig is done', 'never cancel a run']) if (asksToStop(text)) throw new Error(`should not ask to stop: ${text}`)
})
