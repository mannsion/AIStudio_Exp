import { test } from 'bun:test'
import { assert } from '@weightroom/core/test-assert'
import { renderToStaticMarkup } from 'react-dom/server'
import { NsfwImage } from '../src/components/nsfw-image.tsx'
import { ContentPolicyProvider } from '../src/lib/content-policy.tsx'

const render = (blurNsfw: boolean, nsfwLevel = 8) => renderToStaticMarkup(
  <ContentPolicyProvider value={{ allowNsfw: !blurNsfw, blurNsfw }}>
    <NsfwImage src="/a.png" alt="A sample" nsfwLevel={nsfwLevel} threshold={4} />
  </ContentPolicyProvider>,
)

test('an NSFW image blurs with a reveal button unless the content policy turns the blur off', () => {
  const blurred = render(true)
  assert(blurred.includes('blur-xl') && blurred.includes('Click to reveal') && !blurred.includes('alt="A sample"'), blurred)
  const shown = render(false)
  assert(!shown.includes('blur-xl') && !shown.includes('Click to reveal') && shown.includes('alt="A sample"'), shown)
  assert(!render(true, 1).includes('blur-xl'), 'below the threshold nothing blurs')
})

test('a model\'s main image is shown whole, and a thumbnail blurs without a reveal button', () => {
  const contained = renderToStaticMarkup(<NsfwImage src="/a.png" alt="A" nsfwLevel={0} threshold={4} fit="contain" imageClassName="max-h-[70vh]" />)
  assert(contained.includes('object-contain') && !contained.includes('object-cover') && contained.includes('max-h-[70vh]'), contained)
  // without a provider the policy is the safe default: NSFW not allowed, so it blurs
  const thumbnail = renderToStaticMarkup(<NsfwImage src="/a.png" alt="" nsfwLevel={8} threshold={4} revealable={false} />)
  assert(thumbnail.includes('blur-xl') && !thumbnail.includes('Click to reveal'), thumbnail)
})
