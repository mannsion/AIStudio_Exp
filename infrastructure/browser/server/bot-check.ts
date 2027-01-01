import { browserPolicy } from './configuration.ts'
/// <reference lib="dom" />
import type { Page, Response as PageResponse } from 'playwright-core'

/**
 * Whether a page is a bot check (Cloudflare challenge, CAPTCHA, DuckDuckGo's anomaly page)
 * instead of content. The service never tries to get past one: `open`/`click`/`type`/`back`
 * answer `bot_check` so the agent uses another source, and `search` moves on to its next engine.
 */
const CHALLENGE_TITLE = /^(just a moment|attention required|access denied|verify you are human|are you a robot)/i
// Long pages that merely embed a CAPTCHA widget (a contact form on a docs site) are content, not a check.
const CONTENT_CHARS = browserPolicy.page.botCheckContentChars

export async function botCheckReason(page: Page, response: PageResponse | null): Promise<string | null> {
  if (response?.headers()['cf-mitigated'] === 'challenge') return 'a Cloudflare challenge'
  // Runs inside the page, so its patterns are written inline (challenge iframes: Cloudflare, hCaptcha, reCAPTCHA, Arkose).
  const signals = await page.evaluate(() => ({
    title: document.title.trim(),
    frame: [...document.querySelectorAll('iframe')].some((frame) => /challenges\.cloudflare\.com|hcaptcha\.com|google\.com\/recaptcha|recaptcha\.net|arkoselabs\.com/.test(frame.getAttribute('src') ?? '')),
    widget: Boolean(document.querySelector('#challenge-form, #cf-challenge-running, .cf-turnstile, .g-recaptcha, .h-captcha, form#captcha-form, .anomaly-modal__modal')),
    textLength: document.body?.innerText.length ?? 0,
  })).catch(() => null)
  if (!signals) return null
  if (CHALLENGE_TITLE.test(signals.title)) return `a bot check ("${signals.title.slice(0, browserPolicy.page.botCheckTitleChars)}")`
  if ((signals.frame || signals.widget) && signals.textLength < CONTENT_CHARS) return 'a CAPTCHA'
  return null
}

