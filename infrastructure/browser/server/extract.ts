/// <reference lib="dom" />

/**
 * Turns the current page's DOM into the plain-text format described on `PageView` in
 * `types.ts`. Evaluated with `page.evaluate(extractPage, maxChars)`: Playwright serializes this
 * function's source and runs it inside the page, so it must be entirely self-contained (no
 * references to anything outside its own body or its one parameter) and written in plain
 * DOM/JS — no imports, no runtime-specific APIs.
 */
export function extractPage(maxChars: number): { title: string; text: string } {
  let refCounter = 0
  const blocks: string[] = []

  function collapseWs(value: string): string {
    return value.replace(/\s+/g, ' ').trim()
  }

  function isHidden(element: Element): boolean {
    if (element.hasAttribute('hidden')) return true
    if (element.getAttribute('aria-hidden') === 'true') return true
    const style = window.getComputedStyle(element)
    return style.display === 'none' || style.visibility === 'hidden'
  }

  function nextRef(element: Element): number {
    refCounter += 1
    element.setAttribute('data-pbx-ref', String(refCounter))
    return refCounter
  }

  function labelFor(element: Element): string {
    const id = (element as HTMLElement).id
    if (id) {
      const escaped = typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(id) : id.replace(/"/g, '\\"')
      const label = document.querySelector(`label[for="${escaped}"]`)
      if (label) return label.textContent || ''
    }
    const ancestorLabel = element.closest('label')
    if (ancestorLabel) return ancestorLabel.textContent || ''
    return ''
  }

  const DROPPED_ALWAYS = new Set(['script', 'style', 'noscript', 'template', 'svg', 'iframe'])
  const DROPPED_CHROME = new Set(['nav', 'header', 'footer', 'aside'])

  // --- inline content: flattens a node's descendants into one line of text, special-casing
  // links and inline code so they come out as `[text][N]` / `` `code` `` within the line.
  function inlineNode(node: Node): string {
    if (node.nodeType === Node.TEXT_NODE) return node.textContent || ''
    if (node.nodeType !== Node.ELEMENT_NODE) return ''
    const element = node as Element
    const tag = element.tagName.toLowerCase()
    if (DROPPED_ALWAYS.has(tag)) return ''
    if (isHidden(element)) return ''
    if (tag === 'br') return '\n'
    if (tag === 'code') return '`' + collapseWs(element.textContent || '') + '`'
    if (tag === 'a' && element.hasAttribute('href')) {
      const ref = nextRef(element)
      const text = collapseWs(element.textContent || '') || element.getAttribute('href') || ''
      return `[${text}][${ref}]`
    }
    let out = ''
    for (const child of Array.from(element.childNodes)) out += inlineNode(child)
    return out
  }

  function textOfInline(element: Element): string {
    let out = ''
    for (const child of Array.from(element.childNodes)) out += inlineNode(child)
    return out
  }

  // --- block content: walks the tree, pushing one entry per block (paragraph, heading, whole
  // list, whole table, code block, form field, ...) onto `blocks`. Blocks are later joined with
  // blank lines; a block itself may contain single newlines (list items, table rows).
  function walkBlock(container: Element, dropChrome: boolean) {
    for (const child of Array.from(container.childNodes)) {
      walkNode(child, dropChrome)
    }
  }

  function walkNode(node: Node, dropChrome: boolean) {
    if (node.nodeType === Node.TEXT_NODE) {
      const text = collapseWs(node.textContent || '')
      if (text) blocks.push(text)
      return
    }
    if (node.nodeType !== Node.ELEMENT_NODE) return
    const element = node as Element
    const tag = element.tagName.toLowerCase()

    if (DROPPED_ALWAYS.has(tag)) return
    if (isHidden(element)) return
    if (dropChrome && DROPPED_CHROME.has(tag)) return

    if (/^h[1-6]$/.test(tag)) {
      const level = Number(tag[1])
      const text = collapseWs(textOfInline(element))
      if (text) blocks.push(`${'#'.repeat(level)} ${text}`)
      return
    }

    if (tag === 'p') {
      const text = collapseWs(textOfInline(element))
      if (text) blocks.push(text)
      return
    }

    if (tag === 'pre') {
      const codeChild = element.querySelector('code')
      const classSource = (codeChild?.className || element.className || '')
      const match = /language-([\w-]+)/.exec(classSource)
      const lang = match ? match[1] : ''
      const raw = (codeChild ?? element).textContent || ''
      blocks.push(['```' + lang, raw.replace(/\n+$/, ''), '```'].join('\n'))
      return
    }

    if (tag === 'ul' || tag === 'ol') {
      const items: string[] = []
      let index = 1
      for (const li of Array.from(element.children)) {
        if (li.tagName.toLowerCase() !== 'li') continue
        const text = collapseWs(textOfInline(li))
        items.push(tag === 'ul' ? `- ${text}` : `${index}. ${text}`)
        index += 1
      }
      if (items.length) blocks.push(items.join('\n'))
      return
    }

    if (tag === 'table') {
      const rows: string[] = []
      for (const row of Array.from(element.querySelectorAll('tr'))) {
        const cells = Array.from(row.children).map((cell) => collapseWs(textOfInline(cell)))
        rows.push(`| ${cells.join(' | ')} |`)
      }
      if (rows.length) blocks.push(rows.join('\n'))
      return
    }

    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      const ref = nextRef(element)
      const label = labelFor(element) || element.getAttribute('placeholder') || element.getAttribute('name') || ''
      blocks.push(`[input ${ref}: ${collapseWs(label)}]`)
      return
    }

    if (tag === 'button' || element.getAttribute('role') === 'button') {
      const ref = nextRef(element)
      const label = collapseWs(element.textContent || '') || element.getAttribute('aria-label') || ''
      blocks.push(`[button ${ref}: ${label}]`)
      return
    }

    if (tag === 'a' && element.hasAttribute('href')) {
      const ref = nextRef(element)
      const text = collapseWs(element.textContent || '') || element.getAttribute('href') || ''
      blocks.push(`[${text}][${ref}]`)
      return
    }

    // Generic container (div, section, form, article, main, ...): recurse into its children.
    walkBlock(element, dropChrome)
  }

  const mainCandidate = document.querySelector('main') || document.querySelector('article') || document.querySelector('[role="main"]')
  const root = mainCandidate || document.body
  walkBlock(root, Boolean(mainCandidate))

  const fullText = blocks.filter((block) => block.length > 0).join('\n\n')
  const text = fullText.length > maxChars ? fullText.slice(0, maxChars) : fullText

  return { title: document.title || '', text }
}
