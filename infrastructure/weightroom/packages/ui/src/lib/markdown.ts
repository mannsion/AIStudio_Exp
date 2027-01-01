/**
 * Model cards mix markdown with raw HTML (centred logos, badge rows, `<details>`, link buttons).
 * The card renderer never runs HTML — cards are untrusted remote content — so instead of showing
 * the tags as literal text, the common ones become their markdown equivalents (links, images,
 * headings, emphasis, line breaks, list items) and any other tag is reduced to its text. Code
 * blocks and inline code are left exactly as written.
 */
export function readableMarkdown(markdown: string): string {
  return markdown
    .split(/(```[\s\S]*?```|~~~[\s\S]*?~~~)/)
    .map((part, index) => index % 2 ? part : part.split(/(`[^`\n]*`)/).map((piece, inner) => inner % 2 ? piece : fromHtml(piece)).join(''))
    .join('')
}

/** The pixel width an HTML `<img width>` asked for, carried in the markdown image's title by `readableMarkdown`. */
export function imageWidth(title: string | undefined | null): number | undefined {
  const match = title?.match(/^width=(\d+)$/)
  return match ? Number(match[1]) : undefined
}

function attribute(tag: string, name: string): string | undefined {
  const match = tag.match(new RegExp(`\\s${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s>]+))`, 'i'))
  return match ? (match[1] ?? match[2] ?? match[3]) : undefined
}

function fromHtml(text: string): string {
  return text
    // indented HTML would read as an indented code block once it is markdown
    .replace(/^[ \t]+(?=<[a-zA-Z/!])/gm, '')
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<br\s*\/?>/gi, '  \n')
    .replace(/<img\b[^>]*>/gi, (tag) => {
      const src = attribute(tag, 'src')
      // the width the card asked for travels as the image title (`imageWidth` reads it back)
      const width = attribute(tag, 'width')?.match(/^\d+/)?.[0]
      return src ? `![${(attribute(tag, 'alt') ?? '').replace(/[[\]]/g, '')}](${src.replace(/\s/g, '%20')}${width ? ` "width=${width}"` : ''})` : ''
    })
    .replace(/<a\b[^>]*>([\s\S]*?)<\/a>/gi, (tag, inner: string) => {
      const href = attribute(tag, 'href')
      const content = inner.replace(/\s+/g, ' ').trim()
      return href && content ? `[${content}](${href.replace(/\s/g, '%20')})` : content
    })
    .replace(/<h([1-6])\b[^>]*>([\s\S]*?)<\/h\1>/gi, (_, level: string, inner: string) => `\n\n${'#'.repeat(Number(level))} ${inner.replace(/\s+/g, ' ').trim()}\n\n`)
    .replace(/<li\b[^>]*>/gi, '\n- ')
    .replace(/<\/?(?:b|strong)\s*>/gi, '**')
    .replace(/<\/?(?:i|em)\s*>/gi, '*')
    .replace(/<\/?(?:p|div|center|details|summary|section|table|thead|tbody|tr|ul|ol|blockquote|figure)\b[^>]*>/gi, '\n\n')
    .replace(/<\/?[a-zA-Z][\w-]*(?:\s[^<>]*)?\/?>/g, '')
    .replace(/\n{3,}/g, '\n\n')
}
