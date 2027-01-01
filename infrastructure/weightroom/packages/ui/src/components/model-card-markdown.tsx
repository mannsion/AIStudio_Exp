import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { imageWidth, readableMarkdown } from '../lib/markdown.ts'
import { cn } from '../lib/utils.ts'

export type ModelCardMarkdownProps = {
  markdown: string
  /** maps an image URL to what the page loads (the server's thumbnail cache, so remote hosts are never hot-linked); images it can't load are hidden */
  imageUrl?: (url: string) => string
  className?: string
}

/** A README's YAML front matter is metadata the server already reads; the reader only sees the prose. */
const FRONT_MATTER = /^\uFEFF?---\r?\n[\s\S]*?\r?\n(---|\.\.\.)[ \t]*(\r?\n|$)/

/**
 * Renders an HF README or a Civitai description converted to markdown. No raw-HTML plugin is
 * wired in, so embedded HTML is never executed — model cards are untrusted remote content; the
 * common tags are rewritten as markdown first (`readableMarkdown`) and the rest shows as text.
 */
export function ModelCardMarkdown({ markdown, imageUrl, className }: ModelCardMarkdownProps) {
  return (
    <div
      className={cn(
        'max-w-none text-ui leading-relaxed text-foreground',
        '[&_h1]:mt-4 [&_h1]:mb-2 [&_h1]:text-base [&_h1]:font-semibold [&_h1:first-child]:mt-0',
        '[&_h2]:mt-4 [&_h2]:mb-1.5 [&_h2]:text-ui [&_h2]:font-semibold',
        '[&_h3]:mt-3 [&_h3]:mb-1 [&_h3]:text-ui [&_h3]:font-semibold',
        '[&_p]:my-2 [&_ul]:my-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-2 [&_ol]:list-decimal [&_ol]:pl-5',
        '[&_li]:my-0.5 [&_a]:text-primary [&_a]:underline [&_a]:underline-offset-2',
        '[&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-small',
        '[&_pre]:my-2 [&_pre]:overflow-x-auto [&_pre]:rounded-md [&_pre]:bg-muted [&_pre]:p-2.5 [&_pre_code]:bg-transparent [&_pre_code]:p-0',
        '[&_blockquote]:my-2 [&_blockquote]:border-l-2 [&_blockquote]:border-border [&_blockquote]:pl-3 [&_blockquote]:text-muted-foreground',
        '[&_hr]:my-4 [&_hr]:border-border',
        '[&_table]:my-2 [&_table]:w-full [&_table]:border-collapse [&_th]:border [&_th]:border-border [&_th]:bg-muted/60 [&_th]:px-2 [&_th]:py-1 [&_td]:border [&_td]:border-border [&_td]:px-2 [&_td]:py-1',
        // a card's images keep their shape and fit the view: never wider than the text, never taller than 70% of the viewport
        '[&_img]:my-2 [&_img]:h-auto [&_img]:max-h-[70vh] [&_img]:max-w-full [&_img]:rounded-md [&_img]:object-contain',
        className,
      )}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={imageUrl
          ? {
            img: ({ src, alt, title }) =>
              typeof src === 'string' && src
                ? (
                  <img
                    src={imageUrl(src)}
                    alt={alt ?? ''}
                    width={imageWidth(title)}
                    title={imageWidth(title) ? undefined : title}
                    loading="lazy"
                    onError={(event) => { event.currentTarget.style.display = 'none' }}
                  />
                )
                : null,
          }
          : undefined}
      >
        {readableMarkdown(markdown.replace(FRONT_MATTER, ''))}
      </ReactMarkdown>
    </div>
  )
}
