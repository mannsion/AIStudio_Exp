import { memo } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { cn } from '~/lib/utils'

const REPLY = [
  'break-words leading-relaxed [&>*+*]:mt-2',
  '[&_strong]:font-semibold [&_em]:italic [&_h1]:font-semibold [&_h2]:font-semibold [&_h3]:font-semibold',
  '[&_ul]:list-disc [&_ul]:space-y-0.5 [&_ul]:pl-5 [&_ol]:list-decimal [&_ol]:space-y-0.5 [&_ol]:pl-5 [&_li>p]:inline',
  '[&_blockquote]:border-l-2 [&_blockquote]:border-primary/50 [&_blockquote]:pl-2.5 [&_blockquote]:text-muted-foreground',
  '[&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:font-mono [&_code]:text-[0.92em]',
  '[&_pre]:overflow-x-auto [&_pre]:rounded [&_pre]:bg-muted [&_pre]:p-2 [&_pre_code]:bg-transparent [&_pre_code]:p-0',
  '[&_table]:block [&_table]:max-w-full [&_table]:overflow-x-auto [&_table]:border-collapse [&_table]:text-small',
  '[&_th]:border [&_th]:border-border [&_th]:bg-muted/50 [&_th]:px-1.5 [&_th]:py-0.5 [&_th]:text-left [&_th]:font-medium',
  '[&_td]:border [&_td]:border-border [&_td]:px-1.5 [&_td]:py-0.5 [&_td]:align-top [&_a]:text-primary [&_a]:underline',
].join(' ')

/**
 * An agent's reply as Markdown (GitHub flavor: bold, lists, code, tables), raw HTML skipped and pictures shown as their
 * description only. Models write Markdown; shown as plain text it reads as `**` and `| a | b |` noise.
 */
export const ReplyText = memo(function ReplyText({ text, className }: { text: string; className?: string }) {
  return <div className={cn(REPLY, className)}>
    <Markdown remarkPlugins={[remarkGfm]} skipHtml components={{
      a: ({ children, href, title }) => <a href={href} title={title} target="_blank" rel="noopener noreferrer">{children}</a>,
      img: ({ alt }) => <span className="text-muted-foreground">[{alt || 'image'}]</span>,
    }}>{text}</Markdown>
  </div>
})
