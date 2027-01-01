import { useMemo, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Button } from '~/components/ui/button'
import { Input } from '~/components/ui/input'
import { Switch } from '~/components/ui/switch'
import { previewMarkdown, settingTemplateVariables } from './editor-model'
import { useCatalog } from '~/lib/catalog/context'
import { errorMessage } from '~/lib/format'
import { ErrorLine } from '~/components/ui/alert'

type MarkdownNode = { type: string; value?: string; children?: MarkdownNode[] }

/** Placeholder markup becomes code nodes, never HTML or executable expressions. */
function remarkPlaceholders() {
  return (tree: MarkdownNode) => {
    function visit(node: MarkdownNode) {
      if (!node.children) return
      node.children = node.children.flatMap((child) => {
        if (child.type !== 'text' || !child.value) { visit(child); return [child] }
        return child.value.split(/(\{\{\s*[#^/]?\s*[a-z][a-z0-9_]*\s*\}\})/gi).filter(Boolean).map((value) => ({ type: value.startsWith('{{') ? 'inlineCode' : 'text', value }))
      })
    }
    visit(tree)
  }
}

export function MarkdownSettingsPreview({ id, value, onInsert }: { id: string; value: string; onInsert?: (text: string) => void }) {
  const catalog = useCatalog()
  const variables = useMemo(() => settingTemplateVariables(id, catalog), [id, catalog])
  const [samples, setSamples] = useState<Record<string, string>>({})
  const [useSamples, setUseSamples] = useState(false)
  const preview = useMemo(() => {
    try { return { source: previewMarkdown(id, value, samples, useSamples, catalog), error: '' } }
    catch (cause) { return { source: value, error: errorMessage(cause) } }
  }, [id, value, samples, useSamples, catalog])
  return <div className="h-full overflow-auto" aria-label="Markdown preview">
    {variables.length ? <details className="border-b border-border bg-muted/20 px-4 py-3">
      <summary className="cursor-pointer text-small font-medium">Template variables <span className="font-normal text-muted-foreground">· {variables.length}</span></summary>
      <div className="mt-3 flex items-center gap-2"><Switch id={`samples-${id}`} checked={useSamples} onCheckedChange={setUseSamples} /><label htmlFor={`samples-${id}`} className="text-small">Render with sample values</label></div>
      <p className="mt-2 text-small text-muted-foreground">Samples are preview-only. Empty values are unset; conditional sections follow the agent template rules.</p>
      <div className="mt-3 space-y-3">
        {variables.map(({ name, description, sections }) => <div key={name} className="space-y-1">
          <div className="flex items-center gap-2"><label htmlFor={`sample-${id}-${name}`} className="font-mono text-small text-primary">{`{{${name}}}`}</label>{onInsert ? <Button size="xs" variant="ghost" onClick={() => onInsert(`{{${name}}}`)}>Insert</Button> : null}</div>
          <p className="text-small text-muted-foreground">{description}</p>
          <Input id={`sample-${id}-${name}`} placeholder="Empty / unset" value={samples[name] ?? ''} onChange={(event) => setSamples((previous) => ({ ...previous, [name]: event.target.value }))} aria-description={`Used in ${sections.join(', ')}`} />
        </div>)}
      </div>
    </details> : null}
    <ErrorLine variant="banner" message={preview.error} className="m-2" />
    <article className="space-y-3 break-words p-5 text-ui leading-relaxed text-foreground [&_h1]:font-serif [&_h1]:text-heading [&_h1]:font-semibold [&_h2]:mt-5 [&_h2]:border-b [&_h2]:border-border [&_h2]:pb-1 [&_h2]:text-base [&_h2]:font-semibold [&_h3]:font-semibold [&_ul]:list-disc [&_ul]:space-y-1 [&_ul]:pl-6 [&_ol]:list-decimal [&_ol]:pl-6 [&_li>p]:inline [&_blockquote]:border-l-2 [&_blockquote]:border-primary [&_blockquote]:pl-3 [&_blockquote]:text-muted-foreground [&_pre]:overflow-auto [&_pre]:rounded [&_pre]:bg-muted [&_pre]:p-3 [&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:font-mono [&_code]:text-small [&_table]:w-full [&_th]:border [&_th]:border-border [&_th]:p-2 [&_td]:border [&_td]:border-border [&_td]:p-2 [&_a]:text-primary [&_a]:underline">
      <Markdown remarkPlugins={[remarkGfm, remarkPlaceholders]} skipHtml components={{
        a: ({ children, href, title }) => <a href={href} title={title} target="_blank" rel="noopener noreferrer">{children}</a>,
        img: ({ alt }) => <span className="rounded border border-border px-2 py-1 text-small text-muted-foreground">Image: {alt || 'No description'}</span>,
      }}>{preview.source}</Markdown>
    </article>
  </div>
}
