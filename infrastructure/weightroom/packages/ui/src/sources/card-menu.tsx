import { Copy, Download, ExternalLink, FolderOpen, SquareArrowOutUpRight } from 'lucide-react'
import type { MouseEvent, ReactNode } from 'react'
import { useDownload, useSourceModel } from '../../../react/mod.ts'
import type { ModelStatus } from '../../../core/src/status.ts'
import type { SourceId } from '../../../core/src/types.ts'
import { openRouteInNewTab, urlOfRoute, useOpenTabHandler } from '../lib/open-tab.ts'
import { ContextMenu } from '../primitives/context-menu.tsx'
import { DropdownMenuItem } from '../primitives/dropdown-menu.tsx'
import { refFor } from './shared.tsx'

const EXTERNAL: Record<SourceId, { label: string; url: (id: string) => string }> = {
  civitai: { label: 'Civitai', url: (id) => `https://civitai.com/models/${id}` },
  hf: { label: 'Hugging Face', url: (id) => `https://huggingface.co/${id}` },
  modelscope: { label: 'ModelScope', url: (id) => `https://modelscope.cn/models/${id}` },
}

/** The hash route of a model's page, for a tab of its own (`standalone`: nothing to go back to). */
function modelRoute(source: SourceId, id: string, standalone: boolean): string {
  return `/browse/${[source, ...id.split('/')].map(encodeURIComponent).join('/')}${standalone ? '?standalone=1' : ''}`
}

export type ModelCardMenuProps = {
  source: SourceId
  id: string
  name: string
  /** the version the card stands for; else the source's newest */
  versionId?: string
  versionName?: string
  status?: ModelStatus
  onOpen: () => void
  children: ReactNode
}

function MenuItems({ source, id, name, versionId, versionName, status, onOpen }: Omit<ModelCardMenuProps, 'children'>) {
  const download = useDownload()
  const hostTabs = useOpenTabHandler()
  // the newest version is looked up only when the menu is open (this mounts with it) and the card does not know it
  const detail = useSourceModel(source, versionId ? undefined : id)
  const version = versionId ?? detail.data?.versions[0]?.id
  const installed = status?.state === 'installed'
  const external = EXTERNAL[source]
  const openTab = (route: string, title: string) => hostTabs ? hostTabs.openTab(route, title) : openRouteInNewTab(route, title)
  const linkFor = (route: string) => hostTabs?.linkForRoute ? hostTabs.linkForRoute(route) : urlOfRoute(route)
  return (
    <>
      <DropdownMenuItem onSelect={onOpen}><FolderOpen />Open</DropdownMenuItem>
      <DropdownMenuItem onSelect={() => openTab(modelRoute(source, id, true), name)}><SquareArrowOutUpRight />Open in new tab</DropdownMenuItem>
      <DropdownMenuItem
        disabled={installed || !version}
        onSelect={() => version && download.mutate({ ref: refFor(source, id, version), title: [name, versionName].filter(Boolean).join(' · ') })}
      >
        <Download />{installed ? 'Installed' : 'Download'}
      </DropdownMenuItem>
      <DropdownMenuItem onSelect={() => void navigator.clipboard?.writeText(linkFor(modelRoute(source, id, false)))}><Copy />Copy link</DropdownMenuItem>
      <DropdownMenuItem onSelect={() => window.open(external.url(id), '_blank', 'noopener')}><ExternalLink />Open on {external.label}</DropdownMenuItem>
    </>
  )
}

/**
 * The right-click menu of a Browse card (Open, Open in new tab, Download, Copy link, Open on the
 * source), plus middle-click and Ctrl/Cmd+click to open it in a new tab.
 */
export function ModelCardMenu({ children, ...props }: ModelCardMenuProps) {
  const hostTabs = useOpenTabHandler()
  const inNewTab = () => {
    const route = modelRoute(props.source, props.id, true)
    if (hostTabs) hostTabs.openTab(route, props.name)
    else openRouteInNewTab(route, props.name)
  }
  // capture, so the card's own click (open here) does not also run
  const onClickCapture = (event: MouseEvent) => {
    if (!event.ctrlKey && !event.metaKey) return
    event.preventDefault()
    event.stopPropagation()
    inNewTab()
  }
  return (
    <ContextMenu menu={<MenuItems {...props} />}>
      <div
        className="contents"
        onClickCapture={onClickCapture}
        onMouseDown={(event) => event.button === 1 && event.preventDefault()}
        onAuxClick={(event) => {
          if (event.button !== 1) return
          event.preventDefault()
          inNewTab()
        }}
      >
        {children}
      </div>
    </ContextMenu>
  )
}
