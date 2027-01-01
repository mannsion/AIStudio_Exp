// `turndown` ships no type declarations (plain JS + @mixmark-io/domino dependency). This is the
// one package that converts HTML (Civitai descriptions) to markdown, so the ambient module lives
// here rather than as a workspace-wide dependency.
declare module 'turndown'
