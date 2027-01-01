import { scriptsJobs } from './jobs'
import { createScriptsService, defaultScriptsDeps, type ScriptsService } from './service'
import { scriptsStore } from './store'

/** The one service on the real store and jobs (the page's server functions and the agent's tools share it); it keeps no state of its own. */
export const scriptsService: ScriptsService = createScriptsService(defaultScriptsDeps(scriptsStore, scriptsJobs))
