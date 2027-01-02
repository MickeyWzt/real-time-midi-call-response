import handler from "vinext/server/fetch-handler";
import { runWithConnectorBinding } from "../lib/connector-context";
import type { ConnectorBinding } from "../lib/connector-contract.mjs";

const worker = {
  async scheduled(_controller: ScheduledController, env: Cloudflare.Env) {
    if (env.MD_AUTH === 'global' && env.DB) {
      const {prune} = await import('../lib/auth');
      await prune(env.DB);
      const {clearOldMetrics} = await import('../lib/analytics');
      await clearOldMetrics(env.DB);
    }
  },
  async fetch(request: Request, env: Cloudflare.Env, ctx: ExecutionContext<{ CONNECTORS?: ConnectorBinding }>) {
    let binding = ctx.props?.CONNECTORS;
    // Local preview emulates the same request-scoped capability. This branch and
    // the auxiliary service binding are absent from production builds.
    if (import.meta.env.DEV && !binding && env.CONNECTORS) {
      const preview = env.CONNECTORS;
      const expiresAt = Date.now() + 60_000;
      binding = {
        async getContext() {
          if (Date.now() >= expiresAt) return { status: "request_context_expired" };
          return preview.getContext?.() ?? { status: "binding_unavailable" };
        },
        async invoke(connectorId, actionName, args) {
          if (Date.now() >= expiresAt) {
            return { status: "request_context_expired", message: "This request has expired. Please try again." };
          }
          return preview.invoke(connectorId, actionName, args);
        },
      };
    }
    const response=await runWithConnectorBinding(binding, () => handler.fetch(request, env, ctx));
    const url=new URL(request.url);
    if(env.MD_AUTH==='global' && env.DB && url.origin===env.MD_ORIGIN &&
      request.method==='GET' && ['/', '/studio','/studio/'].includes(url.pathname) &&
      response.status===200 && response.headers.get('content-type')?.includes('text/html') &&
      !request.headers.has('rsc') && !request.headers.has('next-router-prefetch') &&
      !/prefetch/i.test([request.headers.get('purpose'),request.headers.get('sec-purpose')].join(' '))){
      const db=env.DB;
      ctx.waitUntil(import('../lib/analytics').then(({recordView})=>recordView(db,request)).catch(()=>{}));
    }
    return response;
  },
};

export default worker;
