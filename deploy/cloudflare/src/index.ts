// Worker for demo.rushtontechnica.com: every request goes to one shared container running the
// handwriting demo (Gradio on port 8080). Adapted from cloudflare/templates containers-template.
//
// While the container is waking up (first visit, or after it slept), page loads get a small
// "warming up" page that refreshes itself, instead of an error or a hanging request.
import { DurableObject } from "cloudflare:workers";

interface Env {
	DEMO: DurableObjectNamespace<DemoContainer>;
	PUBLIC_URL: string;
	CF_VERSION_METADATA: { id: string; tag: string; timestamp: string };
}

const PORT = 8080;
const INSTANCE = "standard-4"; // 4 vCPU / 12 GiB: about 10 s per analysis with the deep model
const INACTIVITY_TIMEOUT_MS = 15 * 60 * 1000; // sleep after 15 idle minutes (no charge while asleep)
const READY_ATTEMPTS = 900; // x 400 ms = up to 6 minutes for a cold start
const READY_INTERVAL_MS = 400;

export class DemoContainer extends DurableObject<Env> {
	private starting: Promise<void> | undefined;
	private monitoring: Promise<void> | undefined;
	private ready = false;

	constructor(ctx: DurableObjectState, env: Env) {
		super(ctx, env);
		const container = ctx.container;
		if (container?.running) {
			// Restore the timeout and exit monitoring after a Durable Object restart.
			void ctx.blockConcurrencyWhile(() => container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS));
			this.observeExit();
		}
	}

	async fetch(request: Request): Promise<Response> {
		if (!this.ready) {
			this.starting ??= this.startAndWaitForPort().finally(() => {
				this.starting = undefined;
			});
			const isPageLoad =
				request.method === "GET" && (request.headers.get("accept") ?? "").includes("text/html");
			if (isPageLoad) {
				this.ctx.waitUntil(this.starting.catch(() => {}));
				// a running container from before a Durable Object restart may already be ready
				if (!(await this.probe())) return warmingUp();
				this.ready = true;
			} else {
				await this.starting;
			}
		}

		const url = new URL(request.url);
		const forwarded = new Request(`http://container${url.pathname}${url.search}`, request);
		forwarded.headers.delete("host");
		forwarded.headers.set("x-forwarded-host", url.host);
		forwarded.headers.set("x-forwarded-proto", "https");
		return this.ctx.container!.getTcpPort(PORT).fetch(forwarded);
	}

	private async probe(): Promise<boolean> {
		const container = this.ctx.container!;
		if (!container.running) return false;
		try {
			const r = await container.getTcpPort(PORT).fetch("http://container/", {
				signal: AbortSignal.timeout(1500),
			});
			await r.body?.cancel();
			return r.ok;
		} catch {
			return false;
		}
	}

	private async startAndWaitForPort(): Promise<void> {
		const container = this.ctx.container!;
		if (!container.running) {
			container.start({
				image: container.images.base,
				instance: INSTANCE,
				enableInternet: false,
				env: { GRADIO_ROOT_PATH: this.env.PUBLIC_URL },
			});
		}
		this.observeExit();
		await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

		// running means startup was requested, not that the server is ready. The demo loads its
		// models and analyzes the sample before it starts listening, so "/" answering means ready.
		for (let attempt = 0; attempt < READY_ATTEMPTS; attempt++) {
			if (await this.probe()) {
				this.ready = true;
				return;
			}
			await scheduler.wait(READY_INTERVAL_MS);
		}
		throw new Error(`Container did not become ready on port ${PORT}`);
	}

	private observeExit(): void {
		if (this.monitoring) return;
		this.monitoring = this.ctx
			.container!.monitor()
			.then(() => console.log("Container exited"))
			.catch((error: unknown) => console.error("Container failed:", error))
			.finally(() => {
				this.monitoring = undefined;
				this.ready = false;
			});
		this.ctx.waitUntil(this.monitoring);
	}
}

function warmingUp(): Response {
	const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="5">
<meta name="robots" content="noindex">
<title>Handwriting Analysis · warming up</title>
<style>
  :root { color-scheme: light dark; --bg: #f5f8fd; --ink: #1e2b4a; --sub: #51607f; --ring: #3b82f6; }
  @media (prefers-color-scheme: dark) { :root { --bg: #0a1122; --ink: #e4edff; --sub: #a9bbd8; --ring: #60a5fa; } }
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; background:
    radial-gradient(60vw 45vh at 12% 8%, rgba(147,197,253,.45), transparent 70%),
    radial-gradient(70vw 50vh at 75% 95%, rgba(165,243,252,.35), transparent 70%), var(--bg);
    color: var(--ink); font: 16px/1.55 system-ui, sans-serif; padding: 16px; text-align: center; }
  h1 { font: 300 2.2rem/1.1 Georgia, serif; margin: 18px 0 6px; letter-spacing: .02em; }
  p { color: var(--sub); max-width: 42ch; margin: 0 auto; }
  .orb { width: 54px; height: 54px; margin: 0 auto; border-radius: 50%;
    border: 3px solid color-mix(in srgb, var(--ring) 25%, transparent); border-top-color: var(--ring);
    animation: spin 1.1s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  @media (prefers-reduced-motion: reduce) { .orb { animation: none; } }
</style></head>
<body><main>
  <div class="orb" aria-hidden="true"></div>
  <h1>Warming up</h1>
  <p>The handwriting demo is starting and loading its models. This takes about a minute the first
  time; the page will open by itself.</p>
</main></body></html>`;
	return new Response(html, {
		status: 503,
		headers: { "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "retry-after": "5" },
	});
}

export default {
	async fetch(request: Request, env: Env): Promise<Response> {
		try {
			// One container per deployed version: after a deploy, visitors move to a fresh container
			// running the new image; the previous one sleeps after its idle timeout.
			return await env.DEMO.getByName(`demo-${env.CF_VERSION_METADATA.id}`).fetch(request);
		} catch (error) {
			console.error("Container request failed:", error);
			return new Response("The demo could not be reached. Please retry in a minute.", { status: 502 });
		}
	},
};
