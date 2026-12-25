import path from 'node:path';
import express, { type Express, type Request, type Response } from 'express';
import { DummyBrain, GeminiBrain, HttpValidationError, NvidiaBrain, OpenRouterBrain } from './brains.ts';
import { SeededRNG } from './rng.ts';
import { Balance1DOF } from './simulation.ts';
import { LoopProfiler, SimLoop } from './sim_loop.ts';
import type {
  BodyConfig,
  EpisodeRequest,
  EpisodeResponse,
  JointConfig,
  SimConfig,
  StepRecord,
} from './types.ts';

const HEALTH = { status: 'ok', project: 'robotica', version: '0.1.0' };

function parseEpisodeRequest(body: unknown): Required<EpisodeRequest> {
  const raw = (body && typeof body === 'object' ? body : {}) as EpisodeRequest;

  const seed = raw.seed === null ? null : typeof raw.seed === 'number' && Number.isFinite(raw.seed) ? raw.seed : 42;
  const dt = typeof raw.dt === 'number' && Number.isFinite(raw.dt) && raw.dt > 0 ? raw.dt : 0.02;
  const gravity = typeof raw.gravity === 'number' && Number.isFinite(raw.gravity) ? raw.gravity : -9.81;
  const noise_std = typeof raw.noise_std === 'number' && Number.isFinite(raw.noise_std) && raw.noise_std >= 0 ? raw.noise_std : 0.01;
  const brain_timeout_ms =
    typeof raw.brain_timeout_ms === 'number' && Number.isFinite(raw.brain_timeout_ms) && raw.brain_timeout_ms > 0
      ? raw.brain_timeout_ms
      : 10000.0;
  const safe_stop_viability =
    typeof raw.safe_stop_viability === 'number' && Number.isFinite(raw.safe_stop_viability)
      ? raw.safe_stop_viability
      : 0.2;
  const max_steps =
    typeof raw.max_steps === 'number' && Number.isFinite(raw.max_steps) && raw.max_steps >= 1
      ? Math.min(1000, Math.floor(raw.max_steps))
      : 200;
  const brain = typeof raw.brain === 'string' ? raw.brain : 'dummy';
  const nvidia_model = typeof raw.nvidia_model === 'string' ? raw.nvidia_model : 'nvidia/nemotron-3.5-lightning-30b-a3b';
  const gemini_model = typeof raw.gemini_model === 'string' ? raw.gemini_model : 'gemini-3.5-flash-lite';
  const openrouter_model = typeof raw.openrouter_model === 'string' ? raw.openrouter_model : 'openrouter/auto';

  return {
    seed,
    dt,
    gravity,
    noise_std,
    brain_timeout_ms,
    safe_stop_viability,
    max_steps,
    brain,
    nvidia_model,
    gemini_model,
    openrouter_model,
  };
}

export function createApp(options?: { serveStatic?: boolean }): Express {
  const app = express();
  app.use(express.json());

  const episodes = new Map<number, StepRecord[]>();
  let episodeCounter = 0;

  function nextEpisodeId(): number {
    const id = episodeCounter;
    episodeCounter += 1;
    return id;
  }

  app.get('/health', (_req: Request, res: Response) => {
    res.json(HEALTH);
  });

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json(HEALTH);
  });

  app.post('/episode', async (req: Request, res: Response) => {
    try {
      const parsed = parseEpisodeRequest(req.body);
      const episodeId = nextEpisodeId();

      const joint: JointConfig = {
        name: 'pendulum',
        position: 0.0,
        velocity: 0.0,
        torque: 0.0,
        limits: [-3.14159, 3.14159],
        torque_max: 5.0,
        friction: 0.1,
        inertia: 0.1,
      };

      const bodyConfig: BodyConfig = {
        joints: [joint],
        total_mass: 1.0,
        center_of_mass: [0.5],
      };

      const simConfig: SimConfig = {
        dt: parsed.dt,
        gravity: parsed.gravity,
        seed: parsed.seed,
        brain_timeout_ms: parsed.brain_timeout_ms,
        noise_std: parsed.noise_std,
        safe_stop_viability: parsed.safe_stop_viability,
      };

      const scenario = new Balance1DOF(bodyConfig, simConfig);

      let brain;
      let brainLabel = 'dummy';
      if (parsed.brain === 'nvidia') {
        brain = new NvidiaBrain(parsed.nvidia_model);
        brainLabel = 'nvidia';
      } else if (parsed.brain === 'gemini') {
        brain = new GeminiBrain(parsed.gemini_model);
        brainLabel = 'gemini';
      } else if (parsed.brain === 'openrouter') {
        brain = new OpenRouterBrain(parsed.openrouter_model);
        brainLabel = 'openrouter';
      } else {
        brain = DummyBrain.fromBodyConfig(bodyConfig, new SeededRNG(parsed.seed));
      }

      const profiler = new LoopProfiler();
      const loop = new SimLoop({
        scenario,
        brain,
        simConfig,
        profiler,
        maxSteps: parsed.max_steps,
        brainTimeoutMs: parsed.brain_timeout_ms,
      });

      const { summary, trajectory } = await loop.runEpisode(episodeId);
      episodes.set(summary.episode_id, trajectory);

      const response: EpisodeResponse = {
        episode_id: summary.episode_id,
        brain_used: brainLabel,
        total_steps: summary.total_steps,
        total_reward: summary.total_reward,
        clamp_count: summary.clamp_count,
        watchdog_count: summary.watchdog_count,
        safe_stop_triggered: summary.safe_stop_triggered,
        mean_latency_ms: summary.mean_latency_ms,
        trajectory,
      };

      res.json(response);
    } catch (err) {
      if (err instanceof HttpValidationError) {
        res.status(err.statusCode).json({ detail: err.message });
        return;
      }
      const message = err instanceof Error ? err.message : 'Internal server error';
      res.status(500).json({ detail: message });
    }
  });

  app.get('/episode/:episode_id/trajectory', (req: Request, res: Response) => {
    const episodeId = Number(req.params.episode_id);
    if (!Number.isInteger(episodeId) || !episodes.has(episodeId)) {
      res.status(404).json({ detail: `Episode ${req.params.episode_id} not found` });
      return;
    }
    res.json(episodes.get(episodeId));
  });

  app.get('/nvidia/models', async (_req: Request, res: Response) => {
    try {
      const apiKey = process.env.NVIDIA_API_KEY?.trim();
      const headers: Record<string, string> = {};
      if (apiKey) {
        headers.Authorization = `Bearer ${apiKey}`;
      }
      const resp = await fetch('https://integrate.api.nvidia.com/v1/models', { headers });
      if (!resp.ok) {
        res.status(resp.status).json({ detail: `NVIDIA models fetch failed (${resp.status})` });
        return;
      }
      const payload = (await resp.json()) as { data?: Array<{ id?: string }> };
      const excludePattern = /(embed|rerank|bge-|e5-|clip|flux|sdxl|stable-diffusion|whisper|parakeet|riva|canary|cosmos|safety|guard|reward|ocr|parse|retriever|deplot|kosmos|paligemma|neva|vila|detector|calibration|gliner|starcoder|omni)/i;
      const allIds = (payload.data ?? [])
        .map((m) => m.id)
        .filter(
          (id): id is string =>
            typeof id === 'string' &&
            id.startsWith('nvidia/') &&
            !excludePattern.test(id),
        );

      const priorityScore = (id: string): number => {
        if (/nemotron-3\.5-lightning/i.test(id)) return 0;
        if (/nemotron-3\.5-bolt|nemotron-3\.5-decision/i.test(id)) return 1;
        if (/nemotron-3\.5/i.test(id)) return 2;
        return 3;
      };

      allIds.sort((a, b) => {
        const pa = priorityScore(a);
        const pb = priorityScore(b);
        if (pa !== pb) return pa - pb;
        return a.localeCompare(b);
      });

      res.json({ models: allIds });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to fetch NVIDIA models';
      res.status(500).json({ detail: message });
    }
  });

  if (options?.serveStatic !== false) {
    const frontendDir = path.join(process.cwd(), 'frontend');
    app.use(express.static(frontendDir));

    app.use((_req: Request, res: Response) => {
      res.sendFile(path.join(frontendDir, 'index.html'));
    });
  }

  return app;
}
