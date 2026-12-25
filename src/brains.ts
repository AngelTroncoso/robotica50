import { GoogleGenAI } from '@google/genai';
import OpenAI from 'openai';
import { SeededRNG } from './rng.ts';
import type { Action, BodyConfig, Observation } from './types.ts';

export interface BrainAdapter {
  perceive(obs: Observation, symbolicContext?: Record<string, unknown> | null): Promise<void>;
  decide(): Promise<Action>;
  learnStep(
    obs: Observation,
    action: Action,
    reward: number,
    nextObs: Observation,
    done: boolean,
  ): Promise<void>;
}

export class HttpValidationError extends Error {
  readonly statusCode: number;

  constructor(message: string, statusCode = 400) {
    super(message);
    this.name = 'HttpValidationError';
    this.statusCode = statusCode;
  }
}

export class DummyBrain implements BrainAdapter {
  private readonly torqueLimits: Array<[number, number]>;
  private readonly rng: SeededRNG;

  constructor(torqueLimits: Array<[number, number]>, rng?: SeededRNG) {
    this.torqueLimits = torqueLimits;
    this.rng = rng ?? new SeededRNG(null);
  }

  static fromBodyConfig(bodyConfig: BodyConfig, rng?: SeededRNG): DummyBrain {
    const limits: Array<[number, number]> = bodyConfig.joints.map((j) => [
      -j.torque_max,
      j.torque_max,
    ]);
    return new DummyBrain(limits, rng);
  }

  async perceive(_obs: Observation): Promise<void> {}

  async decide(): Promise<Action> {
    const torques = this.torqueLimits.map(([lo, hi]) => this.rng.uniform(lo, hi));
    return { joint_torques: torques };
  }

  async learnStep(): Promise<void> {}
}

function parseTorque(reply: string): number {
  const withoutThink = reply.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();
  const trimmed = withoutThink || reply.trim();
  const direct = Number(trimmed);
  let torque = Number.isFinite(direct) && trimmed !== '' ? direct : NaN;
  if (Number.isNaN(torque)) {
    const matches = trimmed.match(/-?\d+\.?\d*/g);
    torque = matches && matches.length > 0 ? Number(matches[matches.length - 1]) : 0.0;
  }
  if (!Number.isFinite(torque)) {
    torque = 0.0;
  }
  return Math.max(-5.0, Math.min(5.0, torque));
}

const SYSTEM_PROMPT =
  'You are a motor controller for a 1-DOF inverted pendulum. ' +
  'Your goal is to keep the pendulum upright (angle θ = 0). ' +
  'Each turn you receive the current state and must reply with ' +
  'ONLY a single number between -5.0 and 5.0: the torque to apply. ' +
  'Positive torque pushes right, negative pushes left. ' +
  'No explanation, no units — just the number.';

const ALLOWED_GEMINI_MODELS = new Set([
  'gemini-3.5-flash-lite',
  'gemini-helium',
  'gemini-4-hydrogen',
  'gemini-3.1-flash-lite',
]);

function resolveGeminiModel(requested?: string): string {
  if (!requested) return 'gemini-3.5-flash-lite';
  if (ALLOWED_GEMINI_MODELS.has(requested)) return requested;
  return 'gemini-3.5-flash-lite';
}

export class GeminiBrain implements BrainAdapter {
  private readonly ai: GoogleGenAI;
  private readonly model: string;
  private lastObs: Observation | null = null;
  private lastReward: number | null = null;
  private turns: Array<{ userText: string; steps: unknown[] }> = [];

  constructor(model = 'gemini-3.5-flash-lite') {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new HttpValidationError('GEMINI_API_KEY environment variable is not set', 400);
    }
    this.ai = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
    this.model = resolveGeminiModel(model);
  }

  async perceive(obs: Observation): Promise<void> {
    this.lastObs = obs;
  }

  async decide(): Promise<Action> {
    const obs = this.lastObs;
    if (!obs) {
      return { joint_torques: [0.0] };
    }

    const rewardPrefix =
      this.lastReward !== null ? `[prev_reward=${this.lastReward.toFixed(4)}] ` : '';
    const msg =
      `${rewardPrefix}` +
      `θ=${obs.joint_positions[0].toFixed(4)} rad  ` +
      `ω=${obs.joint_velocities[0].toFixed(4)} rad/s  ` +
      `energy=${obs.vital_signs.energy.toFixed(2)}  ` +
      `viability=${obs.vital_signs.viability.toFixed(2)}`;

    // Keep recent context bounded to avoid hitting context/latency limits over long episodes
    const recentTurns = this.turns.slice(-10);
    const inputPayload: unknown[] = [];
    for (const turn of recentTurns) {
      inputPayload.push({
        type: 'user_input',
        content: [{ type: 'text', text: turn.userText }],
      });
      for (const step of turn.steps) {
        inputPayload.push(step);
      }
    }
    inputPayload.push({
      type: 'user_input',
      content: [{ type: 'text', text: msg }],
    });

    const thinkingLevel =
      this.model === 'gemini-4-hydrogen' ? 'low' : 'minimal';

    const interaction = await this.ai.interactions.create({
      model: this.model,
      input: inputPayload as Parameters<typeof this.ai.interactions.create>[0]['input'],
      system_instruction: SYSTEM_PROMPT,
      generation_config: {
        thinking_level: thinkingLevel,
      },
      store: false,
    });

    const reply = (interaction.output_text ?? '0.0').trim();
    this.turns.push({
      userText: msg,
      steps: Array.isArray(interaction.steps) ? interaction.steps : [],
    });

    const torque = parseTorque(reply);
    return { joint_torques: [torque] };
  }

  async learnStep(
    _obs: Observation,
    _action: Action,
    reward: number,
  ): Promise<void> {
    this.lastReward = reward;
  }
}

export class NvidiaBrain implements BrainAdapter {
  private readonly client: OpenAI;
  private readonly model: string;
  private lastObs: Observation | null = null;
  private readonly history: Array<{ role: 'user' | 'assistant'; content: string }> = [];

  constructor(model = 'meta/llama-3.3-70b-instruct') {
    const apiKey = process.env.NVIDIA_API_KEY?.trim();
    if (!apiKey) {
      throw new HttpValidationError('NVIDIA_API_KEY environment variable is not set', 400);
    }
    this.client = new OpenAI({
      apiKey,
      baseURL: 'https://integrate.api.nvidia.com/v1',
    });
    this.model = model;
  }

  async perceive(obs: Observation): Promise<void> {
    this.lastObs = obs;
  }

  async decide(): Promise<Action> {
    const obs = this.lastObs;
    if (!obs) {
      return { joint_torques: [0.0] };
    }

    const userMsg =
      `θ=${obs.joint_positions[0].toFixed(4)} rad  ` +
      `ω=${obs.joint_velocities[0].toFixed(4)} rad/s  ` +
      `energy=${obs.vital_signs.energy.toFixed(2)}  ` +
      `viability=${obs.vital_signs.viability.toFixed(2)}`;
    this.history.push({ role: 'user', content: userMsg });

    const recentHistory = this.history.slice(-20);
    const isR1 = /deepseek-r1/i.test(this.model);
    const supportsThinkingToggle = /nemotron|qwen|glm/i.test(this.model);
    const requestPayload = {
      model: this.model,
      messages: [{ role: 'system', content: SYSTEM_PROMPT }, ...recentHistory],
      max_tokens: isR1 ? 256 : 64,
      temperature: isR1 ? 0.6 : 0.2,
      ...(supportsThinkingToggle ? { chat_template_kwargs: { enable_thinking: false } } : {}),
    };
    const response = await this.client.chat.completions.create(
      requestPayload as Parameters<typeof this.client.chat.completions.create>[0],
    );

    const msg = (response as { choices?: Array<{ message?: { content?: string | null; reasoning_content?: string | null } }> }).choices?.[0]?.message;
    const reply = (msg?.content ?? msg?.reasoning_content ?? '0.0').trim();
    this.history.push({ role: 'assistant', content: reply });

    const torque = parseTorque(reply);
    return { joint_torques: [torque] };
  }

  async learnStep(
    _obs: Observation,
    _action: Action,
    reward: number,
  ): Promise<void> {
    if (this.history.length > 0) {
      const last = this.history[this.history.length - 1];
      if (last.role === 'assistant') {
        this.history[this.history.length - 1] = {
          role: 'assistant',
          content: `${last.content}  [reward=${reward.toFixed(4)}]`,
        };
      }
    }
  }
}

export class OpenRouterBrain implements BrainAdapter {
  private readonly client: OpenAI;
  private readonly model: string;
  private lastObs: Observation | null = null;
  private readonly history: Array<{ role: 'user' | 'assistant'; content: string }> = [];

  constructor(model = 'openrouter/auto') {
    const apiKey = process.env.OPENROUTER_API_KEY?.trim();
    if (!apiKey) {
      throw new HttpValidationError('OPENROUTER_API_KEY environment variable is not set', 400);
    }
    this.client = new OpenAI({
      apiKey,
      baseURL: 'https://openrouter.ai/api/v1',
      defaultHeaders: {
        'X-Title': 'Robotica Pendulum Control',
      },
    });
    this.model = model;
  }

  async perceive(obs: Observation): Promise<void> {
    this.lastObs = obs;
  }

  async decide(): Promise<Action> {
    const obs = this.lastObs;
    if (!obs) {
      return { joint_torques: [0.0] };
    }

    const userMsg =
      `θ=${obs.joint_positions[0].toFixed(4)} rad  ` +
      `ω=${obs.joint_velocities[0].toFixed(4)} rad/s  ` +
      `energy=${obs.vital_signs.energy.toFixed(2)}  ` +
      `viability=${obs.vital_signs.viability.toFixed(2)}`;
    this.history.push({ role: 'user', content: userMsg });

    const recentHistory = this.history.slice(-20);
    const response = await this.client.chat.completions.create({
      model: this.model,
      messages: [{ role: 'system', content: SYSTEM_PROMPT }, ...recentHistory],
      max_tokens: 64,
      temperature: 0.2,
    });

    const reply = (response.choices[0]?.message?.content ?? '0.0').trim();
    this.history.push({ role: 'assistant', content: reply });

    const torque = parseTorque(reply);
    return { joint_torques: [torque] };
  }

  async learnStep(
    _obs: Observation,
    _action: Action,
    reward: number,
  ): Promise<void> {
    if (this.history.length > 0) {
      const last = this.history[this.history.length - 1];
      if (last.role === 'assistant') {
        this.history[this.history.length - 1] = {
          role: 'assistant',
          content: `${last.content}  [reward=${reward.toFixed(4)}]`,
        };
      }
    }
  }
}
