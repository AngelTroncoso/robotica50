import type { BrainAdapter } from './brains.ts';
import type { Balance1DOF } from './simulation.ts';
import type { Action, EpisodeSummary, SimConfig, StepRecord } from './types.ts';

type Phase = 'perceive' | 'decide' | 'step' | 'learn' | 'log';
const PHASES: Phase[] = ['perceive', 'decide', 'step', 'learn', 'log'];

export class LoopProfiler {
  private readonly startTimes = new Map<Phase, number>();
  private readonly durations = new Map<Phase, number[]>();

  start(phase: Phase): void {
    this.startTimes.set(phase, performance.now());
  }

  end(phase: Phase): void {
    const start = this.startTimes.get(phase);
    if (start !== undefined) {
      const elapsedMs = performance.now() - start;
      const list = this.durations.get(phase) ?? [];
      list.push(elapsedMs);
      this.durations.set(phase, list);
    }
  }

  summary(): Record<Phase, { mean: number }> {
    const out = {} as Record<Phase, { mean: number }>;
    for (const phase of PHASES) {
      const list = this.durations.get(phase) ?? [];
      if (list.length === 0) {
        out[phase] = { mean: 0.0 };
      } else {
        const sum = list.reduce((a, b) => a + b, 0);
        out[phase] = { mean: sum / list.length };
      }
    }
    return out;
  }

  reset(): void {
    this.startTimes.clear();
    this.durations.clear();
  }
}

async function timedDecide(
  brain: BrainAdapter,
  timeoutMs: number,
  nJoints: number,
): Promise<{ action: Action; watchdogTriggered: boolean }> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeoutPromise = new Promise<{ action: Action; watchdogTriggered: boolean }>((resolve) => {
    timer = setTimeout(() => {
      resolve({
        action: { joint_torques: new Array<number>(nJoints).fill(0.0) },
        watchdogTriggered: true,
      });
    }, timeoutMs);
  });

  const decidePromise = brain.decide().then((action) => ({
    action,
    watchdogTriggered: false,
  }));

  try {
    return await Promise.race([decidePromise, timeoutPromise]);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
}

export class SimLoop {
  private readonly scenario: Balance1DOF;
  private readonly brain: BrainAdapter;
  private readonly simConfig: SimConfig;
  private readonly profiler: LoopProfiler;
  private readonly maxSteps: number;
  private readonly brainTimeoutMs: number;

  constructor(opts: {
    scenario: Balance1DOF;
    brain: BrainAdapter;
    simConfig: SimConfig;
    profiler: LoopProfiler;
    maxSteps?: number;
    brainTimeoutMs?: number;
  }) {
    this.scenario = opts.scenario;
    this.brain = opts.brain;
    this.simConfig = opts.simConfig;
    this.profiler = opts.profiler;
    this.maxSteps = opts.maxSteps ?? 500;
    this.brainTimeoutMs = opts.brainTimeoutMs ?? 100.0;
  }

  async runEpisode(episodeId = 0): Promise<{
    summary: EpisodeSummary;
    trajectory: StepRecord[];
  }> {
    this.profiler.reset();
    let obs = this.scenario.reset(this.simConfig.seed);

    const dt = this.simConfig.dt;
    let totalReward = 0.0;
    let clampCount = 0;
    let safeStopTriggered = false;
    let watchdogCount = 0;
    let executedSteps = 0;
    const trajectory: StepRecord[] = [];

    for (let stepNum = 0; stepNum < this.maxSteps; stepNum++) {
      executedSteps = stepNum + 1;
      const stepStart = performance.now();

      this.profiler.start('perceive');
      await this.brain.perceive(obs);
      this.profiler.end('perceive');

      this.profiler.start('decide');
      const { action, watchdogTriggered } = await timedDecide(
        this.brain,
        this.brainTimeoutMs,
        this.scenario.nJoints,
      );
      this.profiler.end('decide');
      if (watchdogTriggered) {
        watchdogCount += 1;
      }

      this.profiler.start('step');
      const { obs: nextObs, reward, done, info } = this.scenario.step(action);
      this.profiler.end('step');

      totalReward += reward;
      if (info.clamped) clampCount += 1;
      if (info.safe_stop) safeStopTriggered = true;

      this.profiler.start('learn');
      await this.brain.learnStep(obs, action, reward, nextObs, done);
      this.profiler.end('learn');

      this.profiler.start('log');
      trajectory.push({
        t: stepNum,
        theta: nextObs.joint_positions[0] ?? 0.0,
        omega: nextObs.joint_velocities[0] ?? 0.0,
        torque: nextObs.joint_torques[0] ?? 0.0,
        viability: nextObs.vital_signs.viability,
        reward,
        energy: nextObs.vital_signs.energy,
        temperature: nextObs.vital_signs.temperature,
        clamped: info.clamped,
        safe_stop: info.safe_stop,
        watchdog: watchdogTriggered,
      });
      this.profiler.end('log');

      obs = nextObs;

      const elapsedS = (performance.now() - stepStart) / 1000.0;
      const sleepS = dt - elapsedS;
      if (sleepS > 0 && elapsedS < dt) {
        await new Promise((resolve) => setTimeout(resolve, sleepS * 1000));
      }

      if (done) {
        break;
      }
    }

    const summaryData = this.profiler.summary();
    const meanLatency = Object.values(summaryData).reduce((acc, v) => acc + v.mean, 0);

    return {
      summary: {
        episode_id: episodeId,
        total_steps: executedSteps,
        total_reward: totalReward,
        clamp_count: clampCount,
        safe_stop_triggered: safeStopTriggered,
        mean_latency_ms: meanLatency,
        watchdog_count: watchdogCount,
      },
      trajectory,
    };
  }
}
