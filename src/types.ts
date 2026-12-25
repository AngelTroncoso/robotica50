export interface VitalSigns {
  energy: number;
  temperature: number;
  mechanical_stress: number;
  integrity: number;
  viability: number;
}

export interface Observation {
  timestamp: number;
  joint_positions: number[];
  joint_velocities: number[];
  joint_torques: number[];
  contact_forces: number[];
  proprioception: Record<string, number>;
  vital_signs: VitalSigns;
  symbolic_context: Record<string, unknown>;
}

export interface Action {
  joint_torques: number[];
  mode?: 'torque' | 'position' | 'velocity';
}

export interface JointConfig {
  name: string;
  position: number;
  velocity: number;
  torque: number;
  limits: [number, number];
  torque_max: number;
  friction: number;
  inertia: number;
  locked?: boolean;
}

export interface BodyConfig {
  joints: JointConfig[];
  total_mass: number;
  center_of_mass: number[];
}

export interface SimConfig {
  dt: number;
  gravity: number;
  seed: number | null;
  brain_timeout_ms: number;
  noise_std: number;
  safe_stop_viability: number;
}

export interface EpisodeRequest {
  seed?: number | null;
  dt?: number;
  gravity?: number;
  noise_std?: number;
  brain_timeout_ms?: number;
  safe_stop_viability?: number;
  max_steps?: number;
  brain?: string;
  nvidia_model?: string;
  gemini_model?: string;
  openrouter_model?: string;
}

export interface StepRecord {
  t: number;
  theta: number;
  omega: number;
  torque: number;
  viability: number;
  reward: number;
  energy?: number;
  temperature?: number;
  clamped?: boolean;
  safe_stop?: boolean;
  watchdog?: boolean;
}

export interface EpisodeSummary {
  episode_id: number;
  total_steps: number;
  total_reward: number;
  clamp_count: number;
  safe_stop_triggered: boolean;
  mean_latency_ms: number;
  watchdog_count: number;
}

export interface EpisodeResponse extends EpisodeSummary {
  brain_used: string;
  trajectory: StepRecord[];
}
