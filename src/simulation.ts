import { SeededRNG } from './rng.ts';
import type {
  Action,
  BodyConfig,
  JointConfig,
  Observation,
  SimConfig,
  VitalSigns,
} from './types.ts';

// Homeostasis constants matching body/homeostasis/regulator.py
const ALPHA_E = 0.01;
const ALPHA_T = 0.005;
const BETA_T = 0.02;
const ALPHA_S = 0.1;
const BETA_S = 0.05;
const ALPHA_I = 0.001;

function clamp01(value: number): number {
  return Math.max(0.0, Math.min(1.0, value));
}

export class Joint {
  name: string;
  position: number;
  velocity: number;
  torque: number;
  limits: [number, number];
  torque_max: number;
  friction: number;
  inertia: number;
  locked: boolean;

  constructor(cfg: JointConfig) {
    if (cfg.limits[0] > cfg.limits[1]) {
      throw new Error(`limits[0] must be <= limits[1], got [${cfg.limits[0]}, ${cfg.limits[1]}]`);
    }
    if (cfg.torque_max <= 0) {
      throw new Error(`torque_max must be > 0, got ${cfg.torque_max}`);
    }
    if (cfg.inertia <= 0) {
      throw new Error(`inertia must be > 0, got ${cfg.inertia}`);
    }
    this.name = cfg.name;
    this.position = cfg.position;
    this.velocity = cfg.velocity;
    this.torque = cfg.torque;
    this.limits = [cfg.limits[0], cfg.limits[1]];
    this.torque_max = cfg.torque_max;
    this.friction = cfg.friction;
    this.inertia = cfg.inertia;
    this.locked = cfg.locked ?? false;
  }

  clampPosition(): void {
    if (this.locked) return;
    this.position = Math.max(this.limits[0], Math.min(this.limits[1], this.position));
  }
}

export class Actuator {
  private readonly joint: Joint;

  constructor(joint: Joint) {
    this.joint = joint;
  }

  apply(desiredTorque: number): [number, boolean] {
    if (this.joint.locked) {
      this.joint.torque = 0.0;
      return [0.0, false];
    }
    const limit = this.joint.torque_max;
    const wasClamped = Math.abs(desiredTorque) > limit;
    const clamped = Math.max(-limit, Math.min(limit, desiredTorque));
    this.joint.torque = clamped;
    return [clamped, wasClamped];
  }
}

export class Sensor {
  private readonly joint: Joint;
  private readonly attribute: 'position' | 'velocity' | 'torque';
  private readonly noiseStd: number;
  private readonly rng: SeededRNG;

  constructor(
    joint: Joint,
    attribute: 'position' | 'velocity' | 'torque',
    noiseStd = 0.0,
    rng?: SeededRNG,
  ) {
    if (noiseStd < 0) {
      throw new Error(`noise_std must be >= 0, got ${noiseStd}`);
    }
    this.joint = joint;
    this.attribute = attribute;
    this.noiseStd = noiseStd;
    this.rng = rng ?? new SeededRNG(null);
  }

  read(): number {
    let value = this.joint[this.attribute];
    if (this.noiseStd > 0) {
      value += this.rng.normal(0, this.noiseStd);
    }
    return value;
  }
}

export class Regulator {
  private readonly safeStopThreshold: number;

  constructor(safeStopThreshold = 0.2) {
    this.safeStopThreshold = safeStopThreshold;
  }

  update(
    vitals: VitalSigns,
    jointTorques: number[],
    contactForces: number[],
    dt: number,
  ): [VitalSigns, boolean] {
    const sumAbsTorque = jointTorques.reduce((acc, t) => acc + Math.abs(t), 0);
    const sumTorqueSq = jointTorques.reduce((acc, t) => acc + t * t, 0);
    const sumContact = contactForces.reduce((acc, f) => acc + f, 0);
    const maxContact = contactForces.length > 0 ? Math.max(...contactForces) : 0.0;

    const energy = clamp01(vitals.energy - ALPHA_E * sumAbsTorque * dt);
    const temperature = clamp01(
      vitals.temperature + ALPHA_T * sumTorqueSq * dt - BETA_T * vitals.temperature * dt,
    );
    const mechanical_stress = clamp01(
      vitals.mechanical_stress + ALPHA_S * sumContact * dt - BETA_S * vitals.mechanical_stress * dt,
    );
    const integrity = clamp01(vitals.integrity - ALPHA_I * maxContact);
    const viability = clamp01(
      0.4 * energy +
        0.2 * (1.0 - temperature) +
        0.2 * (1.0 - mechanical_stress) +
        0.2 * integrity,
    );

    const newVitals: VitalSigns = {
      energy,
      temperature,
      mechanical_stress,
      integrity,
      viability,
    };
    return [newVitals, viability < this.safeStopThreshold];
  }
}

export function stepPhysics(
  state: [number, number],
  torque: number,
  dt: number,
  gravity: number,
  length: number,
  mass: number,
  friction: number,
): [number, number] {
  const [theta, omega] = state;
  const alpha =
    (gravity / length) * Math.sin(theta) +
    (torque - friction * omega) / (mass * length * length);
  const omegaNew = omega + alpha * dt;
  const thetaNew = theta + omegaNew * dt;
  return [thetaNew, omegaNew];
}

export class Balance1DOF {
  private readonly mass: number;
  private readonly length = 1.0;
  private readonly simConfig: SimConfig;
  private readonly joint: Joint;
  private readonly actuator: Actuator;
  private sensor: Sensor;
  private readonly regulator: Regulator;
  private state: [number, number] = [0, 0];
  private t = 0;
  private rng: SeededRNG = new SeededRNG(null);
  private vitals: VitalSigns = {
    energy: 1.0,
    temperature: 0.0,
    mechanical_stress: 0.0,
    integrity: 1.0,
    viability: 1.0,
  };

  readonly nJoints = 1;

  constructor(bodyConfig: BodyConfig, simConfig: SimConfig) {
    if (bodyConfig.center_of_mass.length < 1) {
      throw new Error('body_config.center_of_mass must have at least 1 element for Balance1DOF');
    }
    this.mass = bodyConfig.center_of_mass[0];
    if (this.mass <= 0) {
      throw new Error(`mass must be > 0, got ${this.mass}`);
    }
    if (bodyConfig.joints.length === 0) {
      throw new Error('joints list must not be empty');
    }

    this.simConfig = simConfig;
    this.joint = new Joint(bodyConfig.joints[0]);
    this.actuator = new Actuator(this.joint);
    this.sensor = new Sensor(this.joint, 'position', simConfig.noise_std, new SeededRNG(null));
    this.regulator = new Regulator(simConfig.safe_stop_viability);
  }

  reset(seed?: number | null): Observation {
    const resolvedSeed = seed !== undefined ? seed : this.simConfig.seed;
    this.rng = new SeededRNG(resolvedSeed);
    this.sensor = new Sensor(
      this.joint,
      'position',
      this.simConfig.noise_std,
      new SeededRNG(resolvedSeed),
    );

    const initPos = this.rng.uniform(-0.1, 0.1);
    this.joint.position = initPos;
    this.joint.velocity = 0.0;
    this.state = [initPos, 0.0];
    this.vitals = {
      energy: 1.0,
      temperature: 0.0,
      mechanical_stress: 0.0,
      integrity: 1.0,
      viability: 1.0,
    };
    this.t = 0;

    return this.makeObservation(0.0);
  }

  step(action: Action): {
    obs: Observation;
    reward: number;
    done: boolean;
    info: { clamped: boolean; safe_stop: boolean; contact_forces: number[] };
  } {
    const torque = action.joint_torques[0] ?? 0.0;
    const [clampedTorque, wasClamped] = this.actuator.apply(torque);

    let newState: [number, number];
    if (this.joint.locked) {
      newState = [this.state[0], this.state[1]];
    } else {
      newState = stepPhysics(
        this.state,
        clampedTorque,
        this.simConfig.dt,
        this.simConfig.gravity,
        this.length,
        this.mass,
        this.joint.friction,
      );
    }

    this.joint.position = newState[0];
    this.joint.velocity = newState[1];
    this.joint.clampPosition();
    this.state = [this.joint.position, newState[1]];

    const contactForces = [0.0];
    const [updatedVitals] = this.regulator.update(
      this.vitals,
      [clampedTorque],
      contactForces,
      this.simConfig.dt,
    );
    this.vitals = updatedVitals;

    const obs = this.makeObservation(clampedTorque);
    this.t += 1;

    const theta = this.state[0];
    const omega = this.state[1];
    const reward = -Math.abs(theta) - 0.1 * Math.abs(omega) - 0.01 * Math.abs(clampedTorque);

    const safeStopHit = this.vitals.viability < this.simConfig.safe_stop_viability;
    const done = Math.abs(theta) > Math.PI / 2 || safeStopHit;
    const safeStopFlag = done && safeStopHit;

    return {
      obs,
      reward,
      done,
      info: {
        clamped: wasClamped,
        safe_stop: safeStopFlag,
        contact_forces: contactForces,
      },
    };
  }

  private makeObservation(torque: number): Observation {
    const noisyPos = this.sensor.read();
    const omega = this.state[1];
    return {
      timestamp: this.t * this.simConfig.dt,
      joint_positions: [noisyPos],
      joint_velocities: [omega],
      joint_torques: [torque],
      contact_forces: [0.0],
      proprioception: {
        sin_theta: Math.sin(noisyPos),
        cos_theta: Math.cos(noisyPos),
      },
      vital_signs: { ...this.vitals },
      symbolic_context: {},
    };
  }
}
