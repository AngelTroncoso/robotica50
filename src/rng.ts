export class SeededRNG {
  private state: number | null;
  private spareNormal: number | null = null;

  constructor(seed: number | null | undefined) {
    if (seed === null || seed === undefined || Number.isNaN(seed)) {
      this.state = null;
    } else {
      // Mix seed so 0 and small integers produce rich initial states
      let s = (Math.floor(seed) >>> 0) + 0x6d2b79f5;
      s = Math.imul(s ^ (s >>> 15), s | 1);
      s ^= s + Math.imul(s ^ (s >>> 7), s | 61);
      this.state = (s ^ (s >>> 14)) >>> 0;
    }
  }

  /** Returns a float in [0, 1). */
  random(): number {
    if (this.state === null) {
      return Math.random();
    }
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Returns a float uniformly distributed in [lo, hi). */
  uniform(lo: number, hi: number): number {
    return lo + (hi - lo) * this.random();
  }

  /** Returns a sample from N(mean, std^2) using Box-Muller transform. */
  normal(mean = 0, std = 1): number {
    if (std <= 0) return mean;
    if (this.spareNormal !== null) {
      const val = this.spareNormal;
      this.spareNormal = null;
      return mean + std * val;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = this.random();
    while (v === 0) v = this.random();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const z0 = mag * Math.cos(2.0 * Math.PI * v);
    const z1 = mag * Math.sin(2.0 * Math.PI * v);
    this.spareNormal = z1;
    return mean + std * z0;
  }
}
