import { swimStep, type PawMark } from './companion.ts';
import { paddle, type OarMark } from './rowing.ts';
import { FPS, clamp, smooth } from './math.ts';
import { anglerFrame, attachedFloat, floatAtRod, CAST_TICKS, RELEASE_TICK } from './motion.ts';
import shore from './shoreline.json' with { type: 'json' };

export { FPS, clamp, smooth };
export type Phase = 'row' | 'aim' | 'cast' | 'wait' | 'bite' | 'reel' | 'lift' | 'catch' | 'miss';
export type Species = 'smelt' | 'yamame' | 'char';
export const fishKinds: Species[] = ['smelt', 'yamame', 'char'];
export const species = {
  smelt: { name: '西太公鱼', sub: 'Pond smelt', note: '银线般的小鱼成群擦过冰沿。红漂连点两下，便可收线。',
    habitat: '近投 · 冰缘浅水', color: '#a9cac9', accent: '#426f77', min: 9, range: 6, tempo: 0.071, wait: 56 },
  yamame: { name: '山女鳟', sub: 'Masu salmon', note: '侧身排着一列深色椭圆斑，游动时露出一线淡粉。',
    habitat: '中投 · 溪口洄水', color: '#c8a89a', accent: '#775e66', min: 16, range: 9, tempo: 0.043, wait: 66 },
  char: { name: '白点红点鲑', sub: 'White-spotted char', note: '青灰背上散着乳白圆点。它把漂慢慢拉沉，入手后尾鳍仍在轻摆。',
    habitat: '远投 · 青石深槽', color: '#8fa897', accent: '#405e55', min: 20, range: 9, tempo: 0.032, wait: 74 },
};

export interface State {
  frame: number;
  x: number;
  z: number;
  heading: number;
  vx: number;
  vz: number;
  phase: Phase;
  since: number;
  castNo: number;
  dogX: number;
  dogZ: number;
  dogYaw: number;
  dogStroke: number;
  dogListenYaw: number;
  dogGlance: number;
  dogGlanceV: number;
  dogPawMarks: [PawMark|null,PawMark|null];
  retractFrom: [number, number, number] | null;
  launch: [number, number, number] | null;
  castPower: number;
  impactAt: number;
  castX: number;
  castZ: number;
  target: Species;
  size: number;
  caught: Record<Species, number>;
  best: Record<Species, number>;
  isRecord: boolean;
  reel: number;
  slack: number;
  used: boolean;
  lastAction: boolean;
  lastHelp: boolean;
  help: boolean;
  lastJournal: boolean;
  journal: boolean;
  wait: number;
  miss: string;
  sound: string;
  soundAt: number;
  oarAt: number;
  reelAt: number;
  uiAt: number;
  trails: number[][];
  rowBlend: number;
  rodBlend: number;
  rodPitch: number;
  lineLoad: number;
  holdBlend: number;
  oarPhase: number;
  rowDirection: number;
  steerEffort: number;
  bladeMarks: [OarMark | null, OarMark | null];
  reelTurn: number;
  winding: number;
  camZoom: number;
  camZoomV: number;
  camX: number;
  camVX: number;
  camZ: number;
  camVZ: number;
}
export const initial: State = {
  frame: 0,
  x: 0,
  z: 0,
  heading: 0.4,
  vx: 0,
  vz: 0,
  phase: 'row',
  since: 0,
  castNo: 0,
  dogX: -1.32, dogZ: 1.83, dogYaw: -0.58, dogStroke: 0, dogListenYaw: 0,
  dogGlance: 0, dogGlanceV: 0, dogPawMarks: [null,null],
  retractFrom: null, launch: null, castPower: 0, impactAt: -1000,
  castX: 0,
  castZ: 0,
  target: 'smelt',
  size: 12,
  caught: { smelt: 0, yamame: 0, char: 0 },
  best: { smelt: 0, yamame: 0, char: 0 },
  isRecord: false,
  reel: 0,
  slack: 0,
  used: false,
  lastAction: false,
  lastHelp: false,
  help: false,
  lastJournal: false,
  journal: false,
  wait: 0,
  miss: '',
  sound: '',
  soundAt: -100,
  oarAt: -100,
  reelAt: -100,
  uiAt: -100,
  trails: [],
  rowBlend: 0,
  rodBlend: 1,
  rodPitch: 0,
  lineLoad: 0,
  holdBlend: 0,
  oarPhase: -Math.PI * 0.5,
  rowDirection: 1, steerEffort: 0, bladeMarks: [null, null],
  reelTurn: 0, winding: 0,
  camZoom: 0,
  camZoomV: 0,
  camX: 0,
  camVX: 0,
  camZ: 0.05,
  camVZ: 0,
};
type Input = { keys: string[]; pointer?: { down?: boolean }; buttons?: string[] };
const change = (s: State, phase: Phase, sound = '') => {
  if (phase === 'miss') {
    const {rig,k} = anglerFrame(s);
    s.retractFrom = floatAtRod(s,k,rig.rodTipWorld);
  }
  s.phase = phase;
  s.since = s.frame;
  if (sound) {
    s.sound = sound;
    s.soundAt = s.frame;
  }
};
export function evening(frame: number) {
  const t = (frame / FPS) % 76;
  return smooth((t - 9) / 8) * (1 - smooth((t - 45) / 24));
}
// Ellipses cover the same snow shelves that Blender places on the lake.
const obstacles = [
  ...shore.islets.map(([x, z, r, , angle]) => [x, z, r * 1.43, r * 1.12, angle]),
  ...shore.shelves.map(([x, z, rx, rz, angle]) => [x, z, rx * 1.06, rz * 1.06, angle]),
  ...shore.lanterns.map(([x, z, scale]) => [x, z, scale * 0.68, scale * 0.62, 0]),
  [shore.pier[0] - 0.14, shore.pier[1], 2.4, 0.98, 0],
  ...[-1.03, 1.03].map(dx => [shore.gate[0] + dx, shore.gate[1], 0.16, 0.16, 0]),
].map(([x, z, rx, rz, a]) => ({ x, z, rx, rz, cos: Math.cos(a), sin: Math.sin(a) }));

export function openWater(x: number, z: number, margin = 0) {
  return obstacles.every(o => {
    const dx = x - o.x, dz = z - o.z;
    const u = (dx * o.cos + dz * o.sin) / (o.rx + margin);
    const v = (dz * o.cos - dx * o.sin) / (o.rz + margin);
    return u * u + v * v > 1;
  });
}

export function castLocation(s: State, chargeFrames: number) {
  const distance = 2.15 + 1.75 * clamp(chargeFrames / 36, 0, 1);
  const angle = s.heading - 1.06;
  const dx = Math.cos(angle), dz = -Math.sin(angle);
  let reach = 0;
  for (let i = 1; i <= 28; i++) {
    const next = distance * i / 28;
    if (!openWater(s.x + next * dx, s.z + next * dz, 0.12)) break;
    reach = next;
  }
  return { x: s.x + reach * dx, z: s.z + reach * dz };
}

export function step(old: State, input: Input, frame: number): State {
  const keys = input.keys.map((k) => k.toLowerCase());
  const has = (...choices: string[]) => choices.some((k) => keys.includes(k));
  const action = has(' ', 'space', 'spacebar') || !!input.pointer?.down || !!input.buttons?.includes('Left');
  const help = has('h', 'keyh', '?');
  const journal = has('j', 'keyj', 'tab');
  const pressed = action && !old.lastAction,
    released = !action && old.lastAction;
  const s: State = { ...old, frame, lastAction: action, lastHelp: help, lastJournal: journal };
  if (help && !old.lastHelp) {
    s.help = !s.help;
    s.uiAt = frame;
  }
  if (journal && !old.lastJournal) {
    s.journal = !s.journal;
    s.uiAt = frame;
  }
  const age = frame - s.since;
  const drive = Number(has('arrowup', 'w', 'keyw')) - Number(has('arrowdown', 's', 'keys'));
  const steer = Number(has('arrowleft', 'a', 'keya')) - Number(has('arrowright', 'd', 'keyd'));
  s.used ||= !!(drive || steer || action);
  if (s.phase === 'row' || s.phase === 'aim') s.heading += steer * 0.049;
  const thrust = s.phase === 'row' ? drive * 0.006 : 0;
  s.vx = old.vx * 0.925 + Math.cos(s.heading) * thrust;
  s.vz = old.vz * 0.925 - Math.sin(s.heading) * thrust;
  s.x = clamp(s.x + s.vx, -12, 12);
  s.z = clamp(s.z + s.vz, -12, 12);
  if ((s.vx || s.vz) && !openWater(s.x, s.z, 1.52)) {
    s.x = old.x;
    s.z = old.z;
    s.vx = 0;
    s.vz = 0;
  }
  swimStep(s, old, openWater);
  if (frame % 7 === 0)
    s.trails = [
      ...old.trails.filter((p) => frame - p[2] < 88),
      [s.x, s.z, frame, s.heading, Math.hypot(s.vx, s.vz)],
    ];
  const cancel = has('escape', 'backspace', 'x', 'keyx');
  if (cancel && !['row', 'lift', 'catch', 'miss'].includes(s.phase)) {
    s.miss = '已收回鱼线';
    change(s, 'miss', 'miss');
    return s;
  }
  switch (s.phase) {
    case 'row':
      if (pressed) change(s, 'aim');
      break;
    case 'aim':
      if (released || age >= 43) {
        const landing = castLocation(s, age);
        s.castX = landing.x;
        s.castZ = landing.z;
        s.launch = null;
        s.castPower = clamp(age / 36, 0, 1);
        s.castNo++;
        s.reel = 0;
        s.slack = 0;
        s.target = age < 21 ? 'smelt' : age < 32 ? 'yamame' : 'char';
        const fish = species[s.target];
        s.size = fish.min + ((s.castNo * 5 + Math.round(Math.abs(landing.z) * 3)) % fish.range);
        // Keep the established bite window measured from the start of the cast.
        s.wait = fish.wait + (s.castNo * 3) % 10 - (CAST_TICKS - 20);
        change(s, 'cast', 'cast');
      }
      break;
    case 'cast':
      if (age >= CAST_TICKS) {
        s.impactAt = frame;
        const direction = Math.atan2(s.dogZ-s.castZ,s.castX-s.dogX) - s.dogYaw;
        s.dogListenYaw = s.dogYaw + Math.atan2(Math.sin(direction),Math.cos(direction));
        change(s, 'wait', 'splash');
      }
      break;
    case 'wait':
      if (pressed) {
        s.miss = '提竿太早了，再等等浮漂';
        change(s, 'miss', 'miss');
      } else if (age >= s.wait) change(s, 'bite', 'plop');
      break;
    case 'bite':
      if (pressed) change(s, 'reel', 'strike');
      else if (age >= 34) {
        s.miss = '鱼儿悄悄溜走了';
        change(s, 'miss', 'miss');
      }
      break;
    case 'reel':
      s.reel = clamp(s.reel + (action ? species[s.target].tempo : -0.008), 0, 1);
      s.slack = action ? Math.max(0, s.slack - 2) : s.slack + 1;
      if (s.reel >= 1) change(s, 'lift', 'lift');
      else if (s.slack > 32) {
        s.miss = '鱼线松了，鱼儿脱钩了';
        change(s, 'miss', 'miss');
      }
      break;
    case 'lift':
      if (age >= 21) {
        s.isRecord = s.size > s.best[s.target];
        s.caught = { ...s.caught, [s.target]: s.caught[s.target] + 1 };
        s.best = { ...s.best, [s.target]: Math.max(s.best[s.target], s.size) };
        change(s, 'catch', 'land');
      }
      break;
    case 'catch':
      if (age >= 95 || (pressed && age > 15)) change(s, 'row');
      break;
    case 'miss':
      if (age >= 32 || (pressed && age > 8)) change(s, 'row');
      break;
  }

  // Smooth continuous transition channels (zero 1-frame pops between rowing, stowing oars, casting, and holding catch!)
  const boatSpeed = Math.hypot(s.vx, s.vz);
  const wantRow = s.phase === 'row' && (drive !== 0 || steer !== 0);
  s.rowBlend = clamp(old.rowBlend + (wantRow ? 0.061 : -0.049), 0, 1);

  if (drive) s.rowDirection += (drive - s.rowDirection) * 0.20;
  s.steerEffort += (steer - s.steerEffort) * 0.18;
  if (wantRow) {
    const speedFactor = clamp(boatSpeed / 0.055, 0.35, 1.15);
    s.oarPhase = old.oarPhase + 0.155 * speedFactor;
  } else if (s.rowBlend > 0.001) {
    const tau = Math.PI * 2;
    const target = Math.round((old.oarPhase + Math.PI * 0.5) / tau) * tau - Math.PI * 0.5;
    s.oarPhase = old.oarPhase + (target - old.oarPhase) * 0.22;
  } else {
    s.oarPhase = -Math.PI * 0.5;
  }

  if (s.rowBlend || old.rowBlend) {
    for (const side of [-1, 1] as const) {
      const blade = paddle(s, side);
      const prevBlade = paddle(old, side);
      if (blade.inWater && !prevBlade.inWater && frame - s.oarAt >= 18) {
        s.oarAt = frame;
      }
      if (!blade.inWater && prevBlade.inWater) {
        s.bladeMarks = [...s.bladeMarks];
        s.bladeMarks[side === -1 ? 0 : 1] = [blade.bladeWorld[0], blade.bladeWorld[2], frame];
      }
    }
  }
  const winding = s.phase === 'reel' && action ? 1 : 0;
  s.winding += (winding - s.winding) * 0.25;
  s.reelTurn += s.winding * (s.target === 'smelt' ? 0.47 : 0.36);
  if (winding && Math.floor(s.reelTurn / 2.2) > Math.floor(old.reelTurn / 2.2) && frame - s.reelAt >= 7) {
    s.reelAt = frame;
  }
  const newAge = frame - s.since;
  const wantHold = s.phase === 'catch' || (s.phase === 'lift' && newAge >= 9);
  s.holdBlend = clamp(old.holdBlend + (wantHold ? 0.083 : -0.081), 0, 1);

  let targetPitch = 0;
  if (s.phase === 'aim') targetPitch = 0.23 + 0.77*smooth(newAge / 25);
  if (s.phase === 'cast') targetPitch = -0.30 * Math.sin(Math.PI*smooth(newAge / 16));
  if (s.phase === 'reel') targetPitch = 0.29 + 0.50 * smooth(s.reel / 0.70) + 0.12 * Math.sin(s.reel * Math.PI * 2);
  if (s.phase === 'lift' || s.phase === 'catch') targetPitch = 0.85;
  const pitchResponse = s.phase === 'cast' ? 0.12 + 0.24*smooth(newAge / 3) : 0.24;
  s.rodPitch = old.rodPitch + (targetPitch - old.rodPitch) * pitchResponse;
  const load = s.phase === 'reel' ? 0.68 + 0.27 * Math.sin(newAge * 0.49)
    : s.phase === 'bite' ? 0.25 * (1 - Math.cos(newAge * 0.65)) : 0;
  s.lineLoad = old.lineLoad + (load - old.lineLoad) * 0.33;

  const oarsStowed = s.rowBlend < 0.06;
  const wantRod =
    oarsStowed &&
    ((s.phase === 'lift' && newAge < 5) || ['aim', 'cast', 'wait', 'bite', 'reel'].includes(s.phase) || (s.phase === 'row' && !wantRow));
  s.rodBlend = clamp(old.rodBlend + (wantRod ? 0.064 : -0.078), 0, 1);

  // 2nd-order critically damped cinema dolly spring (C1-smooth velocity, zero overshoot, zero camera-lurch!)
  const wantZoom = s.phase === 'lift' ? smooth((newAge - 4) / 17)
    : s.phase === 'catch' ? 1 - smooth((newAge - 46) / 50) : 0;
  const wz = 0.21;
  const accZoom = wz * wz * (wantZoom - old.camZoom) - 2 * wz * old.camZoomV;
  s.camZoomV = old.camZoomV + accZoom;
  s.camZoom = clamp(old.camZoom + s.camZoomV, 0, 1);

  const focusBias = ['cast', 'wait', 'bite', 'reel'].includes(s.phase) ? 0.16 : 0;
  const targetCamX = s.x - 0.99 * s.camZoom + (s.castX - s.x) * focusBias;
  const targetCamZ = s.z + 0.05 + (s.castZ - s.z) * focusBias;
  const wp = 0.20;
  const accX = wp * wp * (targetCamX - old.camX) - 2 * wp * old.camVX;
  const accZ = wp * wp * (targetCamZ - old.camZ) - 2 * wp * old.camVZ;
  s.camVX = old.camVX + accX;
  s.camVZ = old.camVZ + accZ;
  s.camX = old.camX + s.camVX;
  s.camZ = old.camZ + s.camVZ;

  if (s.phase === 'cast' && newAge === RELEASE_TICK) {
    s.launch = attachedFloat(s, anglerFrame(s).rig.rodTipWorld);
  }
  return s;
}
export const DEMO_TICKS = 1140;
export const demoKeys: Record<number, string[]> = {
  0: [],
  8: ['ArrowUp'], 44: [],
  75: [' '], 93: [],
  185: [' '], 208: [],
  323: ['ArrowUp', 'ArrowLeft'], 332: ['ArrowUp'], 363: [],
  375: [' '], 413: [],
  525: [' '], 564: [],
  689: ['ArrowUp', 'ArrowRight'], 711: ['ArrowUp'], 731: [],
  765: [' '], 792: [],
  892: [' '], 928: [],
  1052: ['j'], 1055: [],
};
export function demoStep(s: State, _input: Input, frame: number): State {
  let keys: string[] = [];
  for (const at of Object.keys(demoKeys).map(Number)) {
    if (at > frame) break;
    keys = demoKeys[at];
  }
  return step(s, { keys }, frame);
}

// The film samples the same fixed-tick replay as the game, including its discrete input and sound events.
const replay: State[] = [];
const continuous = ['dogX', 'dogZ', 'dogYaw', 'dogStroke', 'dogGlance', 'x', 'z', 'vx', 'vz', 'heading', 'camZoom', 'camX', 'camZ',
  'rowDirection', 'steerEffort', 'reelTurn', 'winding', 'rowBlend', 'rodBlend', 'rodPitch', 'lineLoad', 'holdBlend'] as const;

export function sampleDemo(tick: number): State {
  const base = Math.floor(tick);
  while (replay.length <= base + 1) {
    const frame = replay.length;
    replay.push(demoStep(frame ? replay[frame - 1] : initial, { keys: [] }, frame));
  }
  const a = replay[base], b = replay[base + 1], weight = tick - base;
  if (weight === 0) return a;
  const state = { ...a, frame: tick };
  for (const key of continuous) state[key] += (b[key] - a[key]) * weight;
  const delta = b.oarPhase - a.oarPhase;
  state.oarPhase += Math.atan2(Math.sin(delta), Math.cos(delta)) * weight;
  if (a.phase === b.phase || a.phase === 'reel') state.reel += (b.reel - a.reel) * weight;
  return state;
}
