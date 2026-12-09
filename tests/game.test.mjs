import { shoalFrame } from '../src/shoal.ts';
import { dogPose, pawPose } from '../src/companion.ts';
import { anglerFrame, attachedFloat, CAST_TICKS, RELEASE_TICK, getFishingKinematics, floatAtRod, heldFish } from '../src/motion.ts';
import { paddle } from '../src/rowing.ts';
import assert from 'node:assert/strict';
import { DEMO_TICKS, castLocation, demoKeys, demoStep, initial, openWater, sampleDemo, species, step } from '../src/game.ts';

function simulate(stop, script) {
  let state = initial,
    keys = [];
  const history = [];
  for (let f = 0; f <= stop; f++) {
    if (script[f]) keys = script[f];
    state = step(state, { keys }, f);
    history.push(state);
  }
  return history;
}
const demo = simulate(DEMO_TICKS-1, demoKeys);
assert.deepEqual(demo.at(-1).caught, { smelt: 1, yamame: 1, char: 1 });
assert.equal(demo.at(-1).phase, 'row');
assert.equal(demo.at(-1).journal, true);
assert.deepEqual(demo.at(-1), demo.reduce((s, _, f) => demoStep(s, { keys: [] }, f), initial));

// The marker and released float must agree for short, medium, long and auto-release casts.
for (const [charge, kind] of [[12, 'smelt'], [24, 'yamame'], [36, 'char'], [43, 'char']]) {
  const script = { 0: [' '], [charge]: charge === 43 ? [' '] : [] };
  const cast = simulate(charge, script).at(-1);
  assert.equal(cast.phase, 'cast');
  assert.equal(cast.target, kind);
  const point = castLocation(cast, charge);
  assert.deepEqual([cast.castX, cast.castZ], [point.x, point.z]);
  const flight = simulate(charge + CAST_TICKS + 20, script);
  const release = flight[charge + RELEASE_TICK];
  assert.deepEqual(release.launch, attachedFloat(release, anglerFrame(release).rig.rodTipWorld));
  const floatAt = state => getFishingKinematics(state, anglerFrame(state).rig.rodTipWorld).floatPos;
  const arc = flight.slice(charge+RELEASE_TICK,charge+CAST_TICKS+1).map(floatAt);
  assert.ok(arc[1][1] > arc[0][1]);
  assert.ok(arc.at(-2)[1] > arc.at(-1)[1] + 0.1);
  assert.deepEqual([arc.at(-1)[0],arc.at(-1)[2]], [cast.castX,cast.castZ]);
  const middle = flight[charge+RELEASE_TICK+5];
  assert.deepEqual(getFishingKinematics(middle,[9,9,9]).floatPos, floatAt(middle));
  const impact = flight[charge+CAST_TICKS];
  assert.equal(impact.sound, 'splash');
  assert.equal(impact.soundAt, impact.impactAt);
  assert.ok(floatAt(flight[impact.frame+2])[1] < arc.at(-1)[1]);
  assert.ok(floatAt(flight[impact.frame+7])[1] > arc.at(-1)[1]);
  const hook = charge + CAST_TICKS + cast.wait + 3;
  if (charge === 43) script[44] = [];
  script[hook] = [' '];
  const caught = simulate(hook + 60, script).at(-1);
  assert.equal(caught.phase, 'catch');
  assert.equal(caught.caught[kind], 1);
  assert.equal(caught.best[kind], cast.size);
  assert.equal(caught.isRecord, true);
  assert.ok(cast.size >= species[kind].min && cast.size < species[kind].min + species[kind].range);
  assert.equal(caught.x, 0);
  assert.equal(caught.z, 0);
}
const tooSoon = simulate(90, { 3: [' '], 6: [], 40: [' '], 42: [] });
assert.equal(tooSoon[40].miss, '提竿太早了，再等等浮漂');
assert.equal(tooSoon[40].sound, 'miss');
assert.equal(tooSoon.at(-1).phase, 'row');
const missed = simulate(210, { 3: [' '], 6: [] });
assert.ok(missed.some((s) => s.miss === '鱼儿悄悄溜走了' && s.sound === 'miss'));
const slack = simulate(245, { 3: [' '], 6: [], 91: [' '], 93: [] });
assert.ok(slack.some((s) => s.miss === '鱼线松了，鱼儿脱钩了' && s.sound === 'miss'));
const cancel = simulate(120, { 0: [' '], 12: [], 45: ['x'], 46: [] });
assert.equal(cancel[45].miss, '已收回鱼线');
assert.equal(cancel[45].sound, 'miss');
assert.equal(cancel.at(-1).phase, 'row');
const journalToggle = simulate(10, { 2: ['j'], 4: [], 6: ['j'], 8: [] });
assert.equal(journalToggle[2].journal, true);
assert.equal(journalToggle[2].uiAt, 2);
assert.equal(journalToggle[6].journal, false);
assert.equal(journalToggle[6].uiAt, 6);
// Approach the long axis of an ice shelf. Both the hull and the bobber stop on open water.
const nearIce = { ...initial, x: -8.7, z: 2.2, heading: 1.06 };
const edge = castLocation(nearIce, 36);
assert.ok(openWater(edge.x, edge.z, 0.12));
assert.ok(edge.x < -7.6 && edge.x > nearIce.x);
let hull = { ...initial, x: -9.8, z: 2.2, heading: 0 };
for (let f = 0; f < 150; f++) {
  hull = step(hull, { keys: ['ArrowUp'] }, f);
  assert.ok(openWater(hull.x, hull.z, 1.52));
}
assert.ok(hull.x < -8.0);
const bounded = simulate(400, { 0: ['ArrowUp'] }).at(-1);
assert(bounded.x <= 12 && bounded.x > 11.9);
assert.deepEqual(initial.caught, { smelt: 0, yamame: 0, char: 0 });
for (let frame = 0; frame < demo.length; frame++) assert.deepEqual(sampleDemo(frame), demo[frame]);
const half = sampleDemo(18.5);
assert.equal(half.x, (demo[18].x + demo[19].x) / 2);
assert.notEqual(half.oarPhase, demo[18].oarPhase);
assert.equal(sampleDemo(220.5).caught.smelt, 0);
assert.equal(sampleDemo(221).caught.smelt, 1);

const shortCast = simulate(35, { 0: [' '], 8: [] });
assert.ok(Math.abs(shortCast[8].rodPitch - shortCast[7].rodPitch) < 0.1);
assert.ok(demo[218].holdBlend > 0.5);
assert.ok(demo[218].camZoom > 0 && demo[218].camZoom < 1);
// Check the transform the renderer applies to the +Z paddle mesh against the grip and blade used by IK.
const gap = (a,b) => Math.hypot(...a.map((v,i)=>v-b[i]));
const shifted = (p,d,n) => p.map((v,i)=>v+d[i]*n);
for (const heading of [-2.9,-0.55,0,1.57,2.57]) {
  for (const phase of [-1.6,0.4,1.8,3.7]) {
    const s = { ...initial, rowBlend: 1, heading, oarPhase: phase };
    for (const side of [-1,1]) {
      const blade = paddle(s,side);
      const [x,y] = blade.rotation;
      const axis = [Math.sin(y),-Math.sin(x)*Math.cos(y),Math.cos(x)*Math.cos(y)];
      assert.ok(gap(shifted(blade.pivotWorld,axis,-0.37),blade.gripWorld)<1e-6);
      assert.ok(gap(shifted(blade.pivotWorld,axis,0.88),blade.bladeWorld)<1e-6);
    }
  }
}
assert.ok(demo.some(s=>s.bladeMarks.every(Boolean)));
let previous;
for (let tick=0; tick<DEMO_TICKS-1; tick+=0.5) {
  const state = sampleDemo(tick), {rig,k} = anglerFrame(state);
  for (const [i,arm] of rig.arms.entries()) {
    assert.ok(Math.abs(gap(arm.shoulderWorld,arm.elbowWorld)-0.293)<1e-5);
    assert.ok(Math.abs(gap(arm.elbowWorld,arm.handWorld)-0.303)<1e-5);
    if (k.rowDeploy===1) assert.ok(gap(arm.handWorld,rig.oars[i].gripWorld)<1e-6);
    if (previous) assert.ok(gap(arm.handWorld,previous.arms[i].handWorld)<0.10);
  }
  if (state.phase==='catch' && k.holdWeight===1) {
    const fish = heldFish(state,k.fisherYaw,k.bob);
    assert.ok(rig.arms.every(a=>a.handWorld[1]<fish[1] && gap(a.handWorld,fish)<0.16));
  }
  previous=rig;
}
assert.ok(demo[198].reelTurn-demo[186].reelTurn>3.5);
assert.ok(demo[219].rodBlend<0.2);
for (const s of demo) {
  assert.ok(openWater(s.dogX,s.dogZ,0.30));
  const {paws} = dogPose(s);
  assert.equal(paws.length,4);
  if (s.frame > 0) {
    const prev=demo[s.frame-1];
    assert.ok(Math.hypot(s.dogX-prev.dogX,s.dogZ-prev.dogZ) < 0.094);
    assert.ok(Math.abs(s.dogYaw-prev.dogYaw) < 0.091);
  }
}
for (const tick of [221,578,937]) {
  const at = t => {
    const s=sampleDemo(t), {rig,k}=anglerFrame(s);
    return floatAtRod(s,k,rig.rodTipWorld);
  };
  assert.ok(gap(at(tick-0.5),at(tick))<0.02);
}
// Every paw ripple is attached to its actual descending water crossing, then stays in lake space.
const entries = [0,0];
let lastSide = null;
for (let i=1;i<demo.length;i++) {
  const prev=demo[i-1], now=demo[i];
  for(const [index,side] of [-1,1].entries()) {
    const mark=now.dogPawMarks[index];
    if(!mark || mark===prev.dogPawMarks[index]) continue;
    const before=pawPose(prev,side,true).toe, after=pawPose(now,side,true).toe;
    assert.ok(before[1]>0 && after[1]<=0);
    const weight=before[1]/(before[1]-after[1]);
    assert.ok(Math.abs(mark[0]-(before[0]+weight*(after[0]-before[0])))<1e-7);
    assert.ok(Math.abs(mark[1]-(before[2]+weight*(after[2]-before[2])))<1e-7);
    assert.notEqual(side,lastSide);
    lastSide=side;
    entries[index]++;
  }
  assert.ok(Math.abs(now.dogGlance-prev.dogGlance)<0.17);
}
assert.ok(entries.every(n=>n>20));
for(const state of demo.filter(s=>s.frame===s.impactAt)) {
  assert.ok(Math.abs(demo[state.frame+3].dogGlance)<0.01);
}
assert.deepEqual(demo.filter((s,i)=>s.phase==='catch' && demo[i-1].phase!=='catch').map(s=>s.target),
  ['smelt','char','yamame']);
const previousFish=new Map();
const visibleKinds=new Set();
for(let tick=0;tick<DEMO_TICKS;tick+=3) {
  for(const f of shoalFrame(demo[tick])) {
    visibleKinds.add(f.kind);
    assert.ok(openWater(f.at[0],f.at[2],.13));
    assert.ok(f.at[1]<0 && f.morphs.every(w=>w>=0 && w<=1));
    const prev=previousFish.get(f.id);
    if(prev && prev.tick===tick-3) assert.ok(gap(f.at,prev.at)<.35);
    previousFish.set(f.id,{at:f.at,tick});
  }
}
assert.equal(visibleKinds.size,3);
const listening = demo.find(s=>s.frame-s.impactAt===12);
assert.ok(listening);
assert.notDeepEqual(dogPose(listening).headRot, dogPose({...listening,impactAt:-1000}).headRot);
assert.ok(demo.some(s => s.oarAt > 0), 'rowing oar cue should fire in demo');
assert.ok(demo.some(s => s.reelAt > 0), 'reeling ratchet cue should fire in demo');
assert.ok(demo.some(s => s.sound === 'lift'), 'lift water-break cue should fire in demo');
assert.ok(demo.some(s => s.uiAt === 1052), 'journal UI cue should fire in demo');
console.log('Passed: winter fishing, replay, audio cues, blade contact, grip alignment, arm reach, reeling and landing.');
