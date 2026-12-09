import { AbsoluteFill, Audio, Sequence, staticFile, useCurrentFrame, useGameState } from 'raea';
import { FPS, initial, sampleDemo, step, type State } from './game';
import { Hud } from './hud';
import { World } from './world';

type View = { width?: number; height?: number; demo?: boolean };

export function Session({ demo = false, width = 1280, height = 720 }: View) {
  return demo ? <Replay width={width} height={height} /> : <Live width={width} height={height} />;
}

function Replay({ width, height }: View) {
  const frame = useCurrentFrame();
  return <Scene s={sampleDemo(frame / 2)} demo width={width} height={height} renderFps={FPS * 2} />;
}

function Live({ width, height }: View) {
  const s = useGameState(initial, step);
  return <Scene s={s} width={width} height={height} renderFps={FPS} />;
}

function Scene({ s, demo = false, width = 1280, height = 720, renderFps }: View & { s: State; renderFps: number }) {
  const frame = useCurrentFrame();
  const scale = renderFps / FPS;
  const soundAge = s.frame - s.soundAt;
  const oarAge = s.frame - s.oarAt;
  const reelAge = s.frame - s.reelAt;
  const uiAge = s.frame - s.uiAt;
  const effectFrames: Record<string, number> = {
    cast: 16,
    splash: 16,
    plop: 18,
    strike: 19,
    lift: 16,
    land: 40,
    miss: 14,
  };
  const effectGainDb: Record<string, number> = {
    cast: -3.5,
    splash: -2.0,
    plop: -1.5,
    strike: -1.5,
    lift: -2.5,
    land: -1.5,
    miss: -3.5,
  };
  const length = effectFrames[s.sound] ?? 0;

  return (
    <AbsoluteFill style={{ backgroundColor: '#1f3643', fontFamily: 'Microsoft YaHei' }}>
      <World s={s} />
      <Hud s={s} demo={demo} width={width} height={height} />
      {/* Seamless 32-second D-major winter barcarolle (felt piano, harp, celesta, chamber strings) */}
      <Sequence from={Math.floor(frame / (32 * renderFps)) * 32 * renderFps} durationInFrames={32 * renderFps} layout="none">
        <Audio src={staticFile('bgm.wav')} gainDb={-3.5} />
      </Sequence>
      {/* Seamless 16-second stereo winter cove ambience (icy water lapping, gentle cedar breeze) */}
      <Sequence from={Math.floor(frame / (16 * renderFps)) * 16 * renderFps} durationInFrames={16 * renderFps} layout="none">
        <Audio src={staticFile('lake.wav')} gainDb={-7.5} />
      </Sequence>
      {/* Primary fishing phase cues */}
      {s.sound && soundAge >= 0 && soundAge < length && (
        <Sequence key={s.sound + s.soundAt} from={s.soundAt * scale} durationInFrames={length * scale} layout="none">
          <Audio key={s.sound} src={staticFile(s.sound + '.wav')} gainDb={effectGainDb[s.sound] ?? -2.5} />
        </Sequence>
      )}
      {/* Wooden oar dip & cold-water rowing stroke */}
      {oarAge >= 0 && oarAge < 18 && (
        <Sequence key={'oar-' + s.oarAt} from={s.oarAt * scale} durationInFrames={18 * scale} layout="none">
          <Audio src={staticFile('oar.wav')} gainDb={-5.0} />
        </Sequence>
      )}
      {/* Brass fishing reel ratchet clicks while winding */}
      {reelAge >= 0 && reelAge < 7 && (
        <Sequence key={'reel-' + s.reelAt} from={s.reelAt * scale} durationInFrames={7 * scale} layout="none">
          <Audio src={staticFile('reel.wav')} gainDb={-4.5} />
        </Sequence>
      )}
      {/* Soft paper & frost-chime toggle for Journal / Help */}
      {uiAge >= 0 && uiAge < 8 && (
        <Sequence key={'ui-' + s.uiAt} from={s.uiAt * scale} durationInFrames={8 * scale} layout="none">
          <Audio src={staticFile('ui.wav')} gainDb={-5.0} />
        </Sequence>
      )}
    </AbsoluteFill>
  );
}
