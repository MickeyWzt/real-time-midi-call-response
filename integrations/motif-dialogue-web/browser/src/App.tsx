// The reference puts the actual notes first: a paper-colored stage, white keys
// and slate accidentals. Timbre and audition sit above it; dialogue sits below.
import { useState } from "react";
import { DevicePicker } from "./components/DevicePicker";
import { Header } from "./components/Header";
import { IntentControl } from "./components/IntentControl";
import { PianoKeyboard } from "./components/PianoKeyboard";
import { StatusCopy } from "./components/StatusCopy";
import type { KeyboardLayout } from "./domain/keyboardMap";
import { useDialogueSession } from "./session/useDialogueSession";
import { usePianoDemo } from "./session/usePianoDemo";
import { modelBytes } from "./model/modelCache";
import { variants, type ModelVariant } from "./model/variants";

export function App() {
  const [layout, setLayout] = useState<KeyboardLayout>("floating");
  const [showLabels, setShowLabels] = useState(true);
  const dialogue = useDialogueSession(layout);
  const demo = usePianoDemo(dialogue.noteOn, dialogue.noteOff);
  const { state, midi } = dialogue;
  const model = dialogue.modelState;
  const preparing = dialogue.onDevice && (model.phase === "downloading" || model.phase === "loading");
  const cached = model.bytes === modelBytes;
  const mb = (bytes: number) => Math.round(bytes / 1_000_000);
  let modelHint = "";
  if (dialogue.onDevice) {
    if (model.phase === "error") modelHint = model.message;
    else if (model.phase === "loading") modelHint = "正在载入本机模型…";
    else if (model.phase === "downloading") modelHint = `已下载 ${mb(model.bytes)} / ${mb(modelBytes)} MB`;
    else if (cached) modelHint = "模型已缓存";
    else if (model.bytes) modelHint = `下载可继续 · ${Math.floor(100 * model.bytes / modelBytes)}%`;
    else modelHint = `首次下载约 ${mb(modelBytes)} MB`;
  }
  return <main className="studio">
    <Header feedback={dialogue.feedback} timbre={dialogue.timbre} onTimbre={dialogue.setTimbre}
      demoPlaying={demo.playing} onDemo={demo.playing ? demo.stop : demo.start}>
      <label className="setting-row"><span>键位标记</span>
        <input className="switch" type="checkbox" checked={showLabels} onChange={(event) => setShowLabels(event.target.checked)} />
      </label>
      <label className="setting-row"><span>延音踏板</span>
        <input className="switch" type="checkbox" checked={dialogue.sustain} onChange={(event) => dialogue.setSustain(event.target.checked)} />
      </label>
      <label className="setting-row"><span>电脑键位</span>
        <select value={layout} onChange={(event) => setLayout(event.target.value as KeyboardLayout)}>
          <option value="floating">双八度 A–N</option><option value="three-row">三行 Q / A / Z</option>
        </select>
      </label>
      <IntentControl value={state.requestedIntent} onChange={dialogue.setIntent} />
      <div className="setting-row">
        <span>三角钢琴采样</span>
        <a href="/piano/grand/credits.txt" target="_blank" rel="noreferrer">Alexander Holm · CC BY 3.0</a>
      </div>
      {dialogue.onDevice && <div className="setting-row">
        <span>本机 AI 模型</span>
        <button type="button" className="model-download" disabled={cached || preparing}
          onClick={() => { void dialogue.browserModel.download().catch(() => {}); }}>
          {cached ? "已下载" : preparing ? "下载中…" : model.bytes ? "继续下载模型" : "下载模型"}
        </button>
      </div>}
      <DevicePicker supported={midi.supported} status={midi.status} devices={midi.inputs} selectedId={midi.selectedId}
        onConnect={midi.connect} onSelect={midi.select} />
    </Header>
    <PianoKeyboard layout={layout} showLabels={showLabels} feedback={dialogue.feedback}
      onNoteOn={dialogue.noteOn} onNoteOff={dialogue.noteOff}>
      {/* Keep the three mutually exclusive choices beside the instrument, with one primary session action. */}
      {dialogue.onDevice && <div className="model-picker" role="radiogroup" aria-label="接句模型">
        <span className="model-label" aria-hidden="true">接句模型</span>
        <div className="model-options">
          {(Object.keys(variants) as ModelVariant[]).map(id => <label key={id}>
            <input type="radio" name="reply-model" value={id} checked={dialogue.variant === id}
              onChange={() => dialogue.selectVariant(id)} />
            <span>{variants[id].label}</span>
          </label>)}
        </div>
      </div>}
      <div className="dialogue-actions">
      <StatusCopy phase={state.phase} armed={state.armed} engineStatus={dialogue.engineStatus} modelHint={modelHint}
        usedFallback={dialogue.usedFallback} onSkip={dialogue.skip} />
      {dialogue.canReplay && <button className="replay-button" type="button"
        title="用当前模型、相同乐句和随机种子再答一次" onClick={dialogue.replay}>重答上句</button>}
      <button className="session-button" type="button" aria-pressed={state.armed} onClick={() => {
        demo.stop();
        if (state.armed || preparing) dialogue.stop();
        else void dialogue.arm();
      }}>{state.armed ? "结束对话" : preparing ? "取消" : "开启 AI 对话"}</button>
      </div>
    </PianoKeyboard>
    {dialogue.audioError && <p className="audio-error" role="alert">{dialogue.audioError}</p>}
  </main>;
}
