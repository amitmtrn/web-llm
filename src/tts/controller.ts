/**
 * UI-thread side of text-to-speech: owns the TTS worker and the Web Audio playback
 * queue, and exposes a small view the message list renders from.
 */
import { applyProgress, EMPTY_PROGRESS, overallProgress, type OverallProgress, type ProgressState } from '../progress';
import { concatAudio, PlaybackClock, ReorderBuffer } from './playback';
import type { TtsStage, TtsToUi, UiToTts } from './protocol';
import { cleanForSpeech, splitSentences } from './text';

/** `model`: the downloaded Hebrew voice (default). `system`: the browser's own speech synthesis. */
export type TtsEngine = 'model' | 'system';
export type TtsPhase = 'idle' | 'downloading' | 'initializing' | 'synthesizing' | 'playing';

export interface TtsView {
  /** The message being spoken (its index in the conversation), if any. */
  key: number | null;
  phase: TtsPhase;
  /** Download progress while `phase` is 'downloading'. */
  progress: OverallProgress | null;
  /** The last failure, shown next to the message it belongs to. */
  error: { key: number; message: string } | null;
}

interface AudioChunk {
  sampleRate: number;
  samples: Float32Array;
}

declare global {
  interface Window {
    webkitAudioContext?: typeof AudioContext;
    /** Debug aid: the complete audio of the last message spoken with the voice model. */
    __ttsLastAudio?: { sampleRate: number; samples: Float32Array };
  }
}

const IDLE: TtsView = { key: null, phase: 'idle', progress: null, error: null };

/** The browser's Hebrew speech-synthesis voice, if it has one. */
export function hebrewSystemVoice(): SpeechSynthesisVoice | null {
  if (typeof speechSynthesis === 'undefined') return null;
  return speechSynthesis.getVoices().find((voice) => /^(he|iw)\b/i.test(voice.lang)) ?? null;
}

function describeFailure(stage: TtsStage, message: string): string {
  switch (stage) {
    case 'download':
      return `${message}. Check your connection and try again.`;
    case 'load':
      return `${message}. The device may be out of memory; try again.`;
    case 'synthesize':
      return `Speech synthesis failed: ${message}`;
  }
}

export class TtsController {
  view: TtsView = IDLE;

  private worker: Worker | null = null;
  private audio: AudioContext | null = null;
  /** Bumped for every request and every stop; anything carrying an older id is stale. */
  private requestId = 0;
  private progress: ProgressState = EMPTY_PROGRESS;
  private order = new ReorderBuffer<AudioChunk>();
  private readonly clock = new PlaybackClock();
  private readonly sources = new Set<AudioBufferSourceNode>();
  private chunks: AudioChunk[] = [];
  private synthesisDone = false;
  /** Kept referenced while speaking: Chrome drops `onend` for garbage-collected utterances. */
  private utterances: SpeechSynthesisUtterance[] = [];

  constructor(private readonly onChange: () => void) {}

  isActive(key: number): boolean {
    return this.view.key === key && this.view.phase !== 'idle';
  }

  /**
   * Play / stop for one message. Must be called from the click handler itself:
   * Safari only lets audio start from a user gesture.
   */
  toggle(key: number, text: string, engine: TtsEngine): void {
    const wasActive = this.isActive(key);
    this.stop();
    if (wasActive) return;
    this.setView({ key, phase: 'synthesizing', progress: null, error: null });
    if (engine === 'system' && hebrewSystemVoice()) this.speakWithSystemVoice(key, text);
    else this.speakWithModel(key, text);
  }

  /** Stops speech and clears any error. */
  stop(): void {
    this.requestId++;
    this.worker?.postMessage({ type: 'cancel' } satisfies UiToTts);
    for (const source of this.sources) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // not started yet
      }
      source.disconnect();
    }
    this.sources.clear();
    if (this.utterances.length > 0) {
      this.utterances = [];
      speechSynthesis.cancel();
    }
    this.setView(IDLE);
  }

  private setView(view: TtsView): void {
    this.view = view;
    this.onChange();
  }

  private fail(key: number, message: string): void {
    this.stop();
    this.setView({ ...IDLE, error: { key, message } });
  }

  private finish(): void {
    this.requestId++;
    this.utterances = [];
    this.setView(IDLE);
  }

  // -------------------------------------------------------------------------
  // Voice model (worker + Web Audio)
  // -------------------------------------------------------------------------

  private speakWithModel(key: number, text: string): void {
    let context: AudioContext;
    try {
      const AudioContextClass = window.AudioContext ?? window.webkitAudioContext;
      if (!AudioContextClass) throw new Error('Web Audio is not supported');
      context = this.audio ??= new AudioContextClass();
    } catch (error) {
      this.fail(key, `Audio playback is not available: ${error instanceof Error ? error.message : String(error)}`);
      return;
    }

    const id = ++this.requestId;
    if (context.state !== 'running') {
      context.resume().catch((error: unknown) => {
        if (id === this.requestId) this.fail(key, `Could not start audio playback: ${String(error)}`);
      });
    }

    this.progress = EMPTY_PROGRESS;
    this.order = new ReorderBuffer();
    this.clock.reset();
    this.chunks = [];
    this.synthesisDone = false;
    this.ensureWorker().postMessage({ type: 'speak', id, text } satisfies UiToTts);
  }

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.addEventListener('message', (event: MessageEvent<TtsToUi>) => {
      if (worker === this.worker) this.handleMessage(event.data);
    });
    worker.addEventListener('error', (event) => {
      if (worker !== this.worker) return;
      // Start from a fresh worker next time.
      worker.terminate();
      this.worker = null;
      const key = this.view.key;
      if (key !== null) this.fail(key, `The speech worker crashed: ${event.message || 'unknown error'}`);
    });
    this.worker = worker;
    return worker;
  }

  private handleMessage(message: TtsToUi): void {
    const key = this.view.key;
    if (message.id !== this.requestId || key === null) return; // stale
    switch (message.type) {
      case 'phase':
        // Once audio is playing, later sentences synthesizing in the background are not news.
        if (message.phase === 'synthesizing' && this.view.phase === 'playing') break;
        this.setView({ ...this.view, phase: message.phase, progress: overallProgress(this.progress) });
        break;
      case 'progress':
        this.progress = applyProgress(this.progress, {
          file: message.file,
          status: 'progress',
          loaded: message.loaded,
          total: message.total,
        });
        this.setView({ ...this.view, progress: overallProgress(this.progress) });
        break;
      case 'audio':
        try {
          for (const chunk of this.order.push(message.index, message)) this.play(chunk);
        } catch (error) {
          this.fail(key, `Audio playback failed: ${error instanceof Error ? error.message : String(error)}`);
        }
        break;
      case 'done':
        this.synthesisDone = true;
        if (this.chunks.length > 0) {
          window.__ttsLastAudio = {
            sampleRate: this.chunks[0]!.sampleRate,
            samples: concatAudio(this.chunks.map((chunk) => chunk.samples)),
          };
        }
        this.finishIfPlayedOut();
        break;
      case 'error':
        this.fail(key, describeFailure(message.stage, message.message));
        break;
    }
  }

  /** Schedules one sentence right after the previous one on the audio clock. */
  private play(chunk: AudioChunk): void {
    const context = this.audio;
    if (!context || chunk.samples.length === 0) return;
    this.chunks.push(chunk);
    const buffer = context.createBuffer(1, chunk.samples.length, chunk.sampleRate);
    buffer.getChannelData(0).set(chunk.samples);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.onended = () => {
      this.sources.delete(source);
      source.disconnect();
      this.finishIfPlayedOut();
    };
    this.sources.add(source);
    source.start(this.clock.schedule(context.currentTime, buffer.duration));
    if (this.view.phase !== 'playing') this.setView({ ...this.view, phase: 'playing', progress: null });
  }

  private finishIfPlayedOut(): void {
    if (this.synthesisDone && this.sources.size === 0) this.finish();
  }

  // -------------------------------------------------------------------------
  // System voice (speechSynthesis)
  // -------------------------------------------------------------------------

  private speakWithSystemVoice(key: number, text: string): void {
    const voice = hebrewSystemVoice();
    const sentences = splitSentences(cleanForSpeech(text));
    if (!voice || sentences.length === 0) {
      this.finish();
      return;
    }
    const id = ++this.requestId;
    speechSynthesis.cancel();
    // One utterance per sentence: some browsers cut very long utterances short.
    this.utterances = sentences.map((sentence, index) => {
      const utterance = new SpeechSynthesisUtterance(sentence);
      utterance.voice = voice;
      utterance.lang = voice.lang;
      utterance.onerror = (event) => {
        if (id !== this.requestId || event.error === 'canceled' || event.error === 'interrupted') return;
        this.fail(key, `The system voice failed: ${event.error}`);
      };
      if (index === sentences.length - 1) {
        utterance.onend = () => {
          if (id === this.requestId) this.finish();
        };
      }
      return utterance;
    });
    for (const utterance of this.utterances) speechSynthesis.speak(utterance);
    this.setView({ ...this.view, phase: 'playing' });
  }
}
