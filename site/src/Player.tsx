import { Show, createSignal, onSettled } from "solid-js";
import {
  SKIP_SECONDS,
  clamp,
  formatTime,
  fractionAt,
  nextSpeed,
  seekTarget,
} from "./player";
import styles from "./Player.module.css";

const HIDE_AFTER_MS = 2500;
const FLASH_MS = 500;

interface PlayerProps {
  src: string;
  poster: string;
  label: string;
}

/**
 * A reel player: the picture is the button, one thin bar scrubs, and the
 * controls leave while it plays. The clips have no audio, so there is no volume.
 */
export function Player(props: PlayerProps) {
  let stage!: HTMLDivElement;
  let video!: HTMLVideoElement;
  let track!: HTMLDivElement;
  let hideTimer: number | undefined;
  let flashTimer: number | undefined;

  const [time, setTime] = createSignal(0);
  const [duration, setDuration] = createSignal(0);
  const [paused, setPaused] = createSignal(true);
  const [speed, setSpeed] = createSignal(1);
  const [awake, setAwake] = createSignal(true);
  const [scrubbing, setScrubbing] = createSignal(false);
  const [flash, setFlash] = createSignal<"play" | "pause" | null>(null);
  const [fullscreen, setFullscreen] = createSignal(false);
  const [hover, setHover] = createSignal<number | null>(null);

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const visible = () => paused() || awake() || scrubbing();
  const fraction = () => (duration() > 0 ? time() / duration() : 0);

  onSettled(() => {
    // Keys only reach a focused element, so the player takes focus when it opens.
    stage.focus({ preventScroll: true });
    // timeupdate fires about four times a second: too coarse for a smooth bar.
    let frame = requestAnimationFrame(function tick() {
      if (!scrubbing()) setTime(video.currentTime);
      frame = requestAnimationFrame(tick);
    });
    const onFullscreen = () => setFullscreen(document.fullscreenElement === stage);
    document.addEventListener("fullscreenchange", onFullscreen);
    return () => {
      cancelAnimationFrame(frame);
      clearTimeout(hideTimer);
      clearTimeout(flashTimer);
      document.removeEventListener("fullscreenchange", onFullscreen);
    };
  });

  function wake() {
    setAwake(true);
    clearTimeout(hideTimer);
    hideTimer = window.setTimeout(() => setAwake(false), HIDE_AFTER_MS);
  }

  function toggle() {
    if (video.paused) {
      void video.play();
      setFlash("play");
    } else {
      video.pause();
      setFlash("pause");
    }
    clearTimeout(flashTimer);
    flashTimer = window.setTimeout(() => setFlash(null), FLASH_MS);
  }

  function seek(to: number) {
    video.currentTime = clamp(to, 0, duration());
    setTime(video.currentTime);
  }

  function cycleSpeed() {
    const next = nextSpeed(speed());
    video.playbackRate = next;
    setSpeed(next);
  }

  function toggleFullscreen() {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void stage.requestFullscreen?.();
  }

  function hoverAt(event: PointerEvent) {
    if (event.pointerType !== "mouse") return;
    const box = track.getBoundingClientRect();
    setHover(fractionAt(event.clientX, box.left, box.width));
  }

  function scrubTo(event: PointerEvent) {
    const box = track.getBoundingClientRect();
    seek(fractionAt(event.clientX, box.left, box.width) * duration());
  }

  function onKeyDown(event: KeyboardEvent) {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    wake();
    if (event.key === " " || event.key === "k") {
      // A focused button handles its own space.
      if ((event.target as HTMLElement).tagName === "BUTTON" && event.key === " ") return;
      event.preventDefault();
      toggle();
      return;
    }
    if (event.key === "f") {
      toggleFullscreen();
      return;
    }
    const target = seekTarget(event.key, video.currentTime, duration(), video.paused);
    if (target !== undefined) {
      event.preventDefault();
      seek(target);
    }
  }

  return (
    <div
      ref={stage}
      class={styles.stage}
      data-awake={visible()}
      tabindex="0"
      role="group"
      aria-label={props.label}
      onFocusIn={wake}
      onPointerMove={wake}
      onPointerDown={(event) => {
        wake();
        if (!(event.target as HTMLElement).closest("button, [role=slider]")) stage.focus({ preventScroll: true });
      }}
      onKeyDown={onKeyDown}
    >
      <video
        ref={video}
        class={styles.video}
        src={props.src}
        poster={props.poster}
        aria-label={props.label}
        autoplay={!reducedMotion}
        muted
        loop
        playsinline
        onClick={toggle}
        onLoadedMetadata={() => setDuration(video.duration)}
        onPlay={() => setPaused(false)}
        onPause={() => setPaused(true)}
      />
      <Show when={flash()}>
        {(kind) => (
          <span class={styles.flash} aria-hidden="true">
            {kind() === "play" ? "▶" : "❚❚"}
          </span>
        )}
      </Show>
      <Show when={paused() && !flash()}>
        <button class={styles.bigPlay} onClick={toggle} aria-label="Reproducir">
          ▶
        </button>
      </Show>
      <div class={styles.mini} aria-hidden="true">
        <div class={styles.miniFill} style={{ transform: `scaleX(${fraction()})` }} />
      </div>
      <div class={styles.controls}>
        <div
          ref={track}
          class={styles.track}
          role="slider"
          tabindex="0"
          aria-label="Posición"
          aria-valuemin="0"
          aria-valuemax={Math.round(duration())}
          aria-valuenow={Math.round(time())}
          aria-valuetext={`${formatTime(time())} de ${formatTime(duration())}`}
          onPointerDown={(event) => {
            track.setPointerCapture(event.pointerId);
            setScrubbing(true);
            scrubTo(event);
          }}
          onPointerMove={(event) => {
            hoverAt(event);
            if (scrubbing()) scrubTo(event);
          }}
          onPointerLeave={() => setHover(null)}
          onPointerUp={() => setScrubbing(false)}
          onPointerCancel={() => setScrubbing(false)}
        >
          <div class={styles.fill} style={{ transform: `scaleX(${fraction()})` }} />
          <div class={styles.thumb} style={{ left: `${fraction() * 100}%` }} />
          <Show when={hover() !== null}>
            <span class={styles.preview} style={{ left: `${(hover() ?? 0) * 100}%` }}>
              {formatTime((hover() ?? 0) * duration())}
            </span>
          </Show>
        </div>
        <div class={styles.row}>
          <button
            class={styles.button}
            onClick={toggle}
            aria-label={paused() ? "Reproducir" : "Pausar"}
          >
            {paused() ? "▶" : "❚❚"}
          </button>
          <span class={styles.clock}>
            {formatTime(time())} / {formatTime(duration())}
          </span>
          <button
            class={styles.button}
            onClick={cycleSpeed}
            aria-label={`Velocidad ${speed()}x`}
            title="Velocidad"
          >
            {speed()}x
          </button>
          <button
            class={styles.button}
            onClick={toggleFullscreen}
            aria-label={fullscreen() ? "Salir de pantalla completa" : "Pantalla completa"}
          >
            {fullscreen() ? "⤡" : "⤢"}
          </button>
        </div>
        <Show when={paused()}>
          <span class={styles.hint}>
            , . avanza un cuadro · ← → saltan {SKIP_SECONDS} s
          </span>
        </Show>
      </div>
    </div>
  );
}
