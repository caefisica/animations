export const SPEEDS = [0.5, 1, 2] as const;
export const SKIP_SECONDS = 2;
export const FRAME_SECONDS = 1 / 30;

/** "0:07" for 7.4 s. Whole seconds, rounded down, like a player's clock. */
export function formatTime(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds));
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max);
}

/** Fraction (0 to 1) of a track that a pointer at `x` points to. */
export function fractionAt(x: number, left: number, width: number): number {
  return width > 0 ? clamp((x - left) / width, 0, 1) : 0;
}

export function nextSpeed(current: number): number {
  const index = SPEEDS.findIndex((speed) => speed === current);
  return SPEEDS[(index + 1) % SPEEDS.length];
}

/** The time a key moves the playhead to, or undefined for a key that does not seek. */
export function seekTarget(
  key: string,
  time: number,
  duration: number,
  paused: boolean,
): number | undefined {
  const target = (() => {
    switch (key) {
      case "ArrowLeft":
        return time - SKIP_SECONDS;
      case "ArrowRight":
        return time + SKIP_SECONDS;
      case ",":
        return paused ? time - FRAME_SECONDS : undefined;
      case ".":
        return paused ? time + FRAME_SECONDS : undefined;
      case "Home":
        return 0;
      case "End":
        return duration;
      default:
        return /^[0-9]$/.test(key) ? (Number(key) / 10) * duration : undefined;
    }
  })();
  return target === undefined ? undefined : clamp(target, 0, duration);
}
