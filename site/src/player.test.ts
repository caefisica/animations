import { describe, expect, it } from "vitest";
import { formatTime, fractionAt, nextSpeed, seekTarget } from "./player";

describe("formatTime", () => {
  it("shows minutes and padded seconds", () => {
    expect(formatTime(7.9)).toBe("0:07");
    expect(formatTime(65)).toBe("1:05");
    expect(formatTime(-3)).toBe("0:00");
  });
});

describe("fractionAt", () => {
  it("maps a pointer to the track and stays inside it", () => {
    expect(fractionAt(150, 100, 200)).toBe(0.25);
    expect(fractionAt(50, 100, 200)).toBe(0);
    expect(fractionAt(900, 100, 200)).toBe(1);
    expect(fractionAt(5, 0, 0)).toBe(0);
  });
});

describe("nextSpeed", () => {
  it("cycles slow, normal, fast", () => {
    expect([0.5, 1, 2].map(nextSpeed)).toEqual([1, 2, 0.5]);
  });
});

describe("seekTarget", () => {
  it("skips two seconds and stays in the video", () => {
    expect(seekTarget("ArrowRight", 5, 24, false)).toBe(7);
    expect(seekTarget("ArrowLeft", 1, 24, false)).toBe(0);
    expect(seekTarget("ArrowRight", 23, 24, false)).toBe(24);
  });
  it("steps one frame only while paused", () => {
    expect(seekTarget(".", 1, 24, true)).toBeCloseTo(1 + 1 / 30);
    expect(seekTarget(".", 1, 24, false)).toBeUndefined();
  });
  it("jumps to a tenth of the video on a digit", () => {
    expect(seekTarget("5", 0, 20, false)).toBe(10);
  });
  it("ignores other keys", () => {
    expect(seekTarget("a", 3, 24, false)).toBeUndefined();
  });
});
