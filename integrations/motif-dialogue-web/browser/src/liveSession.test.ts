import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { LiveSession } from "../../../../live-ui/session";
import type { BrowserModel } from "./model/BrowserModel";
import type { ScheduledNote } from "./domain/types";

beforeEach(() => { vi.useFakeTimers({toFake:["performance","setTimeout","clearTimeout"]}); });
afterEach(() => { vi.useRealTimers(); });
const advance = (ms: number) => vi.advanceTimersByTimeAsync(ms);

function setup() {
  const played: [number, number][] = [];
  const cancel = vi.fn(), release = vi.fn(), status = vi.fn(), failure = vi.fn();
  const generate = vi.fn<BrowserModel["generate"]>(async (_, signal, emit) => {
    if (signal.aborted) throw Error("cancelled");
    const base = { midi: 48, velocity: 65, start: 0, duration: .15 };
    emit(base);
    emit({...base, midi: 55}, {intervalMs: 200, decodeMs: 9});
    emit({...base, midi: 67, start: .2}, {intervalMs: 0, decodeMs: 7});
    return {engine:"controlled_amt", engineStatus:"ready", fallbackReason:null};
  });
  function play(note: ScheduledNote) {
    played.push([note.midi, performance.now()]);
    return {cancel, release};
  }
  const session = new LiveSession({generate, prime: vi.fn()}, {play, status, changed: vi.fn(), failure});
  session.delayMs = 400;
  return {session, generate, played, cancel, release, failure, status};
}

it("waits for both hands, retains each velocity and plays a chord at one onset", async () => {
  const {session, generate, played} = setup();
  session.down(1, 45, 53);
  session.down(2, 52, 72);
  session.down("right", 74, 105);
  await advance(120);
  session.up("right");
  session.up(2);
  await advance(600);
  expect(generate).not.toHaveBeenCalled();
  session.up(1);
  await advance(395);
  expect(generate.mock.calls[0][0].map(n => [n.midi,n.velocity]).sort()).toEqual([[45,53],[52,72],[74,105]]);
  expect(played).toHaveLength(0);
  await advance(10);
  expect(played.map(([p]) => p)).toEqual([48,55]);
  expect(played[0][1]).toEqual(played[1][1]);
});

it("extends an unfinished call and cancels speculative output before the first audible note", async () => {
  const {session, generate, played} = setup();
  session.down(1, 60, 80);
  session.down(2, 67, 85);
  await advance(200);
  session.up(1);
  session.up(2);
  await advance(130);
  session.down(3, 76, 90);
  expect(generate.mock.calls[0][1].aborted).toBe(true);
  await advance(700);
  expect(played).toHaveLength(0);
  session.up(3);
  await advance(420);
  expect(generate.mock.calls[1][0].map(n => n.midi)).toEqual([60,67,76]);
  expect(played).toHaveLength(2);
});

const demo = [60,64,67].map(midi => ({midi, start: 0, end: .3, velocity: 81}));

it("holds model switching until the first audible note commits the new call", async () => {
  const {session, played} = setup();
  session.submit(demo);
  await advance(1600);
  expect(session.canReplay).toBe(true);
  session.down(1, 48, 60);
  session.down(2, 67, 90);
  await advance(100);
  session.up(1);
  session.up(2);
  expect(session.canSelect).toBe(false);
  await advance(300);
  expect(played).toHaveLength(3);
  expect(session.canSelect || session.canReplay).toBe(false);
  await advance(110);
  expect(session.canSelect && session.canReplay).toBe(true);
  session.replay();
  expect(session.canSelect).toBe(false);
  session.stop();
  expect(session.canSelect).toBe(true);
});

it("reuses the same call and seed on a model switch and cancels the old voices", async () => {
  const {session, generate, cancel, played} = setup();
  session.submit(demo);
  await advance(750);
  expect(session.canReplay).toBe(true);
  session.select("jazz");
  expect(cancel).toHaveBeenCalledTimes(2);
  expect(session.canLoop).toBe(false);
  session.replay();
  await advance(1000);
  const [a,b] = generate.mock.calls;
  expect(b[0]).toEqual(a[0]);
  expect(a[3].variant).toBe("peer");
  expect(b[3]).toEqual({seed:a[3].seed, variant:"jazz"});
  expect(played.map(([p])=>p)).toEqual([48,55,48,55,67]);
});

it("loops the actual performance without sampling again and silences all timers on stop", async () => {
  const {session, generate, played} = setup();
  session.submit(demo);
  await advance(1600);
  session.toggleLoop();
  await advance(900);
  expect(played.length).toBeGreaterThan(6);
  expect(generate).toHaveBeenCalledTimes(1);
  session.stop();
  const count = played.length;
  await advance(3000);
  expect(played).toHaveLength(count);
  expect(session.canReplay || session.canLoop || session.busy).toBe(false);
});

it("never plays a substitute reply on model initialization failure", async () => {
  const {session, generate, failure, played} = setup();
  generate.mockRejectedValueOnce(Error("Model not available"));
  session.submit(demo);
  await advance(1600);
  expect(played).toEqual([]);
  expect(failure).toHaveBeenCalledWith("Model not available");
});
