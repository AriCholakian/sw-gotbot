// src/server/headless/seededRandom.ts
//
// Seedable Math.random for headless runs, so a (seed, bots) pair always
// produces the identical game: needed for regression-testing engine changes
// and for reproducing RL episodes.
//
// IMPORTANT: import this module before anything that loads lodash. lodash keeps
// its own reference to Math.random when it is first loaded, so Math.random has
// to be replaced by our delegating wrapper before that happens. Entry points
// (evaluate.ts, exportGame.ts, determinism.ts, ...) import it first.
// `assertSeedingWorks()` checks this at runtime.

const nativeRandom = Math.random;
let current: () => number = nativeRandom;
let traceHook: ((value: number) => void) | null = null;
Math.random = () => {
    const v = current();
    if (traceHook) traceHook(v);
    return v;
};

/** Debugging aid: observe every Math.random draw (including lodash's). */
export function setRandomTraceHook(hook: ((value: number) => void) | null): void {
    traceHook = hook;
}

/** Small, fast 32-bit PRNG (mulberry32). */
export function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/**
 * Run `fn` with all game randomness seeded; unseeded (native) when seed is
 * undefined. Covers Math.random (bots, lodash) and crypto.randomBytes, which
 * the engine's randomInt/shuffleInPlace/popRandom use for decks and draws.
 */
export function withSeed<T>(seed: number | undefined, fn: () => T): T {
    if (seed === undefined) return fn();
    return withRng(mulberry32(seed), fn);
}

/**
 * Like withSeed, but with a caller-owned generator whose state persists across
 * calls: an RL environment that is stepped many times (interleaved with other
 * environments) keeps one stream per game, so whole episodes are reproducible.
 */
export function withRng<T>(rng: () => number, fn: () => T): T {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const crypto = require("crypto");
    const previous = current;
    const previousRandomBytes = crypto.randomBytes;
    current = rng;
    crypto.randomBytes = (size: number, callback?: unknown) => {
        if (callback) throw new Error("seeded randomBytes only supports the synchronous form");
        const buf = Buffer.alloc(size);
        for (let i = 0; i < size; i++) buf[i] = Math.floor(rng() * 256);
        return buf;
    };
    try {
        return fn();
    } finally {
        current = previous;
        crypto.randomBytes = previousRandomBytes;
    }
}

/** Throws if lodash was loaded before this module (its randomness would ignore seeds). */
export function assertSeedingWorks(): void {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const _ = require("lodash");
    const draw = () => withSeed(12345, () => [_.random(0, 1e9), _.shuffle([1, 2, 3, 4, 5, 6, 7, 8]).join("")]);
    if (JSON.stringify(draw()) !== JSON.stringify(draw())) {
        throw new Error("seededRandom was imported after lodash: import it first in the entry point");
    }
}
