// src/server/headless/headlessRuntime.ts
//
// Runtime setup for headless entry points. Import it FIRST, before anything
// that loads the engine or lodash:
//   1. Redirects `require("mobx")` to the no-op mobxShim (big speedup; the web
//      client and live server are unaffected). Set HEADLESS_REAL_MOBX=1 to keep
//      real MobX, e.g. to compare behaviour.
//   2. Installs the seedable Math.random (seededRandom.ts).
import Module = require("module");
import "./seededRandom";

export const usingRealMobx = process.env.HEADLESS_REAL_MOBX === "1";

if (!usingRealMobx) {
    const shimPath = require.resolve("./mobxShim");
    const mod = Module as unknown as { _resolveFilename: (request: string, ...rest: unknown[]) => string };
    const originalResolve = mod._resolveFilename;
    mod._resolveFilename = function (request: string, ...rest: unknown[]): string {
        if (request === "mobx") return shimPath;
        return originalResolve.call(this, request, ...rest);
    };
}
