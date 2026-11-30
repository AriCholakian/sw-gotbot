// src/server/headless/mobxShim.ts
//
// No-op stand-in for MobX in headless runs (see headlessRuntime.ts). MobX
// makes game state reactive for the web client; a headless game has no UI,
// but every observable read/write still pays for change tracking.
//
// The engine (src/common, src/utils, src/server) only uses these three:
//   @observable on fields  -> plain field
//   @computed on getters   -> plain getter
//   runInAction(fn)        -> fn()
// With legacy (experimentalDecorators) decorators, a decorator that returns
// undefined leaves the field/getter exactly as declared.
//
// Behavioural difference to be aware of: MobX stores an observable *copy* when
// an array/plain object is assigned to an observable field or BetterMap, the
// shim stores the reference. determinism.ts compares shim vs real MobX runs.

export function observable(..._args: unknown[]): void {
    return undefined;
}

export function computed(..._args: unknown[]): void {
    return undefined;
}

export function runInAction<T>(fn: () => T): T {
    return fn();
}
