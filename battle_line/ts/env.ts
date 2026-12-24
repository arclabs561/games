import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import type {
  Decision,
  Plans,
  ReplyPlans,
  Observation,
  Options,
  PolicyName,
  Preview,
  State,
  MatchEnvironment,
} from "./types.ts";

function freeze<T>(x: T): T {
  if (x && typeof x === "object") {
    for (const v of Object.values(x)) freeze(v);
    Object.freeze(x);
  }
  return x;
}

/** One persistent rules process per environment. Only Decision reaches a plugin. */
export class Environment implements MatchEnvironment {
  #child = spawn(
    process.env.PYTHON ?? "python3",
    ["-u", "-m", "battle_line.bridge"],
    {
      cwd: fileURLToPath(new URL("../../", import.meta.url)),
      stdio: ["pipe", "pipe", "inherit"],
    },
  );
  #lines = createInterface({ input: this.#child.stdout })[
    Symbol.asyncIterator
  ]();
  #state?: State;
  #closed = false;
  #error?: Error;
  #queue: Promise<unknown> = Promise.resolve();

  constructor() {
    this.#child.on("error", (e) => {
      this.#error = e;
    });
    this.#child.stdin.on("error", (e) => {
      this.#error = e;
    });
  }

  #request<T>(message: object): Promise<T> {
    const run = this.#queue.then(async () => {
      if (this.#closed) throw Error("Environment closed");
      if (this.#error) throw this.#error;
      this.#child.stdin.write(JSON.stringify(message) + "\n");
      const line = await this.#lines.next();
      if (line.done) throw this.#error ?? Error("Rules process exited");
      const reply = JSON.parse(line.value);
      if (reply.error) throw Error(reply.error);
      return freeze(reply.value as T);
    });
    this.#queue = run.catch(() => {});
    return run;
  }

  async reset(options: Options = {}): Promise<State> {
    const config = {
      seed: 0,
      advanced: false,
      tactics: true,
      limit: 200,
      budget: 8,
      ...options,
    };
    if (
      !Number.isSafeInteger(config.seed) ||
      ![config.limit, config.budget].every(
        (n) => Number.isSafeInteger(n) && n >= 1,
      )
    )
      throw RangeError(
        "Expected an integer seed and positive integer limit and budget",
      );
    this.#state = undefined;
    return (this.#state = await this.#request<State>({
      op: "reset",
      options: config,
    }));
  }

  decision(state: Observation): Decision {
    const check = () => {
      if (state !== this.#state) throw Error("Stale observation");
    };
    check();
    let previews: Promise<readonly Preview[]> | undefined;
    let replies: Promise<ReplyPlans> | undefined;
    let plans: Promise<Plans> | undefined;
    return Object.freeze({
      ...state,
      replies: () => {
        check();
        if (!state.view.advanced || state.view.phase !== "play")
          throw Error("Replies require advanced play");
        return (replies ??= this.#request<ReplyPlans>({ op: "replies" }));
      },
      plans: () => {
        check();
        if (state.view.phase !== "play")
          throw Error("Plans require play phase");
        return (plans ??= this.#request<Plans>({ op: "plans" }));
      },
      preview: () => {
        check();
        if (state.view.phase !== "play")
          throw Error("Preview requires play phase");
        return (previews ??= this.#request<readonly Preview[]>({
          op: "preview",
        }));
      },
      recommend: (name: PolicyName) => {
        check();
        return this.#request<number>({ op: "policy", name });
      },
    });
  }

  async step(index: number): Promise<State> {
    const s = this.#state;
    if (!s || s.done) throw Error("No active decision");
    if (!Number.isInteger(index) || index < 0 || index >= s.moves.length)
      throw RangeError("Illegal move index");
    this.#state = undefined;
    return (this.#state = await this.#request<State>({ op: "step", index }));
  }

  close() {
    this.#closed = true;
    this.#state = undefined;
    this.#child.stdin.end();
    this.#child.kill();
  }
}
