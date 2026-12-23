import { createActor, fromPromise, setup, assign, toPromise } from "xstate";
import { Environment } from "./env.ts";
import type {
  Observation,
  Options,
  Pair,
  Player,
  Plugin,
  Result,
  State,
  PolicyName,
} from "./types.ts";

export function builtin(name: PolicyName): Plugin {
  return () => (d) => d.recommend(name);
}

export async function match(
  plugins: Pair<Plugin>,
  options: Options = {},
): Promise<Result> {
  const players: Pair<Player> = [plugins[0](0), plugins[1](1)];
  const env = new Environment();
  const machine = setup({
    types: {} as { context: { state?: State; index: number }; output: Result },
    actors: {
      reset: fromPromise(() => env.reset(options)),
      decide: fromPromise(async ({ input }: { input: Observation }) =>
        players[input.view.player](env.decision(input)),
      ),
      step: fromPromise(({ input }: { input: number }) => env.step(input)),
    },
  }).createMachine({
    id: "battleLine",
    initial: "dealing",
    context: { index: -1 },
    states: {
      dealing: {
        invoke: {
          src: "reset",
          onDone: {
            target: "observe",
            actions: assign({ state: ({ event }) => event.output }),
          },
        },
      },
      observe: {
        always: [
          {
            guard: ({ context }) => context.state?.done === true,
            target: "finished",
          },
          { target: "choosing" },
        ],
      },
      choosing: {
        invoke: {
          src: "decide",
          input: ({ context }) => context.state as Observation,
          onDone: {
            target: "applying",
            actions: assign({ index: ({ event }) => event.output }),
          },
        },
      },
      applying: {
        invoke: {
          src: "step",
          input: ({ context }) => context.index,
          onDone: {
            target: "observe",
            actions: assign({ state: ({ event }) => event.output }),
          },
        },
      },
      finished: { type: "final" },
    },
    output: ({ context }) => context.state as Result,
  });
  const actor = createActor(machine);
  try {
    const result = toPromise(actor);
    actor.start();
    return await result;
  } finally {
    actor.stop();
    env.close();
  }
}
