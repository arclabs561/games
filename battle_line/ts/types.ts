export type Seat = 0 | 1;
export type Owner = Seat | -1;
export type Pair<T> = readonly [T, T];
export type Troop =
  `${"R" | "B" | "G" | "Y" | "O" | "P"}${1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10}`;
export type Tactic =
  | "Alexander"
  | "Darius"
  | "Cavalry"
  | "Shields"
  | "Fog"
  | "Mud"
  | "Scout"
  | "Redeploy"
  | "Deserter"
  | "Traitor";
export type Card = Troop | Tactic;
export type Phase = "play" | "claim" | "draw" | "scout" | "return";
export type Pile = "troop" | "tactic";
export type Index = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;
export type Line<T> = readonly [T, T, T, T, T, T, T, T, T];
type Action<
  C extends string,
  T extends Index | -1 = -1,
  S extends Index | -1 = -1,
  U extends Card | "" = "",
> = {
  readonly card: C;
  readonly target: T;
  readonly source: S;
  readonly subject: U;
};
export type Play =
  | Action<Exclude<Card, "Scout" | "Redeploy" | "Deserter" | "Traitor">, Index>
  | Action<"Scout" | "pass">
  | Action<"Redeploy", Index | -1, Index, Card>
  | Action<"Deserter", -1, Index, Card>
  | Action<"Traitor", Index, Index, Troop>;
export type Claim = Action<"claim", Index> | Action<"done">;
export type Draw = Action<Pile>;
export type Return = Action<Card>;
export type Move = Play | Claim | Draw | Return;
export interface Flag {
  readonly sides: Pair<readonly Card[]>;
  readonly environment: readonly ("Mud" | "Fog")[];
  readonly owner: Owner;
}
export interface Event {
  readonly turn: number;
  readonly player: Seat;
  readonly phase: Phase;
  /** Scout returns identify the pile only. */
  readonly move: Move;
}
export interface View {
  readonly player: Seat;
  readonly turn: number;
  readonly phase: Phase;
  readonly hand: readonly Card[];
  readonly flags: Line<Flag>;
  readonly discards: readonly Card[];
  readonly played: Pair<number>;
  readonly leaders: Pair<boolean>;
  readonly counts: Pair<number>;
  readonly opponent_size: number;
  readonly advanced: boolean;
  readonly placements: readonly (readonly [Card, Seat, number])[];
  readonly history: readonly Event[];
  readonly tops: Pair<readonly Card[]>;
  readonly known: readonly Card[];
  readonly tactics: boolean;
  readonly remaining: number;
  readonly skip_draw: boolean;
}
export type PolicyName =
  | "greedy"
  | "short"
  | "sweep"
  | "witness"
  | "random"
  | "tactical"
  | "probabilistic"
  | "search"
  | "learned";
export interface Observation {
  readonly done: false;
  readonly view: View;
  readonly moves: readonly [Move, ...Move[]];
}
export interface Preview {
  readonly claims: readonly Index[];
  readonly replies: readonly Index[];
  readonly win: boolean;
  readonly danger: boolean;
}
export interface Decision extends Observation {
  plans(): Promise<Plans>;
  replies(): Promise<ReplyPlans>;
  /** One preview per legal play. No draws or hidden cards are simulated. */
  preview(): Promise<readonly Preview[]>;
  recommend(name: PolicyName): Promise<number>;
}
export interface Result {
  readonly done: true;
  readonly winner: Seat | null;
  readonly turns: number;
  readonly reason: "win" | "stall" | "limit";
  readonly flags: Line<Owner>;
}
export type State = Observation | Result;
export interface Options {
  seed?: number;
  advanced?: boolean;
  tactics?: boolean;
  limit?: number;
  budget?: number;
}
/** Return the index in this decision's moves. One factory call per seat per deal. */
export type Player = (decision: Decision) => number | Promise<number>;
export type Plugin = (seat: Seat) => Player;

export interface MatchEnvironment {
  reset(options?: Options): Promise<State>;
  step(index: number): Promise<State>;
  decision(state: Observation): Decision;
  close(): void;
}

/** Masks index the original hand. Exclude the played card before allocating. */
export type Finish = readonly [
  mask: number,
  category: number,
  sum: number,
  tactics: number,
  leaders: number,
];
export interface Position {
  readonly ours: readonly Card[];
  readonly theirs: readonly Card[];
  readonly size: 3 | 4;
  readonly fog: boolean;
  /** Opponent's best Troop completion excluding our hand and known deck tops. */
  readonly ceiling: readonly [number, number];
  readonly finishes: readonly Finish[];
}
export interface Option extends Preview {
  readonly line: Line<number>;
  readonly spent: number;
  readonly leader: boolean;
  readonly allowance: number;
}
export interface Plans {
  readonly table: readonly Position[];
  readonly options: readonly Option[];
}

export interface Risk {
  readonly flag: Index;
  readonly cards: readonly Tactic[];
  readonly chance: number;
}
export interface ReplyOption extends Option {
  readonly threat: boolean;
  readonly stop: number;
  readonly stoppers: readonly Tactic[];
  readonly risks: readonly Risk[];
}
export interface ReplyPosition extends Position {
  readonly last: readonly (readonly [
    rank: number,
    total: number,
    atLeast: number,
  ])[];
}
export interface ReplyPlans extends Plans {
  readonly table: readonly ReplyPosition[];

  readonly options: readonly ReplyOption[];
}
