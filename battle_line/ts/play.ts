import { load, settings } from "./cli.ts";
import { match } from "./match.ts";
const { a, b, options } = settings();
console.log(
  JSON.stringify(await match([await load(a), await load(b)], options)),
);
