const assert = require("node:assert/strict");
const { chatStream } = require("../../serve/web/chat.js");
const id = "b".repeat(32);
const frame = s => "data: " + JSON.stringify({ text: s }) + "\n\n";
const end = "data: [DONE]\n\n";
const noop = () => {};
const received = [];
let posts = [];
const sample = { messages: ["one"] };
const stream = (controller, state, status = noop) => chatStream("test", {}, sample, controller.signal,
  state, d => received.push(d.text), noop, status);

(async () => {
  const part = Buffer.from(frame("✓")).subarray(0, -5);
  global.fetch = async (_, options) => {
    posts.push(JSON.parse(options.body));
    if (posts.length === 1) return new Response(Buffer.concat([Buffer.from(frame("first")), part]));
    if (posts.length === 2) throw new TypeError("Load failed");
    return new Response(frame("✓") + end);
  };
  await stream(new AbortController(), { id, cursor: 0 });
  assert.deepEqual(received, ["first", "✓"]);
  assert.deepEqual(posts.map(p => p.basalt_replay.cursor), [0, 1, 1]);
  assert.deepEqual(posts.map(p => p.basalt_replay.action), ["start", "resume", "resume"]);
  assert.equal(posts.filter(p => p.messages).length, 1);
  await stream(new AbortController(), { id, cursor: 17, resume: true });
  assert.deepEqual(posts.at(-1), { basalt_replay: { id, cursor: 17, action: "resume" } });
  global.fetch = async () => new Response(JSON.stringify({error:{message:"expired"}}), {status:410});
  await assert.rejects(stream(new AbortController(), { id, cursor: 3, resume: true }), /expired/);
  const c = new AbortController();
  posts = [];
  global.fetch = async (_, options) => {
    posts.push(JSON.parse(options.body).basalt_replay.action);
    throw new TypeError("Load failed");
  };
  await assert.rejects(stream(c, { id, cursor: 0 }, waiting => { if (waiting) setTimeout(() => c.abort(), 5); }),
    { name: "AbortError" });
  assert.deepEqual(posts, ["start", "cancel"]);
  console.log("PASS torn frame, network failure, reload, expiry, explicit stop");
})().catch(err => { console.error(err); process.exitCode = 1; });
