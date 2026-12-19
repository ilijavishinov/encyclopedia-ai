"""Model Context Protocol: a host, three small servers, and the messages between them.

The servers answer real JSON-RPC requests. The "model" follows a fixed plan. The last plot shows why
the 2026 revision dropped sessions: with several copies of a server, requests reach the wrong one.
"""
import json
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "bill"          # bill, free, add
REVISION = "2026-07-28"    # 2026-07-28 (stateless) or 2025-11-25 (with sessions)
COPIES = 1                 # copies of each server behind a load balancer
CONNECTED = ["calendar", "notes", "calculator"]
ASSISTANTS, SERVICES = 4, 6
SEED = 5

EVENTS = {"Friday": [("09:00", "10:00", "Team meeting"), ("18:30", "20:00", "Choir")]}
NOTES = ["Hotel Lindgren, Uppsala: 3 nights, 412 EUR in total, breakfast included.",
         "Ideas for the garden: more tomatoes."]


# --- the tools: ordinary functions ---------------------------------------
def calendar_list(day):
    return "; ".join(f"{a}-{b} {name}" for a, b, name in EVENTS.get(day, [])) or "no events"


def calendar_add(day, start, title, confirmed=None):
    clash = [e for e in EVENTS.get(day, []) if e[0] <= start < e[1]]
    if clash and confirmed is None:
        return {"ask": f"This overlaps with {clash[0][2]}. Add it anyway?"}
    return f"Added: {day} {start} {title}" if confirmed in (None, True) else "Not added."


def notes_search(query):
    return "\n".join(n for n in NOTES if query.lower() in n.lower()) or "nothing found"


def calc(expression):
    a, op, b = re.fullmatch(r"([\d.]+) ([*/+-]) ([\d.]+)", expression).groups()
    a, b = float(a), float(b)
    return f"{ {'*': a * b, '+': a + b, '-': a - b, '/': a / b if b else np.nan}[op]:.6g}"


TOOLS = {   # server: {function: (description, argument names)}
    "calendar": {calendar_list: ("List the events of one day with start and end time.", ["day"]),
                 calendar_add: ("Add an event. Asks the user before it creates an overlap.",
                                ["day", "start", "title"])},
    "notes": {notes_search: ("Search the user's notes for a word and return matching notes.", ["query"])},
    "calculator": {calc: ("Evaluate an arithmetic expression exactly.", ["expression"])},
}
PLANS = {   # what the "model" does: each step may use the results so far
    "bill": ("What is 17.5% of my hotel bill?",
             [lambda r: ("notes_search", {"query": "hotel"}),
              lambda r: ("calc", {"expression": "0.175 * " + re.search(r"(\d+) EUR", r[0])[1]})]),
    "free": ("Am I free on Friday evening?", [lambda r: ("calendar_list", {"day": "Friday"})]),
    "add": ("Put 'Dinner with Ana' on Friday at 19:00.",
            [lambda r: ("calendar_add", {"day": "Friday", "start": "19:00", "title": "Dinner with Ana"})]),
}


# --- the protocol ---------------------------------------------------------
class Server:
    """One copy of a server: a JSON-RPC request goes in, a reply comes out."""

    def __init__(self, name):
        self.name, self.tools, self.sessions = name, {f.__name__: f for f in TOOLS[name]}, set()

    def handle(self, request, session):
        method, params = request["method"], request["params"]
        if REVISION == "2025-11-25":
            if method == "initialize":
                self.sessions.add(session)
            elif session not in self.sessions:
                return {"http": 404, "error": "unknown session"}
        if method in ("server/discover", "initialize", "notifications/initialized"):
            result = {"capabilities": {"tools": {}}}
        elif method == "tools/list":
            result = {"tools": [
                {"name": f.__name__, "description": about,
                 "inputSchema": {"type": "object", "required": args,
                                 "properties": {a: {"type": "string"} for a in args}}}
                for f, (about, args) in TOOLS[self.name].items()]}
        elif params["name"] not in self.tools:
            error = {"code": -32602, "message": "Unknown tool"}
            return {"jsonrpc": "2.0", "id": request["id"], "error": error}
        else:
            answer = params.get("inputResponses")
            extra = {"confirmed": answer["confirm"]["content"]["ok"]} if answer else {}
            value = self.tools[params["name"]](**params["arguments"], **extra)
            if isinstance(value, dict):      # the tool needs an answer from the user first
                ask = {"method": "elicitation/create", "params": {"mode": "form", "message": value["ask"]}}
                result = {"resultType": "input_required", "inputRequests": {"confirm": ask}}
            else:
                result = {"content": [{"type": "text", "text": value}]}
        return {"jsonrpc": "2.0", "id": request["id"], "result": {"resultType": "complete", **result}}


class Host:
    """Connects to the servers, collects their tools, and carries out the plan of the model."""

    def __init__(self, copies, rng):
        self.rng, self.log, self.lost, self.sent, self.tools, self.definitions = rng, [], 0, 0, {}, []
        self.copies = {s: [Server(s) for _ in range(copies)] for s in CONNECTED}
        self.session = dict.fromkeys(CONNECTED, 0)
        for s in CONNECTED:
            self.connect(s) if REVISION == "2025-11-25" else self.request(s, "server/discover")
            for tool in self.request(s, "tools/list")["result"]["tools"]:
                self.tools[tool["name"]] = s
                self.definitions.append(tool)

    def post(self, server, copy, method, params):
        self.sent += 1
        if REVISION != "2025-11-25":         # every request introduces itself
            params = {**params, "_meta": {"io.modelcontextprotocol/protocolVersion": REVISION,
                                          "io.modelcontextprotocol/clientCapabilities": {"elicitation": {}}}}
        request = {"jsonrpc": "2.0", "id": self.sent, "method": method, "params": params}
        reply = self.copies[server][copy].handle(request, self.session[server])
        self.log += [("host", server, method, request), (server, "host", reply.get("error", "reply"), reply)]
        return reply

    def pick(self, server):
        return self.rng.integers(len(self.copies[server]))      # the load balancer

    def connect(self, server):
        self.session[server] += 1
        copy = self.pick(server)
        self.post(server, copy, "initialize", {})
        self.post(server, copy, "notifications/initialized", {})

    def request(self, server, method, params=None):
        while "http" in (reply := self.post(server, self.pick(server), method, params or {})):
            self.lost += 1                   # the wrong copy answered: start a new session, try again
            self.connect(server)
        return reply

    def answer(self, plan):
        results = []
        for step in plan:
            name, arguments = step(results)
            if name not in self.tools:
                return f"I cannot do that: no connected server offers {name}."
            call = {"name": name, "arguments": arguments}
            result = self.request(self.tools[name], "tools/call", call)["result"]
            if result["resultType"] == "input_required":        # ask the user, then repeat the call
                self.log += [("host", "user", "confirm?", None), ("user", "host", "yes", None)]
                yes = {"confirm": {"action": "accept", "content": {"ok": True}}}
                again = {**call, "inputResponses": yes}
                result = self.request(self.tools[name], "tools/call", again)["result"]
            results.append(result["content"][0]["text"])
        return results[-1]


# --- compute ------------------------------------------------------------
question, plan = PLANS[QUESTION]
host = Host(COPIES, np.random.default_rng(SEED))
final = host.answer(plan)

chosen, copies = REVISION, np.arange(1, 5)
requests = {}
for REVISION in ("2025-11-25", "2026-07-28"):
    requests[REVISION] = []
    for c in copies:
        runs = [Host(c, np.random.default_rng(s)) for s in range(200)]
        for h in runs:
            h.answer(plan)
        requests[REVISION].append(np.mean([h.sent for h in runs]))
REVISION = chosen

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1.5, 1])
ax = left.subplots()
lanes = {name: i for i, name in enumerate(["user", "host", *CONNECTED])}
shown = host.log[:30]
for y, (a, b, label, _) in enumerate(shown):
    lost, user = label == "unknown session", "user" in (a, b)
    color = "C7" if lost else "C6" if user else "C0" if a == "host" else "C2"
    ax.annotate("", (lanes[b], y), (lanes[a], y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3))
    ax.text(min(lanes[a], lanes[b]) + 0.1, y - 0.12, label, fontsize=7.5, va="bottom")
ax.vlines(list(lanes.values()), -0.8, len(shown), color="0.6", lw=0.8, zorder=0)
ax.set(xticks=list(lanes.values()), xticklabels=lanes, yticks=[], ylim=(len(shown), -1), title=question)
ax.xaxis.tick_top()
ax.grid(False)
top, bottom = right.subplots(2, 1)
n = np.arange(1, 11)
top.plot(n, n * n, "o-", color="C1", label="a connector per pair: M × N")
top.plot(n, 2 * n, "o-", color="C0", label="with a protocol: M + N")
top.set(title="connectors to write", xlabel="M assistants and M services")
top.legend()
bottom.plot(copies, requests["2025-11-25"], "o-", color="C1", label="2025-11-25, sessions")
bottom.plot(copies, requests["2026-07-28"], "o-", color="C0", label="2026-07-28, stateless")
bottom.set(title="requests for this question (mean)", xlabel="copies of each server",
           xticks=copies, ylim=(0, None))
bottom.legend()

first_call = next((m for *_, m in host.log if m and m.get("method") == "tools/call"), None)
print(f"{question}\n-> {final}")
print(f"requests {host.sent}, lost {host.lost}, tools {len(host.tools)},",
      f"tool definitions about {sum(len(json.dumps(t)) for t in host.definitions) // 4} tokens")
print(f"connectors: {ASSISTANTS} x {SERVICES} = {ASSISTANTS * SERVICES} without a protocol,",
      f"{ASSISTANTS + SERVICES} with one")
print("mean requests with sessions, 1 to 4 copies:", " ".join(f"{r:.1f}" for r in requests["2025-11-25"]))
print("first tool call:", json.dumps(first_call, indent=1))
plt.show()
