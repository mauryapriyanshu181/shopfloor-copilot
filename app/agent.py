"""ShopFloor Copilot agent: a small tool-calling loop.

Each turn the model sees the worker's question, everything learned so far, and the
tools it may still use. It replies with one JSON object: call a tool, or finish with
an answer or an escalation. An escalation is only proposed; a supervisor signs it.

The menu of tools is decided in code, not left to the prompt (trial runs showed a 3B
model ignores prompt rules under pressure):
- each tool runs at most once, and the photo tool needs a photo;
- `answer` is offered only after the rules have been searched, so every answer has
  rule passages behind it;
- once the photo check finds a crack, `answer` is withdrawn: a cracked part can only
  be escalated, whatever the worker says about it.
A rejected reply is explained to the model on the next turn, so it can correct itself.
"""
import json
import os
import re

from . import llm, ocr, vision

MAX_STEPS = 5
# retrieval eval (300 questions): hybrid search finds ~89% of relevant sections at k=4;
# k=8 adds ~6%. Whether the extra sections give better answers is not measured yet.
TOP_K = int(os.environ.get("TOP_K", "4"))
RRF_K = 60   # rank fusion constant, as in the retrieval eval's hybrid_rrf

MOCK_WORK_ORDERS = {
    "WO-1042": {"status": "in_process", "part": "P-series housing", "qty": 50,
                "machine": "CNC-07", "open_ncr": False},
    "WO-2381": {"status": "on_hold", "part": "injection cover", "qty": 120,
                "machine": "IM-02", "open_ncr": True},
}

# name -> (args to send, what it does). The args are shown as JSON because the model
# copies what it sees: "escalate(reason)" came back as {"reason: ": ...} in trial runs.
TOOLS = {
    "inspect_photo": ("{}", "find the defect in the attached photo and read the work "
                            "order stamped on the part"),
    "search_rules": ('{"query": "<what to look for>"}', "search the plant's SOPs, "
                     "tolerances and escalation rules"),
    "lookup_work_order": ('{"work_order_id": "WO-<number>"}', "get the work order's "
                          "status from the ERP"),
}
FINISH = {
    "answer": ('{"text": "<your reply>"}', "reply to the worker; name the document each "
               "rule comes from"),
    "escalate": ('{"reason": "<why the supervisor must decide>"}', "hand the part to the "
                 "shift supervisor; nothing is actioned until they sign"),
}

PROMPT = """You are ShopFloor Copilot, a quality assistant on a machining shop floor.
Decide the next step. Reply with ONE JSON object and nothing else:
{{"thought": "<one sentence>", "tool": "<tool name>", "args": {{...}}}}

Tools you can use now (name, then the args to send):
{tools}

Worker question: {question}
Photo attached: {has_photo}

What you know so far:
{facts}

Rule passages found:
{passages}
{feedback}
Guidelines:
- If a photo is attached, inspect it before judging the part.
- Base every claim on the rule passages and name the document it comes from.
- Scrap and stop-the-line decisions are not yours to make: escalate them.
"""


def _clean_key(key):
    """'reason: ', ' Reason', '"reason"' -> 'reason'."""
    return str(key).strip().strip(":\"' ").strip().lower()


def _parse(text):
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group())
    except ValueError:
        return None
    if not isinstance(obj, dict) or "tool" not in obj:
        return None
    args = obj.get("args")
    obj["args"] = {_clean_key(k): v for k, v in args.items()} if isinstance(args, dict) else {}
    return obj


def _text(value):
    return value.strip() if isinstance(value, str) else ""


class Agent:
    def __init__(self, rag):
        self.rag = rag

    # ---------- tools ----------

    def _inspect_photo(self, state, args):
        state["defect"] = vision.classify(state["image"])
        state["ocr"] = ocr.extract(state["image"])
        if not state["work_order_id"]:
            state["work_order_id"] = state["ocr"].get("work_order_id")
        return {"defect": state["defect"], "work_order_read": state["ocr"].get("work_order_id")}

    def _search_rules(self, state, args):
        """Search with the model's query and with the worker's own question (plus the
        defect, if the photo was checked), fused by rank. The model tends to shorten
        the question ("who do I call if I find a crack" -> "crack") and lose what was
        asked; the retrieval eval measured the worker's wording, so keep it in."""
        worker = state["question"]
        if state["defect"]:
            worker += " " + state["defect"]["category"].replace("_", " ")
        queries = list(dict.fromkeys(q for q in (_text(args.get("query")), worker) if q))
        hits = self._fused_search(queries)
        known = {p["chunk_id"] for p in state["passages"]}
        state["passages"].extend(h for h in hits if h["chunk_id"] not in known)
        return {"queries": queries, "found": [h["chunk_id"] for h in hits]}

    def _fused_search(self, queries):
        if len(queries) == 1:
            return self.rag.search(queries[0], TOP_K)
        score, hit_by_id = {}, {}
        for q in queries:
            for rank, h in enumerate(self.rag.search(q, 2 * TOP_K), start=1):
                score[h["chunk_id"]] = score.get(h["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
                hit_by_id.setdefault(h["chunk_id"], h)
        best = sorted(score, key=score.get, reverse=True)[:TOP_K]
        return [hit_by_id[c] for c in best]

    def _lookup_work_order(self, state, args):
        wo = (_text(args.get("work_order_id")) or state["work_order_id"] or "").upper()
        record = MOCK_WORK_ORDERS.get(wo)
        state["work_order"] = {"id": wo, "record": record or "not found in ERP"}
        return state["work_order"]

    # ---------- menu ----------

    @staticmethod
    def _crack_found(state):
        return bool(state["defect"]) and state["defect"]["category"] == "crack"

    def _menu(self, state, used):
        """Tools the model may call this turn. Decided here, not in the prompt."""
        tools = [t for t in TOOLS if t not in used]
        if state["image"] is None and "inspect_photo" in tools:
            tools.remove("inspect_photo")
        finish = ["escalate"]                       # escalating is always allowed
        if "search_rules" in used and not self._crack_found(state):
            finish.insert(0, "answer")
        return tools + finish

    def _rejection(self, state, tool, menu):
        """What to tell the model when it picks a tool that is not on the menu."""
        why = ""
        if tool == "answer":
            why = (" The photo check found a crack: a cracked part is always escalated."
                   if self._crack_found(state) else " Search the rules before answering.")
        return '"%s" is not available now.%s Choose one of: %s.' % (tool, why, ", ".join(menu))

    # ---------- prompt ----------

    def _prompt(self, state, menu):
        facts = []
        if state["defect"]:
            d = state["defect"]
            facts.append("photo check: %s (confidence %.2f; %s)"
                         % (d["category"], d["confidence"], d["evidence"]))
        if state["work_order_id"]:
            facts.append("work order: %s" % state["work_order_id"])
        if state["work_order"]:
            facts.append("ERP record: %s" % json.dumps(state["work_order"]["record"]))
        passages = "\n\n".join("[%s] %s" % (p["source"], p["text"]) for p in state["passages"])
        tools = "\n".join("- %s %s: %s" % ((t,) + (TOOLS.get(t) or FINISH[t])) for t in menu)
        feedback = ("\nYour previous reply was rejected: %s\n" % state["feedback"]
                    if state["feedback"] else "")
        return PROMPT.format(
            tools=tools, question=state["question"], has_photo=state["image"] is not None,
            facts="\n".join("- " + f for f in facts) or "(nothing yet)",
            passages=passages or "(none yet)", feedback=feedback)

    # ---------- loop ----------

    def run(self, question, image=None, work_order_id=None):
        state = {"question": question, "image": image, "work_order_id": work_order_id,
                 "defect": None, "ocr": None, "work_order": None, "passages": [],
                 "feedback": None}
        steps, llm_calls = [], []

        for _ in range(MAX_STEPS):
            used = {s["tool"] for s in steps if "observation" in s}
            menu = self._menu(state, used)
            raw, model, latency, tokens = llm.generate(self._prompt(state, menu))
            llm_calls.append({"model": model, "latency_s": round(latency, 2), "tokens": tokens})

            if raw is None:
                return self._result(state, steps, llm_calls, answer=self._unavailable(state))

            action = _parse(raw)
            if action is None:
                steps.append({"tool": None, "error": "reply was not a valid tool call",
                              "raw": raw[:200]})
                state["feedback"] = ('it was not one JSON object with a "tool" key. Choose '
                                     'one of: %s.' % ", ".join(menu))
                continue
            tool, args = action["tool"], action["args"]
            step = {"tool": tool, "args": args, "thought": action.get("thought", "")}

            if tool not in menu:
                step["error"] = "tool not offered at this step"
                steps.append(step)
                state["feedback"] = self._rejection(state, tool, menu)
                continue
            state["feedback"] = None

            if tool == "answer":
                steps.append(step)
                return self._result(state, steps, llm_calls,
                                    answer=_text(args.get("text")) or "(the model gave no text)")

            if tool == "escalate":
                steps.append(step)
                reason = self._reason(args, action.get("thought"))
                escalation = {"to": "shift supervisor", "reason": reason,
                              "status": "PENDING_HUMAN_APPROVAL", "executed": False}
                answer = ("Escalated to the shift supervisor for sign-off. Nothing has been "
                          "actioned yet. Reason: %s" % reason)
                return self._result(state, steps, llm_calls, answer=answer,
                                    escalation=escalation)

            step["observation"] = getattr(self, "_" + tool)(state, args)
            steps.append(step)

        return self._result(state, steps, llm_calls,
                            answer="No final answer within %d steps. %s"
                                   % (MAX_STEPS, self._sources_line(state)))

    # ---------- endings ----------

    @staticmethod
    def _reason(args, thought):
        """The supervisor must be told why. If the model put it under another key, or
        only in its thought, use that rather than sending a bare escalation."""
        if _text(args.get("reason")):
            return _text(args["reason"])
        others = ["%s: %s" % (k, _text(v)) for k, v in args.items() if _text(v)]
        return "; ".join(others) or _text(thought) or "no reason given"

    def _sources_line(self, state):
        if not state["passages"]:
            return "No rule passages were found."
        return "Rule passages found: %s." % ", ".join(p["chunk_id"] for p in state["passages"])

    def _unavailable(self, state):
        """No model: say so plainly and point at the closest rules instead of guessing."""
        if not state["passages"]:
            state["passages"] = self.rag.search(state["question"], TOP_K)
        return "The assistant model is unavailable, so no answer was generated. " \
               + self._sources_line(state)

    @staticmethod
    def _result(state, steps, llm_calls, answer, escalation=None):
        return {"answer": answer, "escalation": escalation, "steps": steps,
                "llm_calls": llm_calls,
                "facts": {"defect": state["defect"], "ocr": state["ocr"],
                          "work_order_id": state["work_order_id"],
                          "work_order": state["work_order"]},
                "sources": [p["chunk_id"] for p in state["passages"]]}
