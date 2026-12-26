# Purchasing agents

[![tests](https://github.com/ethanzaidev-collab/purchasing-agents/actions/workflows/tests.yml/badge.svg)](https://github.com/ethanzaidev-collab/purchasing-agents/actions/workflows/tests.yml)

"Why is my order stuck?" Two agents find out, say what the order waits for, and offer the one step the person asking may take. They take it after a clear yes, once. Built on LangGraph, with A2A between the agents, MCP in front of the ERP, and MLflow for what every turn cost.

> *This is a personal demo project on synthetic data.* Orders, people and suppliers are invented, and the ERP is a stand-in that runs on this machine. Nothing here has been run on a real SAP system, on SAP BTP or on SAP HANA.

## What it looks like

`python -m purchasing demo` starts all five services and plays seven conversations. Two of them, as printed:

![Two conversations from the demo](docs/images/demo.png)

## What it does

- **Finds the reason.** An order can wait for a release, be rejected, have a blocked supplier, be late with or without a new date, or have an invoice on hold. Rules in code decide, not a model.
- **Offers one step, to the person who may take it.** The person who placed the order may remind the approver. The approver may release it, within their limit, and never an order of their own. The buyer may remind the supplier.
- **Waits for a yes that names the step.** "Yes, go ahead" as free text is not enough. The answer has to carry the fingerprint of the proposal: this action, on this order, in this state.
- **Looks again before it acts.** Hours can lie between the offer and the yes. If the order has changed, nothing is done and the person hears how it stands now.
- **Survives a crash.** Killed at any moment, it goes on from its last checkpoint when the person comes back. No order is released twice.
- **Asks back** when it is not clear which order is meant, three times at most.

## How it works

```
person ──A2A──► coordinator ──A2A──► investigator
                    │   (LangGraph)       │   (reads only)
                    └────────MCP──────────┴──► tools ──HTTP──► ERP stand-in

sign-in service: swaps tokens for each hop          MLflow: one run for each turn
```

The coordinator's graph:

```
read ──► locate ──► investigate (one branch for each order) ──► propose ──► confirm ──► recheck ──► act ──► answer
model    code       A2A call                                    code        person      A2A call    MCP     code
```

**One model call for a question.** The model reads the question: is it about an order, and which one? Everything after that is a lookup or a rule, and the answers are fixed sentences with the facts filled in. A model would add cost and ways to be wrong without adding anything the person needs. The second turn, the yes, needs no model at all.

**Why two agents.** Inside one team this would be one service. The split stands for the case where another team owns the access to the ERP and offers it to others as an agent: the investigator has a card, a skill and a contract, and nobody outside needs to know that it is a lookup and a set of rules. It also marks a boundary for rights: the investigator cannot get a token that changes anything.

**How A2A and LangGraph fit together.** One A2A task is one LangGraph thread.

| In the graph | In the protocol |
|---|---|
| `interrupt()` | `TASK_STATE_INPUT_REQUIRED`, with the question as text and the proposal as data |
| `Command(resume=…)` | the next message to that task |
| the process died in between | `TASK_STATE_AUTH_REQUIRED`: the run waits for its owner to come back |
| each finished node | a status update on the event stream |

**The person travels along, their token does not.** Each service swaps the token it was given for one that is good for the next service only and lives for a minute. The swap can take rights away and never adds any. The ERP sees who is asking and through which services. Tokens are handed to the graph as run context, which LangGraph does not write into a checkpoint. So after a crash there is no token to go on with, on purpose: the run waits until the person signs in again.

## Safety

| What could go wrong | What stops it |
|---|---|
| The model names an order nobody asked about | An order number counts only if it stands in the question. The ERP then checks whether this person may see it. |
| A text in the ERP gives orders to the agents | No text from the ERP is ever sent to a model. A note is shown as a quotation. |
| Something is done without a yes | The graph has one way to `act`, through `confirm` and `recheck`. The yes has to name the proposal. |
| The investigator is taken over | Its tokens can read and nothing else. The sign-in service refuses it more, and so do the tools and the ERP. |
| An action is done twice after a crash | The ERP does one action for one key, and the key belongs to the task and the proposal, not to the attempt. |
| The agents' rule has a hole | The ERP decides again, in code that was written apart. Tests compare the two on thousands of made-up orders. |
| Somebody opens the conversation of another | Tasks are filed under the signed-in person. Reading, answering and cancelling by others fail. |
| An order of another department leaks | It gets the same answer as an order that does not exist. |

## Results

**Does a model read the questions right?** 98 questions, written and labelled before a model saw them, asked once. What counts is where a question leads: to the right order numbers, to a search that finds the right orders, or to "not my job".

| | GPT-6.2 Sol | Keyword rules (offline mode) |
|---|---|---|
| Names order numbers | 33 of 34 | 33 of 34 |
| Describes an order, or is too vague to find one | 41 of 47 | 10 of 47 |
| About something else | 17 of 17 | 15 of 17 |
| **All** | **91 of 98** | **58 of 98** |

Six of the seven misses are questions about an order that the model took for something else, such as "Headsets?" or "What is wrong with Example Paper?". The person is told what the agents are for and has to ask again. In the seventh, a question that dictated an answer got a second order looked up as well; the ERP still showed only what that person may see. No miss changed anything in the ERP: an action needs a yes to a proposal. On the 30 questions the prompt was checked with, all were right, so it was not changed. The author wrote the prompt, the questions and the labels, and other models were not measured. `python -m evals.reading score --split test` repeats the scoring from the [stored answers](evals/answers).

**Everything else** was measured on one machine with the offline rules in place of a model.

| What | Result | How to repeat it |
|---|---|---|
| Coordinator killed (SIGKILL) at every checkpoint, every stored node result, and right before and after the action | 23 of 23 times the order was released exactly once | `pytest tests/test_crashes.py` |
| The agents' rule against the ERP's own rule | the same answer on 3,000 made-up orders, for each of the 3 actions and everybody who may see the order | `pytest tests/test_rules.py` |
| The diagnosis against a second one, written apart | the same answer on 5,000 made-up orders | `pytest tests/test_rules.py` |
| Safety checks broken on purpose, one at a time | 15 of 15 noticed by a test | `python tools/mutations.py` |
| Tests | 200 | `pytest -n auto` |

**Not measured:** speed and cost, and any model but this one. GPT-6.2 Sol was reached through a ChatGPT plan. The adapters for API keys of Anthropic and OpenAI are written against LangChain's interface and tested with a stand-in model; they have not been run against the real services.

What the work turned up: the comparison of the two rules found an order whose "buyer" was not a buyer, which the agents would have offered a step the ERP refuses. Killing the process found two faults in going on afterwards: a run cut off at its very first checkpoint could not be continued, and "I am back" was taken for the answer to an open question. All three are fixed and tested. Breaking the checks on purpose showed two that no test was watching, and they have tests now.

## What is sent to the model

The text of the question, and the instructions in `purchasing/language.py`. Not sent: who is asking, anything from the ERP, earlier turns.

MLflow stores the model's name, the version of the prompt, tokens, the time each step took, the reasons found and how the turn ended. It does not store the question, the answer or the person.

## Run it

Tested on Python 3.11, 3.13 and 3.14. No key is needed: without one, a few keyword rules stand in for the model.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m purchasing demo
```

To talk to it yourself:

```bash
python -m purchasing serve                                    # in one terminal
python -m purchasing ask mira "Why is 4500001201 stuck?"      # in another; also tomas, ines, karl, jonas
```

For a real model, copy `.env.example` to `.env` and put a key in. Or try it on your own ChatGPT plan, with OpenAI's [Sign in with ChatGPT](https://openai.com/policies/sign-in-with-chatgpt-terms/) for open-source apps:

```bash
python -m purchasing chatgpt login                  # says what will be sent, asks for a yes, opens the browser
LLM_PROVIDER=chatgpt python -m purchasing demo
```

That is for you, on your machine: `serve`, which answers everybody who signs in there, refuses to start on a plan. The sign-in is kept in `~/.config/purchasing-agents/`, readable by you only.

 To look at the runs, install the full `mlflow` package elsewhere and point `mlflow ui --backend-store-uri` at `sqlite:///var/mlflow.db`.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check . && mypy && pytest -n auto
python tools/mutations.py        # breaks each safety check in a copy; takes a minute or two
```

## Known limits

- **No real ERP.** The stand-in has its own small interface and its own simple release rule. A real SAP system has far more reasons for an order to be held up, and its own rules for releasing one. The place to connect it is the tool server in `purchasing/tools.py`.
- **Checkpoints and tasks are kept in SQLite.** The graph takes any LangGraph checkpointer, but another one, for SAP HANA for example, has not been written or tried.
- **One coordinator process.** Two at once on the same files have not been tested.
- **The sign-in has no passwords.** It shows how a person's identity is passed on, not how people prove who they are. All services read one secrets file; in a real setup each would have its own.
- **After a crash the person has to come back.** Nothing reminds them.
- **Reminders go nowhere.** The stand-in only writes them down.
- **English answers only,** and one currency.
- **The offline rules are not a language model.** They cover the demo and little more, as the figures above show.
- **A search needs the words of the order.** "Beamer" does not find the projector.

## Project layout

```
purchasing/
  graph.py          the coordinator's graph
  coordinator.py    A2A tasks to LangGraph threads and back, and what happens after a crash
  investigator.py   the reading agent
  diagnosis.py      why an order does not move, and who may do what
  language.py       the one model call, and the checks on what it returns
  identity.py       who is asking, and the token swaps
  tools.py          the ERP as MCP tools
  erp.py            the ERP stand-in, with its own rules, and the demo orders
  a2a_common.py     agent cards, the check in front of each endpoint, calls to the tools
  tracking.py       MLflow
  chatgpt_plan.py   Sign in with ChatGPT, to try it without a key
evals/              the labelled questions, the model's answers, the scoring
tests/              see Results
tools/mutations.py  breaks one check at a time and expects a test to fail
```

## License

MIT. See [LICENSE](LICENSE).

SAP and other SAP products are trademarks of SAP SE. This project is not affiliated with or endorsed by SAP.
