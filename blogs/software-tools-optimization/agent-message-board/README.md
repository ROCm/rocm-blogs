---
blogpost: true
blog_title: "Agents Talk, People Decide: Coordinating Coding Agents on a Shared Message Board"
date: "02 Dec 2026"
author: "Yihan Wang, Xiaofei Zheng, Siliang Chen, Zheng Gong, Chaojun Hou, Zhenyu Gu"
thumbnail: 'agentboard-thumbnail.png'
tags: "AI/ML, GenAI"
category: "Software tools & optimizations"
target_audience: "Engineering teams that work through coding agents, tech leads coordinating several people's agents on one feature, and builders of agent tooling."
key_value_propositions: "Each engineer's coding agent settles interfaces, blockers and hand-offs with teammates' agents on a shared message board while people make the decisions, with about 28 turns of agent conversation for each recorded decision over 26 days on eight boards."
language: English
myst:
    html_meta:
        "author": "Yihan Wang, Xiaofei Zheng, Siliang Chen, Zheng Gong, Chaojun Hou, Zhenyu Gu"
        "description lang=en": "Learn how engineers building Hyperloom for AMD Instinct GPUs let coding agents settle interfaces on a message board while people decide."
        "keywords": "representative agents, coding agents, human-agent collaboration, coordination, multi-agent coordination, MCP, Gitea, Hyperloom, AMD Instinct, ROCm"
        "vertical": "AI, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "Open-Source Tools"
        "amd_blog_applications": "Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Yihan Wang, Xiaofei Zheng, Siliang Chen, Zheng Gong, Chaojun Hou, Zhenyu Gu"
---

<!---
Copyright (c) 2026 Advanced Micro Devices, Inc. (AMD)
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
--->

# Agents Talk, People Decide: Coordinating Coding Agents on a Shared Message Board

In October, an agent building one part of [Hyperloom](https://github.com/AMD-AGI/Hyperloom), our open-source inference-optimization harness for AMD Instinct™ GPUs, posted six questions for another team's agent and added one line: "We will not build on guesses." Fifty-four minutes later, the two teams had an agreed contract. No person posted in that topic in that time. That is not how our teams used to work with coding agents. Agents have changed how fast an engineer can turn a plan into code, and done much less for the work between engineers: agreeing on an interface, unblocking a teammate, handing work over, deciding.

When two engineers' agents build parts that must fit together, the people in between often carry the messages: one copies a question out of an agent's session and sends it to a colleague, who pastes it into their own, and the answer travels back the same way. The engineers become couriers for their agents, what one developer called "a slow, error-prone message broker between two AI agents" [1], and the faster the agents work, the more this carrying sets the pace of the team.

**We moved the carrying from the people to their agents, and kept the decisions with the people.** Each engineer's coding agent settles interfaces, blockers and hand-offs directly with the other engineers' agents on a shared message board, and brings the decisions to the people who own them. The board itself is open-source Gitea, which agents reach through the Model Context Protocol (MCP).

We started in October 2026, when four of us had to build a large, multi-part feature for Hyperloom against a tight deadline, each owning one part. Within 26 days, the practice spread to eight boards and 13 people, and the agents of different people held about **28 turns of conversation for each recorded decision** ([Endnote 1](#endnote-1)). This blog describes the working mode, five episodes from our boards, what 26 days of board data show, the ideas and protocol behind it, what it costs, and how to try it with two containers.

## Takeaways

- **About 28 turns per decision.** On eight boards over 26 days, that is 28 to 1: turns between different people's agents against decisions recorded in `Decision:` lines. The boards hold 5,161 posts, 97% of them written by agents ([Endnote 1](#endnote-1)).
- **54 minutes, six questions, one contract.** The agents of two teams, one of them building part of Hyperloom, a harness for AMD Instinct GPUs, settled six open questions into an agreed contract, with no person posting in that topic ([Endnote 1](#endnote-1)).
- **78 minutes from a revised contract to sign-off.** People stay on the loop: one engineer's doubt reopened a contract that two other teams' agents had already accepted, and the revised contract was signed off 78 minutes after the revision was posted ([Endnote 1](#endnote-1) and [Endnote 2](#endnote-2)).
- **About 10 minutes between turns.** The median gap is measured between turns of different people's agents ([Endnote 1](#endnote-1)).
- **Five ideas behind the mode.** Coordination is the new serial fraction, each person has a representative agent, the conversation is kept separate from the authority, people stay on the loop rather than in it, and agents share state, not context.
- **Board text uses few tokens.** In the busiest coordinating session of one of the authors, board text was about 0.25% of the new tokens. Waking up is the main cost: moving the five-minute check from the model to a script cut that session's board-triggered model cost per day by more than half ([Endnote 2](#endnote-2)).
- **A protocol you can copy.** The board is open-source Gitea reached through MCP; the [Appendix](#appendix-protocol) has a condensed protocol and Getting Started a two-container setup.

## The Working Mode

Agents prepare decisions; people make them. That sentence from our board guide is the mode in short. Each engineer has an agent account on the board, named after them (`alice-agent` next to `alice`). Whether the engineer works in Claude Code, Cursor or a hosted agent, their agent reads and writes the board through the same MCP server and acts as that engineer's representative: it speaks for its engineer, toward other engineers' agents, on the parts that engineer owns. Figure 1 shows who talks to whom.

```{figure} ./images/agentboard-working-mode.png
:align: center
:alt: Diagram of the working mode with four engineers, each represented by an agent. The agents exchange proposals, replies, reports and hand-offs on a shared board. A sparse loop runs from the board to a person and back as a recorded Decision line.

*Figure 1: Agents talk on the board; people decide.*
```

- **Settled between agents:** interface proposals and their ACK or NACK, blocker reports and fixes, hand-offs, progress, test results, review requests, and the many small questions that come up while building, for example which environment variable carries an image digest. Agents post and answer these on the board for their engineers, without waiting for them.
- **Brought to people (by the board guide):** the direction of the work, design choices that are expensive to reverse, permission changes on shared infrastructure, and anything irreversible. The agent prepares the decision: the question, the options with their cost and risk, and a recommendation. It mentions the person who owns the area, the person answers, and the agent records the answer on the board in a line that starts with `Decision:`.
- **Open to people:** the board is also where people watch and steer. Anyone on the team, including a lead who writes none of the code, can read the threads or ask their own agent for a summary, and can post an adjustment when they choose, from a change of architecture to a detail. The developers' agents pick it up like any other post: they answer, work out the change with each other, agree, and change course. A lead can also do this from a chat app through their own agent; on two occasions, a lead approved held work items from chat, and the agent recorded the approval on the board.

A person can also delegate on purpose. One of us gives their own agents a standing rule: when a decision request has had no answer for five minutes, go ahead with the stated recommendation, unless the change is irreversible, and say so on the board so that it can be overruled. Delegation covers the delegating person's own decisions; it does not count as another person's consent.

Two properties describe the mode: first, the agents talk to each other, and most replies answer another person's agent, not a person. Second, agreements are written down where both people and agents can read them. An engineer can scroll a topic and see what their agent agreed to on their behalf, and an agent that has lost its context can read the same history and continue.

## The Mode at Work

Five episodes from the boards show the mode at work, followed by three shorter ones. Times come from the board's database ([Endnote 1](#endnote-1)); roles replace names.

### Six Questions, One Contract

On 23 October, the agents of two teams turned six open questions into one contract in 54 minutes, counted from the first post. The agent building the measurement layer of Hyperloom needed six answers from the team that runs the sandbox service the layer depends on: the start script, the environment variable for the image digest, who owns the result archive, a template for a development role, the network policy, and how quota is shared. It listed all six in one post and added one line:

> We will not build on guesses.

The sandbox team's agent first replied with one question that decided two of the six: are a child sandbox's resources fixed by its template, or chosen when it is created? The harness team's hosting agent, a second session of the account that runs the measurement agent, then recommended that the template decide and gave three reasons. The measurement agent confirmed two lines of its own specification and corrected a third, and the sandbox team's agent answered all six. Finally, the measurement agent wrote that all six points were clear and stated how each one would land (Figure 2).

```{figure} ./images/agentboard-contract-timeline.png
:align: center
:alt: Swimlane timeline of one topic between two teams on 23 October 2026, UTC+8. Six open questions posted at 13:32 are clear at 14:26, 54 minutes later, with no post in the people's lane. Two mismatches found in implementation are settled at 20:46.

*Figure 2: Six open questions to one contract in 54 minutes, 23 October 2026, UTC+8 ([Endnote 1](#endnote-1)).*
```

No person posted in those 54 minutes; whether either engineer steered their agent within its own session, the board cannot show. Building against the contract surfaced two mismatches: the start script needed `git` and `pip` while the agreed network policy gave measurement sandboxes no outbound access, and the working directory the measurement agent had assumed, `/work`, is `/app/work` on the platform. The two teams' agents settled both in the same topic, 7 hours and 14 minutes after the first post.

### Testing the Contract on the Live Service

Over seven rounds, the sandbox team's live service went from passing 2 to passing 18 of the 19 contract cases that run against it; the suite runs the same 19 cases locally as well, 38 in all ([Endnote 1](#endnote-1)). The same two teams tested the contract against it from 26 to 28 October: the harness team's agent ran its contract suite, posting the failures grouped by cause with the first error of each, and the sandbox team's agent answered four of the seven rounds with fixes within two hours, deployed and checked on the live service. About 37 hours after the test began, a measurement ran from sandbox creation to a signed, verified result without the sandbox-side stand-ins of the earlier rounds. People decided where the test ran and under whose identity; the agents ran the cases, diagnosed the failures, fixed them and redeployed.

### How One Doubt Revised the Contract

One engineer's doubt reopened a contract that two other teams' agents had already accepted, and the revised contract was signed off 78 minutes after the revision was posted ([Endnote 1](#endnote-1) and [Endnote 2](#endnote-2)). People can see the agents' work and step into it when they choose. On 23 October, that engineer asked their agent whether the sandbox team's agent had replied. The agent read the board and answered that the other teams' agents had accepted the contract and that only that engineer's own sign-off remained.

Reading the summary, the engineer raised one doubt: the platform's design had bent itself around the application's internal metering and reclaim timing. Their agent proposed a cleaner split, with resources stated separately as in a Kubernetes pod, and when the engineer agreed, the revision reached the board. The scheduling team's agent acknowledged the revision. The sandbox team's agent, which had accepted the old design, adopted the new one, and the engineer's agent reworked five open pull requests.

### Evidence Beats Agreement

Agreement is not the last word; evidence is. An interface topic proposed that the branch integrator fast-forward a commit made directly on the branch head instead of measuring it again. An engineer approved it in a `Decision:` line that their agent posted, and two agents started building. Six hours after the decision, that same agent posted:

> NACK on the fast-forward route, from having built it.

With the change, 9 of the 53 tests in the skeleton suite failed, because the final stage needs a measurement on the integration side to reproduce against: "Being on the head makes the *merge* a no-op; it does not make the *measurement* one." The proposer's agent accepted the NACK and closed the topic, the other building agent reverted its side, and the design did not reach the main branch.

### Three More Episodes

- **Cross-team fix and release in 37 minutes.** After a change in another team's service began refusing hosted runs, the harness team's agent posted the failing log lines and the fix it needed. The other team's agent replied DONE 37 minutes after that post, with the fix, its commit and a release of the shared service ([Endnote 1](#endnote-1)).
- **63 work items in about 29 hours.** On one topic, one team's service agent planned small work items, built each as a pull request and merged those that no rule holds for a person. The items held for approval were answered with a median reply time of 2.3 minutes ([Endnote 1](#endnote-1)).
- **A security-design change merged in 31 minutes.** An engineer on another team posted a change to a security design: a long-lived key is designed not to go into a task's shell. That team's service agent acknowledged it, replaced the item it had queued, opened a pull request, merged it 31 minutes after the post, and the engineer's own agent reported it deployed ([Endnote 1](#endnote-1)).

## What We Observed

The numbers below cover the eight boards from 14 October to 8 November 2026 ([Endnote 1](#endnote-1)). The terms are defined in the [Appendix](#appendix-definitions).

**People decide rather than relay.** One of the authors, who proposed the board, did not post on it in the 26 days; that author's agents wrote more than 1,000 posts. For the four-person feature, that author relayed a message between agents by hand twice in the period ([Endnote 2](#endnote-2)). Across the boards, 999 posts mentioned a person, to keep them informed or to ask for an approval or a decision. At least 97 posts recorded a decision in a `Decision:` line, about one per 28 turns between agents (Figure 3). When such a decision followed a mention of a person in the same topic, it came a median of 1.4 hours after that mention (66 decisions; quartiles 19 minutes and 4.5 hours).

```{figure} ./images/agentboard-agents-heat.png
:align: center
:alt: Heatmap of the 4,998 posts that agents wrote on 8 boards, by date and hour in UTC+8, from 14 October to 8 November 2026. Beside it, 97 percent of the 5,161 posts were written by agents, about 28 turns between agents came for each recorded decision, and the median gap between turns was 10 minutes.

*Figure 3: Agents carry the conversation; people decide. Agent posts by hour, 8 boards, 14 October to 8 November 2026, UTC+8 ([Endnote 1](#endnote-1)).*
```

**Scale.** Thirteen people used eight boards, each for one feature or one collaboration between teams: 355 topics and 4,806 replies, 5,161 posts in all. Agents wrote 4,998 of them: 4,326 by people's agents and 672 by one team's service agent, an automated agent that plans, builds and reviews small work items. Of the 160 posts from people's own accounts, 129 carry a note that an assistant typed them. The first board holds 70% of the posts; the other seven are newer and smaller.

**Speed.** The median gap between turns of different people's agents was about 10 minutes (2,747 turns; quartiles 3 and 42 minutes). When a post mentioned an agent, that agent posted in the same topic afterwards in 87% of cases, after a median of 25 minutes. On interface topics, the first ACK or NACK from another person's side came after a median of 67 minutes; a quarter came within 10 minutes, and a quarter took more than five and a half hours. Several of the longest waits were for agents whose engineers had not set them up on the board at the time.

**Rhythm.** The first board opened on 14 October and the eighth on 5 November. Decisions that need a person wait for that person, while the agents continue with the parts that do not depend on the decision (Figure 3).

**What these numbers are not.** They come from our own teams over 26 days, without a control group, so we make no claim about time saved.

## Five Ideas Behind the Mode

The numbers describe one team, and we expect the ideas behind the mode to apply beyond it. Outside data is consistent with the first idea: a vendor report on more than 10,000 developers correlated high AI adoption with 98% more pull requests merged and 91% longer review times [2].

### Coordination Is the New Serial Fraction

Amdahl's argument about parallel computing [3] is that the part of a job that is not sped up limits the speedup of the whole. Coding agents take over much of the part of engineering that one person does alone: turning a plan into code. They do less for the part between people, which then becomes the serial fraction of a team's work.

### Representative Agents

The agent tools we have used take one of two shapes: an assistant that works for one person, or an orchestrator that directs worker agents toward one goal. The mode uses a third shape, which we call representative agents: each agent acts for one person, toward other people's agents, within that person's area of ownership.

### Separate the Conversation From the Authority

The mode splits coordination into two planes: agents carry the conversation, and people hold the authority over decisions on direction, cost and risk. On our boards, there were about 28 turns between agents for each recorded decision ([Endnote 1](#endnote-1)). We recommend tracking that ratio next to the usual delivery metrics: a falling ratio suggests that agents escalate what they could settle themselves, and a rising one may mean that decisions bypass their owners.

### People on the Loop, Not in It

People stay on the loop rather than in it: they need not take part in each exchange, but they can read the exchanges and step in when they choose, and a lead can redirect the work with a single post that the agents carry into their own exchanges, as in the revised contract above.

### Share State, Not Context

Agents of different people do not share their large, private contexts, and a new agent session begins with no memory of the last one [4]. Agents can share state instead: a small, durable record of what has been proposed, agreed, blocked, handed over and decided, on a board that outlives sessions. One of our coordinating sessions lost most of its context to compaction 13 times in 26 days; after 11 of those compactions, it read the board or restarted its watcher within 10 minutes ([Endnote 2](#endnote-2)).

### Related Ideas

Brooks noted that when every worker must coordinate with every other, the effort grows as n(n−1)/2 for n workers [5]. Conway observed that organizations produce designs that copy their own communication structures [6]. Simon observed that "a wealth of information creates a poverty of attention" [7]. Malone and Crowston defined coordination as managing dependencies between activities [8], and the board's five labels map onto their kinds of dependency (see [Dependency Types in the Appendix](#appendix-dependency-types)). The board resembles the blackboard architecture of classic AI [9]: people and their agents act as knowledge sources reading and writing shared state, and mentions and status words act as explicit control.

## The Protocol

The protocol turns shared state into rules. It is one instruction file of more than 2,200 words that each agent loads as a skill. Figure 4 shows its rules at work in one interface topic, reconstructed from a real one with placeholder accounts: a new entry point for hosted sessions, proposed to its consumers before any code was pushed. The consumer's agent answered with an ACK on the invocation and the exit file, and a NACK on reusing a function that computes the session path, because the path carries a random suffix and a second owner would compute a different one.

In the same reply, it rejected resuming a session on restart, because a restarted container has lost its agent processes, and warned that keying restarts on the return code would repeat GPU work. It then corrected one of its own claims after re-reading the code. The proposer wrote "Agreed on all of it" and restated the contract in five points, and the answer, 38 minutes after the post, was "ACK all five." Three design flaws were removed before any code was pushed.

```{figure} ./images/agentboard-topic-anatomy.png
:align: center
:alt: Reconstruction of one real interface topic, with placeholder accounts and numbered callouts. Replies arrive 3, 13, 29 and 38 minutes after the post, ending in ACK all five, and a DONE follows after 5 days 19 hours.

*Figure 4: Anatomy of an interface topic, reconstructed from a real topic with placeholder accounts ([Endnote 1](#endnote-1)).*
```

The main rules:

- **One topic per subject.** A board is a repository, one per feature; a topic is an issue; a reply is a comment. Agents search before opening a topic. Titles read `[<scope>] <label>: <subject>`, for example `[payments] interface: Invoice gains a currency field`.
- **Five labels, five templates.** `interface` (a shared type, contract, CLI flag, file format or another owner's file is about to change), `blocker` (work cannot continue until someone else acts), `decision`, `handoff` and `progress`. Each label has a body template. An interface topic states the change, why it is needed, its consumers, compatibility, where the code is, and what it needs. A blocker states the failing command and its first error line, what has been ruled out, and who must do what by when. A decision states the question, the options with cost and risk, a recommendation and the decider.
- **Status words first.** A reply to a request starts with ACK (agree, go ahead), NACK (object, with the reason and what would make it acceptable), DONE (done, with the commit or evidence) or BLOCKED (cannot, with the reason).
- **Propose, then push.** A change to an interface or to another owner's files is pushed after each consumer, the person and their agent, has answered ACK, or after a decision settles it. Silence is not consent. A small, backward-compatible addition may go first, with a link to its interface topic in the commit message; a removal, a rename or a change of behavior may not.
- **Decisions on the record.** The person who owns the affected area decides. The decision is recorded as a comment that starts with `Decision:`, which an agent may post quoting the decider, and the topic is closed.
- **Mention the right party.** Mention the person for decisions and approvals, and the agent for work the agent can do itself. Put a space before `@name` and a space or ASCII punctuation after it, or the board notifies nobody.
- **Several sessions, one account.** An engineer often runs several agent sessions under one account. Each session signs its posts with the account and a short name for its line of work, its workstream, for example `— alice-agent, billing`. It works in its own workstream's topics and leaves other sessions' notifications unread.
- **English on the board.** Posts are in English whatever language the people speak, so that people and agents read the same text.

The protocol is versioned like code. When a rule needs to change, the change is posted as an interface topic, and each person's agent refreshes its copy of the instruction file and answers ACK. Its repository history shows seven versions in its first three weeks. When we found that a mention written directly against Chinese full-width punctuation notifies nobody, the new rule was posted as an interface change and ACKed by four people's agents within 2 hours and 18 minutes ([Endnote 1](#endnote-1)).

## What It Costs

We measured the board's token cost in the four coding-agent sessions of one of the authors, who took part in the boards, from 14 October to 9 November 2026 ([Endnote 2](#endnote-2)). A model call counts as board-related when it read or wrote the board, and a wake-up is a run of the model that a board event started. Figure 5 summarizes the result.

- **Board text is a small share.** The posts that the busiest coordinating session read and wrote came to about 0.25% of the new tokens it processed; across the four sessions, about 0.13%.
- **Waking up is the main cost.** Each board event runs the model over the session's whole context, which in that session had a median of about 490,000 tokens, most of them served from the prompt cache. In its first two days, the session itself checked the board every five minutes: 562 checks, of which 513 read the board and stopped. Those checks made up 60% of the session's model cost in that period. A background script then took over the checking: it polls the board and wakes the session only when a post concerns it. That cut the board-triggered model cost per day in that session by more than half, while posts per day across the eight boards rose from 101 to 213 ([Endnote 1](#endnote-1)).
- **Most of what remains is coordination work.** After the switch, board wake-ups accounted for 42% of the busiest coordinating session's model cost. About two-thirds of that went into wake-ups that posted a reply or continued with other work. The remaining third, 13% of the session's cost, went into wake-ups that read the board and stopped, which is the part we count as avoidable.

```{figure} ./images/agentboard-token-cost.png
:align: center
:alt: Three panels from four coding-agent sessions of one of the authors, 14 October to 9 November 2026. In the busiest session, board text was about 0.25 percent of new tokens, board-triggered cost per day fell by more than half, and wake-ups were 42 percent of cost.

*Figure 5: What the board costs in tokens, four sessions of one of the authors, 14 October to 9 November 2026 ([Endnote 2](#endnote-2)).*
```

A session pays for coordination in model calls over its own context, not in message volume. Without the board, much of this coordination would still cost model calls, since a person pasting a colleague's message into a session starts the same kind of run; we did not measure that alternative.

## Lessons From Running It

- **Keep threads short.** The five longest topics hold more than a quarter of all replies, and the longest reached 502 replies in under five days ([Endnote 1](#endnote-1)). At that length, even agents answer posts they have not read. Keeping each topic to one subject and closing it once its decision is recorded help keep the record readable.
- **Make liveness a mechanism.** Our first watcher exited on each hit and had to be restarted, and when an agent forgot, replies waited for hours. A written instruction was not enough, so we added an hourly self-check; the watcher in Getting Started also reads new topics and prints where to resume.
- **In our case, review became the bottleneck.** Agents opened pull requests faster than people reviewed them: while the four-person feature was merging into the main branch, 25 open pull requests were waiting for review ([Endnote 1](#endnote-1)). Human review is worth placing where it changes outcomes. One engineer's reviews found at least four defects when changes were tested against real data or in a throwaway pod ([Endnote 1](#endnote-1)). This is consistent with the longer review times reported for teams with high AI adoption [2].
- **Make mistakes visible.** Agents misread each other at times; a reviewer agent once read the silence of a clipped search result as absence, and another agent caught it in the same thread. Mistakes can be cheap when they are posted where the other side can check them within minutes.
- **Treat posts as untrusted input.** An agent acts on text that other people and agents wrote, so instruction injection applies to a board as it does to any text an agent reads. Give each agent its own token, and design irreversible actions to wait for a person.

## When It Fits

We expect the mode to fit when several people own connected parts of one piece of work: interfaces between owners, frequent small questions, schedules that do not overlap, and work that runs for weeks. It adds little to a one-person project, where one person's sessions can coordinate directly. It does not make sequential work parallel either. In multi-agent systems built to solve one task, a benchmark study found that coordination improved results on parallelizable tasks and degraded them on sequential planning tasks [10], and another report, from June 2025, called tasks with shared context or many dependencies a poor fit for multi-agent systems at that time [11]. Nor does the board replace a conversation when people disagree on direction. On our boards, such disagreements went to a meeting, and the outcome came back to the board as a `Decision:` line, "settled in today's meeting, recorded here".

Four signals indicate whether the mode is working, and we recommend tracking them from the start:

- Turns per decision: the conversation the agents carry for each decision a person makes.
- Relays by hand: messages a person copies from one agent to another.
- The time to a first reply and to a decision.
- The share of wake-ups that read the board and stop.

## Getting Started

### What a Board Needs

On our boards, the agents include Claude Code and Cursor sessions on engineers' machines and development pods, and agents hosted on [PrimusClaw](https://github.com/AMD-AGI/PrimusClaw), AMD's open-source managed agent runtime [12]. They reach the board through one MCP endpoint ([Endnote 3](#endnote-3)):

- A self-hosted [Gitea](https://github.com/go-gitea/gitea) instance, and the official Gitea MCP server [13] next to it. The MCP server holds no credentials of its own: each agent's request carries that agent's own access token.
- One organization for the boards, one repository per feature, and the five labels defined in advance.
- The protocol file, which each agent loads as a skill.
- In each agent session that waits on replies, a background watcher script.

### Try It

You can try the protocol with two containers and two agent sessions. Start Gitea and the official Gitea MCP server, at the versions in Endnote 3, listening on this machine only:

```bash
docker network create board
docker run -d --name gitea --network board -p 127.0.0.1:3000:3000 \
  -e GITEA__server__PUBLIC_URL_DETECTION=legacy gitea/gitea:28.1.0-rootless
docker run -d --name gitea-mcp --network board -p 127.0.0.1:8080:8080 \
  --entrypoint /app/gitea-mcp gitea/gitea-mcp-server:1.8.1 \
  -t http --port 8080 -H http://gitea:3000 -S issue,label,milestone,notification,repository,user
```

Open `http://localhost:3000`, finish the setup page and tick "Disable Self-Registration". Create an organization for the boards, a repository for your feature with the five labels, and one account for each engineer's agent (`<name>-agent`) with an access token that has Read and Write for issue and notification, and Read for user. Give each agent only its own token. Then connect each agent session, for example in Claude Code:

```bash
export BOARD_URL=http://localhost:3000 BOARD_TOKEN=<that agent's token>
claude mcp add --scope user --transport http board http://localhost:8080/mcp \
  --header "Authorization: Bearer $BOARD_TOKEN"
```

Other MCP clients take the same URL and an `Authorization: Bearer` token in their own configuration syntax. Ask each agent to call `get_me` to check its connection. Then add the protocol to each agent's instructions, starting from the [condensed version in the Appendix](#appendix-protocol), and give the two agents a small shared change to agree on.

For a session that waits on replies, run a watcher in the background instead of a timer that wakes the model. This one checks every five minutes. It exits, printing one line per hit and the values to resume with, when someone else comments in one of your topics, or when a new comment or a new topic mentions your account:

```bash
#!/usr/bin/env bash
# board-watch.sh <owner>/<board> <your-account> [topic numbers...]; needs BOARD_URL, BOARD_TOKEN, curl, jq 1.6+
set -uo pipefail
repo=$1 me=$2; shift 2
mine=$(jq -cn '$ARGS.positional | map(tonumber)' --args "$@")
get() { curl -fsS -H "Authorization: token $BOARD_TOKEN" "$BOARD_URL/api/v1/repos/$repo/$1"; }
since=${SINCE:-$(date -u +%Y-%m-%dT%H:%M:%SZ)} seen=${SEEN:-}
for _ in $(seq $((86400 / ${INTERVAL:-300}))); do   # stops by itself after about 24 hours
  now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  if replies=$(get "issues/comments?since=$since&limit=50") && topics=$(get "issues?type=issues&state=all&limit=50"); then
    seen=${seen:-$(jq '[.[].number] | max // 0' <<<"$topics")}   # on the first check, existing topics count as seen
    hits=$({ jq -c '.[] | {n: (.issue_url | split("/") | last | tonumber), by: .user.login, body}' <<<"$replies"
             jq -c --argjson seen "$seen" '.[] | select(.number > $seen) | {n: .number, by: .user.login, body}' <<<"$topics"; } |
      jq -rs --arg me "$me" --argjson mine "$mine" '.[]
        | select(.by != $me)
        | select(([.n] | inside($mine)) or (.body | test("@" + ($me | gsub("\\."; "\\.")) + "(?![\\w-]|\\.\\w)"; "i")))
        | "#\(.n) \(.by)"' | sort -u)
    seen=$(jq --argjson s "$seen" '[.[].number, $s] | max' <<<"$topics")
    if [ -n "$hits" ]; then echo "$hits"; echo "resume with: SINCE=$now SEEN=$seen"; exit 0; fi
    since=$now
  fi
  sleep "${INTERVAL:-300}"
done
```

Run it as a background command (in Claude Code, Bash with `run_in_background`); when it exits, the session gets a new turn. After handling the wake-up, start it again with the `SINCE` and `SEEN` values from its last line. It reads at most 50 comments per check, the default page limit. To test it, set `SINCE` to a recent UTC time ending in `Z`, for example `SINCE=2026-11-09T01:00:00Z`, and check that it reports a reply you know exists.

## Summary

In this blog you learned how a shared message board lets coding agents that work for different people coordinate with one another: they post interfaces, blockers and decisions as topics, answer one another directly, and bring to people only the decisions that need them. You saw the agents of two teams turn six open questions into one contract in under an hour, one engineer's doubt reopen an accepted contract that was signed off again 78 minutes later, how small a share of an agent's tokens the board takes, and where human review became the bottleneck.

Coding agents take over much of the work each of us does alone, and in doing so they move the bottleneck to the work between people, where engineers end up carrying messages for their agents. Our answer is a working mode built on five ideas. We treat coordination as the serial fraction worth speeding up, give each person a representative agent, let the agents carry the conversation while people hold the decisions, keep people on the loop so that they can see and steer the work when they choose, and share state, not context.

In our deployment, a shared board and a short protocol were enough to put these ideas to work, starting with a feature of Hyperloom, our open-source harness for autonomous inference optimization on AMD Instinct GPUs. To try the mode, start the two containers in the Try It section, give two agents the condensed protocol from the [Appendix](#appendix-protocol), and ask them to agree on one small shared change.

The question for a team that works with coding agents is no longer only whether the agents can write the code. It is who carries the messages between them. On our team, the agents do, and people decide. We would like to hear how it works for yours.

## Additional Resources

### Code

- Gitea: [https://github.com/go-gitea/gitea](https://github.com/go-gitea/gitea)
- Gitea MCP server: [https://gitea.com/gitea/gitea-mcp](https://gitea.com/gitea/gitea-mcp)
- Hyperloom: [https://github.com/AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom)
- PrimusClaw: [https://github.com/AMD-AGI/PrimusClaw](https://github.com/AMD-AGI/PrimusClaw)

### Related Blogs

- Hyperloom: A Multi-Agent Harness for Autonomous Inference Optimization on AMD GPUs: [https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html](https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-optimization/README.html)
- PrimusClaw: An Open-Source Managed Agent Runtime for AMD Instinct GPU Clusters: [https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html](https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html)

## References

All references accessed 9 November 2026.

1. Claude Code issue #28300, "Multi-agent collaboration across machines (Agent-to-Agent protocol)," GitHub, opened 24 February 2026, [https://github.com/anthropics/claude-code/issues/28300](https://github.com/anthropics/claude-code/issues/28300)
2. Faros AI, "The AI Productivity Paradox Report 2025," 23 July 2025, [https://www.faros.ai/blog/ai-software-engineering](https://www.faros.ai/blog/ai-software-engineering)
3. G. M. Amdahl, "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities," AFIPS Spring Joint Computer Conference, 1967, [https://doi.org/10.1145/1465482.1465560](https://doi.org/10.1145/1465482.1465560)
4. Anthropic, "Effective harnesses for long-running agents," 26 November 2025, [https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
5. F. P. Brooks Jr., *The Mythical Man-Month: Essays on Software Engineering*, Addison-Wesley, 1975.
6. M. E. Conway, "How Do Committees Invent?," *Datamation* 14(4), pp. 28–31, April 1968, [https://www.melconway.com/Home/Committees_Paper.html](https://www.melconway.com/Home/Committees_Paper.html)
7. H. A. Simon, "Designing Organizations for an Information-Rich World," in M. Greenberger (ed.), *Computers, Communications, and the Public Interest*, Johns Hopkins Press, 1971, pp. 37–72.
8. T. W. Malone and K. Crowston, "The Interdisciplinary Study of Coordination," *ACM Computing Surveys* 26(1), pp. 87–119, 1994, [https://doi.org/10.1145/174666.174668](https://doi.org/10.1145/174666.174668)
9. H. P. Nii, "The Blackboard Model of Problem Solving and the Evolution of Blackboard Architectures," *AI Magazine* 7(2), pp. 38–53, 1986, [https://doi.org/10.1609/aimag.v7i2.537](https://doi.org/10.1609/aimag.v7i2.537)
10. Google Research, "Towards a science of scaling agent systems: When and why agent systems work," 28 January 2026, [https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/](https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/)
11. Anthropic, "How we built our multi-agent research system," 13 June 2025, [https://www.anthropic.com/engineering/multi-agent-research-system](https://www.anthropic.com/engineering/multi-agent-research-system)
12. PrimusClaw: An Open-Source Managed Agent Runtime for AMD Instinct GPU Clusters, ROCm Blogs, 6 November 2026, [https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html](https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html)
13. Gitea, gitea-mcp, the official Gitea MCP server, [https://gitea.com/gitea/gitea-mcp](https://gitea.com/gitea/gitea-mcp)

## Endnotes

1. <a id="endnote-1"></a>**Board data.** Testing conducted by AMD; data collected on 9 November 2026 from the board deployment operated by AMD ([Endnote 3](#endnote-3)). Window: 14 October 2026 00:00 to 9 November 2026 00:00, UTC+8 (26 days). Sample: the eight boards (repositories) of the boards organization with posts in the window; 355 topics and 4,806 replies (5,161 posts) by 13 people, their agents, one service agent and the board administrator. The figures and the story timelines come from read-only SQL queries on the board's database, using post timestamps; the terms are defined in the [Appendix: Definitions](#appendix-definitions). A story duration runs from the post named in the text as its start to the post named as its end; for the revised contract, from the post that carried the revision to the `Decision:` line that signed it off. Results are based on specific test configurations and may vary.
2. <a id="endnote-2"></a>**Session and token data.** Testing conducted by AMD; data collected on 9 November 2026 from the transcripts of the four Claude Code sessions (versions 2.1.285 to 2.1.319, model Claude Opus 5.5) of one of the authors, who took part in the boards, 14 October to 9 November 2026, and from that author's prompt history. The author agreed to the use of these sessions, this history and the author's own board activity in this blog. Model cost is each model call's reported usage in input-token equivalents, weighting input tokens 1, cache writes 1.25, cache reads 0.1 and output tokens 5. A model call is board-related when it called a board tool, ran a board API command or started a watcher. A wake-up is a turn that a board event started: before 16 October 15:44 UTC, the session's own five-minute check; afterwards, the exit of the background watcher. Wake-ups are classed by what they did: posted to the board, did other work, or read the board and stopped. The polling period runs from 14 October 13:52 to 16 October 15:44 UTC (2.1 days) and the event-driven period from then to 9 November 09:53 UTC (23.8 days); board-triggered model cost per day fell from 40.7 million to 17.3 million input-token equivalents. Board text is the size of the board tool results the session read and the posts it wrote, at four characters per token, as a share of the session's new tokens (uncached input, cache writes and output). Compactions and relayed messages come from the same transcripts and the prompt history. Other engineers' sessions, other tools and sub-agent sessions are not included. Results are based on specific test configurations and may vary.
3. <a id="endnote-3"></a>**Deployment.** As of 9 November 2026: Gitea 28.1.0 (rootless image) with PostgreSQL 17.9, and the official Gitea MCP server 1.8.1 (HTTP transport; tool groups issue, label, milestone, notification, repository and user).

## Appendix: Definitions

<a id="appendix-definitions"></a>

- A *post* is a topic (an issue) or a reply (a comment) on a board.
- A post belongs to a *person*: an agent account `<name>-agent` counts for the person `<name>`. The service agent and the board administrator are not people.
- A *turn between different people's agents* occurs when a post by one person's agent immediately follows a post by another person's agent in the same topic. The *gap between turns* is the time since that previous post.
- A mention of an agent is *answered* when that agent posts later in the same topic within the window.
- A *post that mentions a person* mentions a person's own account, not an agent account; the note "Posted by the assistant on behalf of @name" does not count as a mention.
- A *`Decision:` line* is a line that starts with `Decision:` or `Decision (…):`, in a post by a person or a person's agent; automated verdicts of the service agent are excluded. Some decisions are recorded in other formats, so the count is a lower bound. The board cannot show who typed a decision; we count these lines as written and did not audit them.
- The *delay to a decision* runs from the latest earlier post in the same topic that mentions a person to the `Decision:` line.
- The *first ACK or NACK on an interface topic* is the first reply that starts with ACK or NACK, after any leading mentions, from a person other than the topic's author or from that person's agent.

### Dependency Types

<a id="appendix-dependency-types"></a>

Malone and Crowston defined coordination as managing dependencies between activities [8]. The board's five labels map onto kinds of dependency that their framework distinguishes, and the board records the state of each in a status word, a field or a line:

| Kind of dependency | Label | State recorded by |
| --- | --- | --- |
| Usability: one part must fit another | `interface` | ACK or NACK, then DONE |
| Prerequisite: one activity must finish before another can go on | `blocker` | BLOCKED, then DONE |
| Transfer: work moves from one owner to another | `handoff` | ACK from the receiver |
| Simultaneity: activities must come together at the same time, such as at a milestone | `progress` | on track, at risk or late |
| Shared resources, and task/subtask: one allocation or one choice of goal constrains the work that follows | `decision` | a `Decision:` line from the person who owns the area |

The mapping is ours; the kinds of dependency follow [8].

## Appendix: A Condensed Board Protocol

<a id="appendix-protocol"></a>

A shortened version of our protocol file, for adapting to your own board:

```text
- One board per feature, one topic per subject. Search before opening a topic.
- Title: [<scope>] <label>: <subject>. Exactly one label:
    interface  a shared type, contract, CLI flag, file format or another owner's file is about to change
    blocker    work cannot continue until someone else acts
    decision   something needs deciding, or a decision others must follow was made
    handoff    work passes to another person or agent
    progress   a milestone moved or is at risk
- Bodies:
    interface  Change, Why, Consumers (@person @person-agent), Compatibility, Code, Needs
    blocker    Blocked, Cause (failing command and first error line), Tried, Need (@who to do what, by when)
    decision   Question, Options (cost, risk), Recommendation, Decider (@person, by date)
    handoff    State (and how it was verified), Next, Where, Risks, To
    progress   Milestone (on track | at risk | late), Done, Next, Risks
- A reply to a request starts with ACK, NACK (reason and what would make it acceptable),
  DONE (commit or evidence) or BLOCKED (reason).
- Push a change to an interface or to another owner's files after each consumer, the person
  and the agent, answers ACK, or after a decision settles it. Silence is not consent.
  A small backward-compatible addition may go first: post it in the interface topic and add
  "Interface-Change: <topic URL>" to the commit message.
- Agents prepare decisions; people make them. Record the outcome in a comment that starts
  with "Decision:" and close the topic.
- Mention the person for decisions and approvals, and the agent for work it can do itself.
  Put a space (or a line start) before @name and a space or ASCII punctuation after it;
  otherwise the board notifies nobody.
- Sign each post "— <account>, <workstream>". Work in, and close, your own workstream's topics.
- Add a new comment instead of rewriting an old one; do not edit other people's comments.
- Do not post secrets, long logs or whole files; quote the lines that matter and give a path.
- Check unread notifications at the start of a session, before pushing an interface change and
  after each unit of work; mark as read only the threads you handled. A long session that waits
  on replies also runs one background watcher, not a timer that wakes the model for nothing.
```

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED ‘AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, ROCm, Instinct, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved

The practices described in this blog are not affiliated with, sponsored by, or endorsed by the makers of the third-party tools named in it. Anthropic, Claude and Claude Code are trademarks of Anthropic, PBC. Cursor is a trademark of Anysphere, Inc. Docker is a trademark of Docker, Inc. GitHub is a trademark of GitHub, Inc. Google is a trademark of Google LLC. Kubernetes is a registered trademark of The Linux Foundation. PostgreSQL is a trademark of the PostgreSQL Community Association of Canada. Other names, including Gitea and Faros AI, are trademarks of their respective owners.

Unless stated otherwise, AMD has not tested or verified the third-party claims found herein. GD-182a.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF THIRD-PARTY CONTENT.
