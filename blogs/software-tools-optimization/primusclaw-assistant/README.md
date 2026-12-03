---
blogpost: true
blog_title: "PrimusClaw Assistant: An Open-Source Personal Agent for Engineers, in the Company Chat App"
date: "02 Dec 2026"
author: "Yihan Wang, Chaojun Hou, Zhenyu Gu"
thumbnail: 'primusclaw-assistant-thumbnail.png'
tags: "AI/ML, GenAI"
category: "Software tools & optimizations"
target_audience: "Engineers and engineering teams who work with several AI agents, teams that run agents on their own GPU clusters, and builders of personal agents."
key_value_propositions: "PrimusClaw Assistant is an open-source personal agent on PrimusClaw, AMD's agent runtime for AMD Instinct™ GPU clusters, designed to give each person one assistant in the company chat app that answers from live lookups, researches with checked citations, follows each task it is handed, and brings coding agents' questions to the phone."
language: English
myst:
    html_meta:
        "author": "Yihan Wang, Chaojun Hou, Zhenyu Gu"
        "description lang=en": "Learn how PrimusClaw Assistant, an open-source personal agent, answers, researches, follows up, and works with AI agents from the company chat app."
        "keywords": "PrimusClaw Assistant, PrimusClaw, personal agent, AI assistant, coding agents, chat apps, human-in-the-loop, approvals, AMD Instinct, ROCm"
        "vertical": "AI, Developers"
        "amd_category": "Developer Resources"
        "amd_asset_type": "Blog"
        "amd_technical_blog_type": "Tools, Features, and Optimizations"
        "amd_blog_hardware_platforms": "Instinct GPUs"
        "amd_blog_development_tools": "Open-Source Tools"
        "amd_blog_applications": "Generative AI"
        "amd_blog_topic_categories": "AI & Intelligent Systems"
        "amd_blog_authors": "Yihan Wang, Chaojun Hou, Zhenyu Gu"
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

# PrimusClaw Assistant: An Open-Source Personal Agent for Engineers, in the Company Chat App

An engineer's day does not stay at the desk. A question about a pull request comes up in a meeting, a long experiment finishes at night, and a coding agent stops in a terminal to ask whether it may run a command. Inside a company, the tools that could help usually sit on an isolated network that keeps phones out. What does reach the phone is the company's chat app, which is already on both the laptop and the phone.

**PrimusClaw Assistant is an open-source personal agent: one assistant for each person, in the company's chat app, built on [PrimusClaw](https://github.com/AMD-AGI/PrimusClaw), the open-source agent runtime for AMD Instinct™ GPU clusters.** It is designed to answer questions from live lookups, research a topic with checked citations, take on tasks and follow each one until it is done, send pull requests to colleagues' review agents, and work with the coding agents on a user's own machine, bringing their approval questions to the phone.

PrimusClaw, which we described in an earlier blog [1], is designed to give each agent run a durable session and a sandbox. PrimusClaw Assistant is the default name of the personal agent in the PrimusClaw repository, which is MIT-licensed, with its sandbox control plane under Apache-2.0; a deployment can give it another name with the `PERSONAL_AGENT_BOT_NAME` environment variable. This blog introduces what PrimusClaw Assistant does, why it lives in a chat app, how it divides agent work between sandboxes and a user's own machine, how it is built, and how to run it yourself.

## Takeaways

- **One assistant per person, in the chat app.** Each person gets their own assistant in the company chat app, on phone and desktop. Each task they hand over becomes a work item that the assistant is designed to follow until it is done, speaking up when the person is needed.
- **Answers and research with sources.** The assistant is designed to answer from live lookups and to say when it could not find something out. Its deep research is designed to open the cited sources again and to mark the findings they do not support.
- **Reviews through colleagues' review agents.** A batch of pull requests can go to a colleague's review agent, which reviews under the colleague's GitHub account with their consent, and the assistant follows each one on GitHub.
- **Coding agents within reach of a phone.** With the connector set up, a user can start Claude Code, Codex, or Cursor on their machine from the chat, and Claude Code's approval questions are designed to arrive as cards. In one measured run, the command ran 0.1 seconds after the answer reached the machine ([Endnote 1](#endnote-1)).
- **The chat app is the front door.** Company networks usually keep phones out, and the chat app is already on both the laptop and the phone. The repository ships an adapter for Microsoft Teams; another chat app, such as Slack, needs a new adapter package, which the channel-neutral core is designed to allow.
- **Open source, built on PrimusClaw.** The personal agent, the connector, and the Claw server are MIT-licensed in the PrimusClaw repository [2], and PrimusClaw runs on your own Kubernetes and AMD Instinct™ GPU clusters [1].

## What PrimusClaw Assistant Does

PrimusClaw Assistant is organized around the person: **each person has one assistant, and each task they hand over becomes a work item that the assistant is designed to follow until it is done**. A work item can be a task, a review, or a piece of work on the user's machine. There are no assistant sessions to start or switch, and a plain question is designed to be answered directly. The assistant works in each person's private chat. In a group chat, the assistant answers members who @mention it and takes review requests, while the board, memory, research, and connecting a machine are private-chat features. In the public build, most of these features are disabled by default; Getting Started lists what to turn on.

Table 1 shows what a user might type and what the assistant is designed to do with it.

| In the chat | What the assistant does |
| --- | --- |
| "What failed in the CI of my pull request?" | Looks it up with the user's own GitHub access and answers, or says that it could not find out |
| "Research how other projects test this, and send me a report" | Runs a deep-research task and returns a report as a file, with its citations checked against their sources |
| "In AMD-AGI/PrimusClaw, fix the failing test" | Starts a task in a sandbox, follows it as a work item, and asks before a GitHub write such as opening a pull request or posting a comment |
| "Have `<colleague>` review and merge `<pull request links>`" | Sends the pull requests to the colleague's review agent and follows each one on GitHub |
| "Connect my development environment" | Returns one command that links the user's machine, so that coding agents there can be started and approved from the chat |

**Table 1:** What a user types in the chat and what the assistant is designed to do.

### Questions and Research

**Ask about the work.** The assistant is designed to answer questions about pull requests, issues, CI runs, and the web from live lookups. GitHub lookups use the user's own GitHub access once it is linked, and the assistant is designed to ask the user before performing a write, such as posting a comment or opening a new pull request. The assistant is designed to copy numbers from what it looked up and to say plainly when it could not find something out. The personal agent's worker process holds no model of its own: answers come from the models behind the Claw deployment's gateway.

**Hand off deep research.** A deep-research request breaks a question into a few sub-questions, reads sources with Claw's web tools, and writes a report in which each finding is designed to cite its source. Before the report goes out, the assistant is designed to open the cited sources again, up to 80 sources and 200 findings within four minutes ([Endnote 2](#endnote-2)), and to check each finding against them. The check is made by a model and can be wrong.

Findings that the assistant cannot support are marked as unverified, and findings that it could not check are marked as not checked. A report in which more than 5% of findings are unverified is sent back for one more pass, and the report arrives as a file.

### Work Items and Proactive Messages

A work item is a task, a review, or a piece of work on the user's machine, and it is in progress, waiting for the user, or done. A person can have up to 20 unfinished items of their own at once; `/board` lists them, and finished items stay on it for seven days ([Endnote 2](#endnote-2)).

An assistant that follows twenty things at once must not report on all of them. PrimusClaw Assistant is designed to speak when the user is needed and to stay quiet while the work runs. When a task or a review is waiting for the user and five minutes pass without a message about it, the assistant is designed to tell the user ([Endnote 2](#endnote-2)). Work on the user's machine is designed to report for itself when it needs the user, finishes, or fails.

When the assistant needs a choice, it shows the options as a card, with radio buttons or check boxes and a Send button, and the pick goes back as the user's next message. The option text is designed not to be run as a command, and a typed reply also answers a waiting question card.

In a private chat, the assistant can keep a long-term memory of up to 100 entries ([Endnote 2](#endnote-2)), which `/memory on` and `/memory off` switch, and its replies are designed to follow the language a user chooses with `/lang zh` or `/lang en` (`/lang auto` follows what they write), unless a request names another language. In a group chat, the group's own language setting applies.

### Reviews Through Colleagues' Review Agents

A user can ask the assistant, in a private chat or a group, to send a batch of public pull requests, up to 30 in one request, to a colleague's review agent ([Endnote 2](#endnote-2)): an AI reviewer that acts under the colleague's GitHub account, with their consent. The colleague links their account once with `/github bind`, through GitHub's device flow, and turns on review delegation; the token is designed to be held by the identity service, not by the personal agent. By default, a high-risk approval waits for the colleague to confirm. Requests are limited to the repositories that the deployment allows.

The assistant follows each pull request on GitHub. If the user also asked for a merge, is the pull request's author, and has linked their own GitHub account, the assistant is designed to merge the pull request through that account once the review has approved its latest commit, its CI is green, no review thread is open, and GitHub reports it ready to merge.

### Coding Agents Within Reach of a Phone

Many engineers already run coding agents such as Claude Code, Codex, and Cursor on their own machines. A small connector links them to PrimusClaw Assistant: saying "connect my development environment" in the chat returns one command to run on the machine (see Getting Started). The connector is designed to make outbound HTTPS connections only, to open no inbound port, and to accept a pairing credential that works for that one machine only.

**Dispatch and attach.** A session of Claude Code, Codex, or Cursor on that machine can then be started from the chat. The assistant shows the instruction it is about to send and is designed to send it only when the user confirms, and replies stream back into the chat. By default, a Claude Code or Codex agent asks before it writes a file or runs a command, and the connector starts a Cursor agent read-only. Claude Code sessions started by hand in a terminal show up too: a user can watch one, type into it when it runs in tmux on Linux, or take it over from the chat.

**Approve from the phone.** A coding agent asks for permission before it runs a command, edits a file, or leaves plan mode, and if nobody is at the terminal, it waits. With the approval hooks installed, a question from Claude Code goes to both the terminal and the chat, as a card (Figure 1). The card offers "Yes", "No", and "No, and stop", plus "Always allow (this session)" when Claude Code suggests an allow rule; for a plan, it offers "Approve (ask before edits)" or "Keep planning". **Whoever answers first wins.** A card nobody answers is withdrawn after an hour, and if the connector is not running or is paused, the question stays in the terminal ([Endnote 2](#endnote-2)).

```{figure} ./images/primusclaw-assistant-approval-flow.png
:align: center
:alt: Sequence diagram of one measured Claude Code approval. The question appeared in the terminal and as a card in the chat app, the answer Yes reached the connector 12.2 seconds after the question, and the command ran 0.1 seconds later.

*Figure 1: One Claude Code approval, measured. The question went to the terminal and, as a card, to the chat app; in this run the answer from the card reached the machine 12.2 seconds after the question, and the command ran 0.1 seconds later ([Endnote 1](#endnote-1)).*
```

With Codex, the card appears only after 30 seconds without typing at the terminal, and typing at the terminal withdraws the card; with Cursor, the card offers a decline and a hand-back to the terminal ([Endnote 2](#endnote-2)). Questions with more than four answers, or with several answers at once, stay in the terminal.

Some questions should not be answered from a phone, and the cards are designed for that. Automated sessions and sessions that skip permission prompts send no cards. A card that cannot show a request exactly offers only the ways to decline, and no card is designed to widen permissions beyond the session. The connector asks before it adds the hooks, and `/approvals off` turns the cards off. These are design choices, not guarantees: credential masking is best-effort.

## Why the Front Door Is a Chat App

An isolated company network usually keeps phones out, so a web console on that network, or a new app of our own, is often out of reach from a phone in a meeting room or on the way home. The company's chat app is usually the exception: it is already on the company laptop and the phone, and it already reaches people when they are away from their desks. That is why PrimusClaw Assistant lives in the chat app.

Whether a chat app may carry requests to internal agents is each company's security decision. A request shown on a card is visible in the chat, so the limits of masking described above apply.

The chat app is the front door, not the product. The personal agent's core, which holds the routing, the assistant, the approvals, and what each card shows, is designed to be channel-neutral, and the project's CI checks that it imports no chat-app code [2]. The repository ships one chat adapter, for Microsoft Teams. Another chat app, such as Slack, needs a new adapter package, which the channel-neutral core is designed to allow; none is included.

## Two Places for Agent Work, One Chat

PrimusClaw Assistant runs agent work in one of two places and follows both from one chat (Table 2): long, unattended work runs in sandboxes on the cluster, and work that needs a user's own environment runs on their machine.

| | In a sandbox on the cluster (PrimusClaw) | On the user's machine (through the connector) |
| --- | --- | --- |
| **Typical work** | Long, well-specified tasks: deep research, reviewing a batch of pull requests, long experiments | Work that needs the user's environment: the checkout and its uncommitted changes, build caches, credentials not handed to a sandbox, a specific machine |
| **Which agent** | The agents PrimusClaw runs | The coding agents the user already uses and has configured |
| **Boundary** | The sandbox: platform-wide credentials are designed not to be passed into it, while the calling user's own key is passed in [1] | The user: the agent acts with their privileges |
| **Who approves** | The run's policy: most steps need no question, and the steps it holds, such as a high-risk approval by a colleague's review agent, are designed to wait for a person | The user, request by request: the questions are designed to come to their phone |
| **How the user follows along** | A work item that reports when it needs the user | The live session: watch it, type into it, or take it over |

**Table 2:** Two kinds of agent work, as designed: where each runs, and what or who is the boundary.

The design rule that ties the two together is short: **where the sandbox is the boundary, the agent is designed to run on its own; where you are the boundary, the question is designed to come to you.** In both cases, the assistant follows the work and is designed to come back when the user is needed (Figure 2; the parts are described in How PrimusClaw Assistant Is Built).

How strong the sandbox boundary is depends on the deployment. By default, a PrimusClaw sandbox runs on runc, which shares the host kernel, and the project's security guide lists the hardening settings for stronger isolation [1].

```{figure} ./images/primusclaw-assistant-architecture.png
:align: center
:alt: PrimusClaw Assistant at a glance. A person in a chat app reaches the personal agent through a chat entry function, and the personal agent reaches the Claw server. Below the Claw server are the two places for agent work, sandboxes on the cluster and the person's machine, where a connector links the coding agents and terminal sessions.

*Figure 2: One chat in front, two places behind it: agents in sandboxes on the cluster, and coding agents on the user's machine.*
```

## How PrimusClaw Assistant Is Built

The PrimusClaw repository [2] holds the four parts PrimusClaw Assistant is built on:

- **The Claw server**, which keeps one assistant per person and the work items it follows, and runs sessions and sandboxes. Its API, Brain, and Hands make up the session, harness, and sandbox planes described in our earlier blog [1].
- **The personal agent**, written in TypeScript, which is the chat side: cards, streamed replies, approvals, choices, and language. Its channel-neutral core reaches the chat app through an adapter, and the adapter it ships is for Microsoft Teams. Its default name is PrimusClaw Assistant. It is published as npm packages and a container image.
- **The chat entry**, the Teams adapter's small serverless function, which verifies Microsoft Teams' events and queues them for the personal agent. It is published as a release archive with a checksum.
- **The connector**, published on npm, which links the coding agents and terminal sessions on the user's machine to the Claw server.

The Claw server, the connector, and the personal agent, which carries the chat entry, are each released from the repository under their own tag. All packages are 0.x, so interfaces and configuration may change between minor releases. A deployment adds its own integrations as plugins and turns on the features it uses; in the public build, those features start off (see Getting Started).

## When It Fits

PrimusClaw Assistant fits engineers who want one place to ask questions, hand over work, get reviews, and keep up with their coding agents away from the desk: engineers who want answers and research from the chat, reviewers who receive batches of pull requests, engineers with coding agents on a development machine, and teams that run long agent work on their own GPU clusters. It is not a replacement for the coding agents that engineers already use: for work in a user's own environment, the assistant hands the work to them rather than doing it itself.

## Getting Started

PrimusClaw Assistant's components are in the PrimusClaw repository [2]. To run your own, you bring a Claw deployment with its Primus-SaFE endpoint and, for Microsoft Teams, an Azure Bot, an Azure Service Bus namespace, and an Azure Function app. The personal agent's worker process holds no model, so answers come from the models behind the Claw deployment's gateway. Deploy the Claw server as described in the repository and in our earlier blog [1], then follow the personal agent's [quickstart](https://github.com/AMD-AGI/PrimusClaw/blob/main/personal-agent/docs/quickstart.md), which sets up the chat entry and the bot. For another chat app, the parts to write are an adapter package for the personal agent's core and, depending on how that app delivers its events, a chat entry of its own.

In the public build, the assistant, remote agents, proactive messages, GitHub lookups, web search, and web fetch are off until you turn them on, as are memory, citations in answers, deep research, and review delegation, which also needs GitHub writes turned on.

With an assistant running, connecting a development machine takes one command. Say "connect my development environment" in the chat, and run the line it returns in a terminal on that machine, in the folder your agents may work in. The line looks like this, with your own pairing code and server address:

```sh
npm install -g --no-update-notifier @primusclaw/connector@latest && claw-connector pair ABCD-EFGH-JKMN --server https://claw.example.com/claw-api
```

Running the command is the approval: the code works for one pairing and expires after 10 minutes ([Endnote 2](#endnote-2)). The command installs the connector, sets up the coding agents it finds, asks once whether to add Claude Code's hooks, and starts the connector as a service. The connector needs Node.js 22 or later. To disconnect the machine, say `/agent off <machine>` in the chat or run `claw-connector logout` on the machine. The [connector's README](https://github.com/AMD-AGI/PrimusClaw/blob/main/connector/README.md) covers manual setup and its options.

## Summary

In this blog you explored PrimusClaw Assistant, an open-source personal agent that gives each person their own assistant in the company chat app, on laptop and phone. You saw how it is designed to answer questions from live lookups, hand back research reports whose findings are checked against their sources, follow each task as a work item until it is done, send pull requests to colleagues' review agents, and bring the questions of the coding agents on your own machine to your phone. You also saw where it is designed to run work on its own, inside a sandbox, and where it stops to ask you.

For engineers, this means one place to hand off the questions, research and follow-ups that would otherwise wait until they are back at a desk, while the decisions that need a person still come to them.

PrimusClaw Assistant is the open-source personal agent in the PrimusClaw repository. Start with the personal agent's quickstart to deploy it next to PrimusClaw, which runs on your own Kubernetes and AMD Instinct™ GPU clusters, connect it to Microsoft Teams or write an adapter for the chat app your company uses, and tell us what you would hand to your assistant first. Issues and pull requests are welcome in the PrimusClaw repository, and the earlier PrimusClaw blog [1] describes the agent runtime underneath.

## Additional Resources

### Code

- PrimusClaw, including the PrimusClaw Assistant personal agent and its connector: [https://github.com/AMD-AGI/PrimusClaw](https://github.com/AMD-AGI/PrimusClaw)
- Personal agent quickstart: [https://github.com/AMD-AGI/PrimusClaw/blob/main/personal-agent/docs/quickstart.md](https://github.com/AMD-AGI/PrimusClaw/blob/main/personal-agent/docs/quickstart.md)
- Connector README: [https://github.com/AMD-AGI/PrimusClaw/blob/main/connector/README.md](https://github.com/AMD-AGI/PrimusClaw/blob/main/connector/README.md)

### Related Blogs

- PrimusClaw: An Open-Source Managed Agent Runtime for AMD Instinct GPU Clusters: [https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html](https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html)

## References

All references accessed 12 November 2026.

1. PrimusClaw: An Open-Source Managed Agent Runtime for AMD Instinct GPU Clusters, ROCm Blogs, 6 November 2026, [https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html](https://rocm.blogs.amd.com/software-tools-optimization/primusclaw/README.html)
2. PrimusClaw, GitHub repository, [https://github.com/AMD-AGI/PrimusClaw](https://github.com/AMD-AGI/PrimusClaw)

## Endnotes

1. <a id="endnote-1"></a>**Approval timing.** Testing conducted by AMD on 12 November 2026 with Claude Code 2.1.322, started by hand in tmux in a development container, PrimusClaw connector 0.1.23, and a Claw server and personal agent deployment running that date's builds. The approval was given from a card in Microsoft Teams; whether the Teams client was a phone or a desktop was not recorded. The connector recorded the approval request at 03:12:46.346 UTC and the answer at 03:12:58.502 UTC; the command's output file was created at 03:12:58.604 UTC. The 12.2 seconds include the card's delivery, the user's time to read and answer, and the answer's trip back to the connector; none of these was timed separately. One measured run. Results are based on specific test configurations and may vary.
2. <a id="endnote-2"></a>**Default values.** The values in this blog are those of the PrimusClaw repository at commit [ec8b9fd6](https://github.com/AMD-AGI/PrimusClaw/commit/ec8b9fd68465a6f310c098a6e05c0fd1c5b3c6c0) (13 November 2026): the 80-source, 200-finding, and four-minute citation check and the 5% threshold for sending a research report back; the 20 unfinished items, the seven days a finished item stays on the board, the five-minute notice, and the 100 memory entries; the 30 pull requests per review request; and the one-hour card withdrawal, the 30-second wait for Codex, the four-answer limit for questions shown as cards, and the 10-minute pairing code. The 20 unfinished items, the five-minute notice, and the 100 memory entries can be set per deployment; the others, the 30-second wait for Codex included, are fixed in the code at that commit.

## Disclaimers

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes. THIS INFORMATION IS PROVIDED “AS IS.” AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

PrimusClaw and PrimusClaw Assistant are not affiliated with, sponsored by, or endorsed by Anthropic, Anysphere, GitHub, Microsoft, OpenAI, or Slack Technologies. Anthropic, Claude, and Claude Code are trademarks of Anthropic, PBC. OpenAI and Codex are trademarks of OpenAI. Cursor is a trademark of Anysphere, Inc. GitHub is a trademark of GitHub, Inc. Microsoft, Microsoft Teams, Azure, and TypeScript are trademarks of the Microsoft group of companies. Slack is a trademark and service mark of Slack Technologies, LLC, registered in the U.S. and in other countries. Kubernetes is a registered trademark of The Linux Foundation. Linux is the registered trademark of Linus Torvalds in the U.S. and other countries. Node.js is a trademark of the OpenJS Foundation. npm is a registered trademark of npm, Inc. Other names are trademarks of their respective owners.

Third-party content is licensed to you directly by the third party that owns the content and is not licensed to you by AMD. ALL LINKED THIRD-PARTY CONTENT IS PROVIDED "AS IS" WITHOUT A WARRANTY OF ANY KIND. USE OF SUCH THIRD-PARTY CONTENT IS DONE AT YOUR SOLE DISCRETION AND UNDER NO CIRCUMSTANCES WILL AMD BE LIABLE TO YOU FOR ANY THIRD-PARTY CONTENT. YOU ASSUME ALL RISK AND ARE SOLELY RESPONSIBLE FOR ANY DAMAGES THAT MAY ARISE FROM YOUR USE OF SUCH THIRD-PARTY CONTENT.

AMD, the AMD Arrow logo, AMD Instinct, ROCm, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies. © 2026 Advanced Micro Devices, Inc. All rights reserved.
