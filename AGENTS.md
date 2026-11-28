# Development and Collaboration Protocol (Decisions)

## Commits

Each commit should represent a coherent unit of work, and with it the human decisions that determined that work. To that end, commits should follow this structure:

 * Description: A *concise* description of the purpose of the commit and an inventory of what was implemented.
 * Decisions: The nontrivial implementation, architectural, methodological, or experimental choices made by the human (or agent, but it should be noted if the decision was not made by a human), with rationale when appropriate.
 * Open: What was left open or unresolved (decisions, assumptions, uncertainty)?

And, of course, do not invent decisions, alternatives, or rationales to populate the template; omit sections or sub-sections without substantive content.

## Project-Level Decisions

Use `DECISIONS.md` to reflect big changes in the project's methodology, architecture, or experimental protocol. Only update `DECISIONS` if the user tells you to, as this sort of thing usually involves the approval of a majority of the group. And to be explicit: do not reflect ordinary implementations in `DECISIONS`.

## Experiments

Register the experiments that we (the group) plan to perform, before compute is expended. Record configs, results, conclusions, and relevant commit hashes (for substantial local experiments as well as those in the cloud).
