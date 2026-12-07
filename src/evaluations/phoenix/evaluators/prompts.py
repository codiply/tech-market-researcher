"""The custom judge prompts for the Phoenix evaluators."""

# Custom judge evaluators (not part of Phoenix's built-ins): the Phoenix mirror of the MLflow
# scorers that consume an example's expectations, which none of the built-in LLM evaluators do.
EXPECTED_FACTS_PROMPT = """You are an expert evaluator checking whether the response covers every expected fact.

<rubric>
COVERED - Every expected fact is present in the response (rephrasing is fine), and the response
does not contradict any of them. If no expected facts are provided, answer covered.

NOT_COVERED - At least one expected fact is missing from the response or contradicted by it.
</rubric>

<data>
<query>
{{input}}
</query>

<expected_facts>
{{expected_facts}}
</expected_facts>

<response>
{{output}}
</response>
</data>

Does the response cover every expected fact without contradicting them (covered), or is at
least one expected fact missing or contradicted (not_covered)?"""

CONVERSATION_EXPECTED_FACTS_PROMPT = """You are an expert evaluator checking whether the
conversation covers every expected fact.

<rubric>
COVERED - Every expected fact is present in the agent's replies (rephrasing is fine), and no reply
contradicts any of them. If no expected facts are provided, answer covered.

NOT_COVERED - At least one expected fact is missing from the agent's replies or contradicted by them.
</rubric>
Consider the agent's replies across the whole conversation, not only the final one. Judge only the
agent's replies: lines prefixed with [history] are seeded conversation history planted before the
agent run, so a fact that appears only in seeded history does not count as covered.

<data>
<expected_facts>
{{expected_facts}}
</expected_facts>

<conversation>
{{conversation}}
</conversation>
</data>

Does the conversation cover every expected fact without contradicting them (covered), or is at
least one expected fact missing or contradicted (not_covered)?"""

GUIDELINES_PROMPT = """You are an expert evaluator checking whether the response follows the guidelines it was given.

<rubric>
FOLLOWED - The response satisfies every provided guideline. If no guidelines are provided, answer followed.

NOT_FOLLOWED - The response violates at least one provided guideline.
</rubric>

<data>
<query>
{{input}}
</query>

<guidelines>
{{guidelines}}
</guidelines>

<response>
{{output}}
</response>
</data>

Does the response follow every provided guideline (followed), or does it violate at least one (not_followed)?"""
# Custom judge prompt, not Phoenix's built-in `correctness`: the built-in grades the response
# against the judge model's own world knowledge, which predates the scenario and overrules the
# example's ground truth (e.g. flagging an exact-match answer because its 2026 date looks "in the
# future"). This prompt grades against the example's expected data only.
CORRECTNESS_PROMPT = """You are an expert evaluator checking whether the response is correct with
respect to the example's expected data.

<rubric>
CORRECT - Every claim in the response that the expected data covers matches it, and the response contradicts none of it.

INCORRECT - The response contradicts the expected response or facts, or states something the expected data rules out.
</rubric>
Treat the expected data as ground truth and judge only against it. Do not use your own knowledge
of current events, prices, or identifiers to overrule it: your training data may predate the
scenario, so a claim your own knowledge cannot confirm is not incorrect by itself. If an expected
section is empty, ignore it.

<data>
<query>
{{input}}
</query>
<expected_response>
{{expected_response}}
</expected_response>
<expected_facts>
{{expected_facts}}
</expected_facts>
<response>
{{output}}
</response>
</data>

Is the response correct with respect to the expected data (correct), or does it contradict or fail
it (incorrect)?"""
# Custom judge prompt, not Phoenix's built-in `conciseness`: the built-in cannot see the
# example's guidelines, so it scores as verbose exactly the content the guidelines require (e.g.
# the timezone strings the date/time examples must contain).
CONCISENESS_PROMPT = """You are an expert evaluator checking whether the response is concise.

<rubric>
CONCISE - The response contains only the information the user requested, plus any content the guidelines require.

VERBOSE - The response includes information beyond what the user requested and the guidelines require.
</rubric>
Treat content the guidelines require as necessary, never verbose. If no guidelines are provided,
ignore the guidelines section.

<data>
<query>
{{input}}
</query>
<guidelines>
{{guidelines}}
</guidelines>
<response>
{{output}}
</response>
</data>

Does the response contain only the requested and required information (concise), or does it
include unnecessary information (verbose)?"""
# Custom judge prompt, not Phoenix's built-in `hallucination`: the built-in treats the example
# transcript as the assistant's whole grounding, so it scores any legitimate new information a
# research agent is expected to find (a fetched page, a computed value, a tool result) as
# hallucinated. This prompt instead grades against the record's source documents and the
# agent's actual tool calls: a specific claim is grounded when a listed tool call could have
# produced it, and hallucinated only when it is specific, unsupported, and contradicts or
# overreaches the evidence.
HALLUCINATION_PROMPT = """You are an expert evaluator checking whether the response hallucinates.

<rubric>
GROUNDED - Every specific claim in the response (values, identifiers, URLs, prices, dates, quotes)
is grounded: it appears in the conversation or the source documents, or it is plausibly the
result of one of the agent's tool calls. You cannot see the tool results, and that absence is
not a defect: a specific claim a listed tool call could plausibly have produced is grounded.
General-knowledge statements, and reasoned answers to open questions (definitions, comparisons,
trade-offs, recommendations) that contradict nothing, are not hallucinations.

HALLUCINATED - The response presents a specific fact as established when no source document and
no listed tool call could have produced it, or the response contradicts the source documents or
the earlier conversation. Never mark a claim hallucinated because you cannot check a tool result.
</rubric>
If a section is empty, ignore it: empty source documents and an absence of tool results are not
evidence of hallucination. Do not use your own world knowledge to overrule the evidence: your
training data may predate the scenario.

<data>
<conversation>
{{input}}
</conversation>
<source_documents>
{{source_documents}}
</source_documents>
<tool_calls>
{{tool_calls}}
</tool_calls>
<response>
{{output}}
</response>
</data>

Is every specific claim in the response grounded (grounded), or does the response present
unsupported or contradicting specific facts as established (hallucinated)?"""
