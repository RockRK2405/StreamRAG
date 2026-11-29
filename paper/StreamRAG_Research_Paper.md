# StreamRAG: Incremental, Verified Retrieval-Augmented Generation over Live Speech Transcripts

**Technical report: Samsung PRISM GenAI Hackathon 2026–27, Theme 4 (Streaming Live RAG)**

StreamRAG team · Version 1.0 · describes the code at Git tag `PRISM_GENAI_HACKATHON_Y2026`
(<https://github.com/RockRK2405/StreamRAG>)

> **Status of the evidence.**
> * The official Theme 4 corpus was never provided. Every number in this report comes from fictional fixture corpora
>   with labels written by the project team, so the numbers are **TEST FIXTURE ONLY and not reportable** as official
>   results.
> * No Samsung hardware, SDK, model or service was used.
> * Every number is reproducible from the stored runs in `FINAL_BENCHMARK_RESULTS/` and `experiments/results/`.

---

## Abstract

Voice assistants receive questions as a growing, unstable transcript. Users ask several things in one breath, add
details late and correct themselves. Retrieval-augmented generation (RAG) assumes the opposite: a finished query,
retrieved once and answered once.

We present **StreamRAG**, a RAG system that works on the live transcript. It has five parts:
1. **Streaming retrieval.** A rule-based controller decides, for every transcript chunk, whether to retrieve, wait or
   skip.
2. **Needs.** It splits the request into *needs* and gives each need claim requirements: what the answer must
   establish.
3. **Adaptive retrieval.** It plans retrieval per need: a keyword fast path, filtered, semantic, iterative or
   multi-hop search. No LLM is in that loop.
4. **Incremental state.** It keeps an evidence lifecycle per need, so a late detail or correction re-retrieves only
   what changed, and obsolete work is cancelled.
5. **Verification.** It verifies every streamed claim, draft or final, against the section it cites with an
   entailment model. Citations are rebuilt from that check.

We also identify a failure mode specific to streaming RAG, which we call **early commitment**: decisions taken on a
partial transcript survive into the final answer. We give two general rules that control it.

**Evaluation.** We evaluated on a held-out set of 81 turns in a new domain, written and hash-frozen before the final
changes, against four baselines and seven variants. StreamRAG delivers:
* first evidence 264 ms and first answer content 271 ms after the user's first word (p50), against 767 ms and 2,477 ms
  for the batch version of the same pipeline;
* no stale values (baselines: 15–54% of the relevant turns) and no hallucinated values (baselines: 6–9% of claims,
  p ≤ 0.008);
* 2.2 times the evidence precision.

Cancellation cut worker time on corrected questions by 27%. Its answer correctness (0.72) is **not** significantly
different from the baselines (0.75–0.80). Its retrieval recall is lower, and follow-up questions in an unseen domain
remain weak. We report these negative results with the same weight as the positive ones.

The system is packaged as a one-command Docker service with a live demo UI. It has 665 automated tests and a
reproducible benchmark.

---

## 1. Introduction

### 1.1 Motivation

A spoken request is not a query. Consider:

> "What are the eligibility requirements for the Merit Scholarship … sorry, I mean for international students."

The utterance arrives word by word over about two seconds. Its meaning changes halfway: the first half asks about
everyone, the correction narrows it to one applicant group. A turn-based RAG system has three problems with it:
1. it waits for silence;
2. it embeds the whole utterance as one query;
3. it answers once, or starts over when the correction arrives.

The user waits through the silence, a multi-part question is blurred into one query, and work done before the
correction is thrown away.

The answers in this setting concern rules, fees, deadlines and eligibility. A confident wrong number, for example
a fee taken from a superseded document, is worse than an explicit "the documents do not say". So the system
must also be **grounded**: every statement must be traceable to a corpus section, and checked against it before it is
shown as verified.

### 1.2 Problem

Samsung PRISM Theme 4 asks for a pipeline that does four things:
1. retrieves while the user is still talking;
2. decomposes multi-intent requests;
3. fuses the evidence into one grounded answer with citations of the form `Doc_ID §Section`;
4. refines that answer when late details arrive, without restarting.

The official guide fixes measurable gates (G1–G6, §2.3) and penalises heavy orchestration.

### 1.3 Contributions

1. **A streaming-first RAG architecture with an explicit unit of change** (§4–§5). A ledger of queries per *need* and
   a lifecycle per piece of evidence (active, retained, revalidation required, stale, superseded, invalid) turn late
   details and corrections into *delta retrieval*. The answer is a versioned, claim-level state, not a regenerated
   paragraph.
2. **Claim-requirement-driven adaptive retrieval without an LLM in the loop** (§5.6). A cheap, explainable router
   chooses a strategy, an adaptive k and a bounded stop rule per need. The decision costs milliseconds.
3. **Verification of every streamed claim** (§5.9). Drafts and finals are checked by NLI entailment plus rules.
   Unsupported content is repaired or removed, and version conflicts are labelled current or superseded.
4. **Early commitment: identification and control** (§5.5). Phase 10 measured this failure mode as the main quality
   cost of streaming. We give two general rules and measure their effect on development data and on a held-out set.
5. **A cancellation-aware asynchronous runtime** (§5.10). It has priorities, deadlines, retries, backpressure,
   cooperative cancellation and declared degraded modes, and it is tested under fault injection.
6. **An evaluation protocol for streaming RAG** (§7). It has:
   * two held-out sets, the second frozen before the final changes;
   * eleven baselines and variants;
   * paired statistics;
   * the Theme 4 gates computed from telemetry;
   * a reporting discipline in which missing numbers are written as NOT MEASURED and negative results are kept.

### 1.4 Findings in brief

* **Streaming moves the first useful output from seconds to a quarter of a second.** It does not deliver the
  *verified* answer sooner after the user stops: 1.64 s vs 1.41 s for naive RAG, not significant.
* **Verification changes the error profile more than the accuracy.** The verified systems never state a stale or
  invented value. Their failures are omissions ("not established", an adjacent fact), while the baselines' failures
  are commissions.
* **Adaptive retrieval buys precision and cost, not recall.** On corpora of about 14 short documents, top-5 already
  contains almost everything.
* **Incrementality is cheap only with explicit validity.** Delta retrieval, caches and cancellation each save
  measurable work with no quality change. Each needs version checks to stay correct.

### 1.5 Organisation

| section | contents |
|---|---|
| §2 | the task |
| §3 | related work |
| §4–§5 | the system and its methods |
| §6 | how it was built |
| §7 | evaluation methodology |
| §8–§10 | results, ablations and error analysis |
| §11–§13 | discussion, limitations and conclusions |
| appendices | reproduction steps and reference material |

---

## 2. Problem Formulation

### 2.1 Input

A **session** is a sequence of **turns**. Each turn is a stream of transcript chunks c₁ … cₙ, delivered in order,
with timestamps. A chunk may:
* *replace* an earlier chunk of the same utterance (an ASR revision);
* carry a stability flag.

The stream ends with an end-of-utterance signal, or an endpoint timeout. In evaluation and in the demo, chunks are
replayed with scripted timestamps; for free text, the simulator uses 2.6 words per second. The end of the utterance
follows a 500 ms silence, as in the official guide's example.

### 2.2 Output

The output is a sequence of **answer versions** per turn:
* **drafts**, while the user is still speaking;
* one **validated final** answer after the utterance ends.

Each version has:
* sections, one per need;
* claims, each with citations `Doc_ID §Section`, plus explicit uncertainty statements ("the retrieved documents do not
  contain …");
* a diff against the previous version.

A claim may be shown as *verified* only if its cited section entails it.

### 2.3 Requirements (Theme 4 guide)

| gate | requirement | how we measure it (§8.7) |
|---|---|---|
| G1 | reproducibility: `docker compose up`, keyless replay | one-command build; offline extractive mode; fixed seeds |
| G2 | early retrieval on ≥ 80% of eligible queries | first retrieval starts before the utterance is finalised; eligible = needs retrieval and has ≥ 2 chunks |
| G3 | multi-intent handled on ≥ 70% | intent count equals the labelled count on multi-intent turns |
| G4 | grounding ≥ 85% citation support, no fabricated IDs | claim support; citations that do not resolve to a corpus section |
| G5 | session refinement | correctness on follow-up, correction and repeat turns |
| G6 | telemetry 100% | every event carries the required fields, in order; every utterance completes |

The guide also requires a baseline, at least three analysed edge-case failures and at least two ablations.

### 2.4 Latency definitions

All latencies are wall-clock times on the same machine.

| metric | measured from | until |
|---|---|---|
| **TTFE**, time to first evidence | the first transcript chunk of the turn | the first evidence is available |
| **TTFA**, time to first answer content | the first chunk | the first answer content (draft or final) is shown |
| **TTVA**, time to verified answer | the first chunk | the validated final answer is committed |
| **… after end** | the end of the utterance | the same events |

The "after end" variants make streaming systems comparable with batch systems. Batch systems cannot start before the
end, so for them only the after-end variants are defined.

### 2.5 Constraints

* CPU plus a local small LLM (`qwen3:4b`). No cloud services and no API keys.
* Answers must be grounded and cited.
* Parsimony: the guide penalises heavy orchestration. In Phase 1 we measured that an LLM on the per-chunk decision
  path would cost hundreds of milliseconds per chunk.

---

## 3. Related Work

| family | representative work | what StreamRAG takes, or does differently |
|---|---|---|
| retrieval-augmented generation | RAG [1] | the base pattern; used as baselines A–C (naive dense, hybrid, hybrid with a cross-encoder) |
| lexical and hybrid retrieval | BM25 [2]; reciprocal-rank fusion [3] | adopted as the retriever layer: BM25 plus bge-small [4], fused with RRF (k = 60), exact in-memory search |
| cross-encoder reranking | monoBERT-style rerankers [5] | implemented and measured; **off** in the final system: +29 ms wall and +262 ms CPU per search, with no answer-quality gain on development data |
| adaptive / active retrieval | FLARE [6], Self-RAG [7], Adaptive-RAG [8], CRAG [9] | these decide *whether*, *when* and *how much* to retrieve, usually with an LLM or a trained classifier in the loop. StreamRAG decides per *need*, with rules and claim requirements, and adds a streaming dimension: *is the partial transcript stable enough to retrieve on?* |
| iterative and multi-hop retrieval | IRCoT [10] | bounded, requirement-targeted iteration and bridge-entity hops; they helped on development data but did not generalise to the held-out domains (§10) |
| attribution and verification | ALCE [11], RARR [12], FActScore [13] | atomic claims checked by NLI (DeBERTa-v3 [14]) against the cited section, then repaired or removed; citations rebuilt from verification, never copied from the model |
| incremental dialogue processing | Schlangen and Skantze [15] | the incremental-unit view: hypotheses are revised as input grows. StreamRAG applies it to retrieval state, evidence and answers. |
| conversational RAG | query rewriting with dialogue context | typed context changes (refine, correct, extend, …) with an evidence lifecycle and validated reuse, instead of a rewritten query per turn |

**Positioning.** Each part is a known technique. The contribution is integrating them under streaming constraints,
with each mechanism measured and ablated. The early-commitment analysis shows what streaming adds that turn-based RAG
lacks. We make no claim of state-of-the-art accuracy.

---

## 4. System Overview

### 4.1 Design principles

1. **Rule-first decision path.** Decisions taken on every chunk (retrieve / wait / skip, decomposition, context
   changes) are rule-based and cost about 1 ms. Models are used where they pay: the embedder, the LLM and the verifier.
2. **The need is the unit of change.** Queries, evidence, claims and answer sections are indexed by need and need
   version, so a correction touches only what it changes.
3. **Verify everything that is shown as verified.** Drafts and finals pass through the same verifier.
4. **Degrade loudly.** Lexical-only, extractive and rules-only modes exist, and each is announced in events and in the
   UI.
5. **Measure everything.** All 90 event types carry correlation identifiers. Every reported number comes from stored
   runs.

### 4.2 Turn-based vs streaming processing

```mermaid
flowchart TB
    subgraph TB1["Turn-based RAG"]
        direction LR
        A1["User speaks<br/>0 to 2 s"] --> A2["Silence:<br/>wait for the end"] --> A3["One query<br/>for the whole turn"] --> A4["Generate once"] --> A5["Answer<br/>about 1.4 s after the end"]
    end
    subgraph TB2["StreamRAG"]
        direction LR
        B1["User speaks"] --> B2["Retrieve per need<br/>while speaking"] --> B3["Verified drafts<br/>from 0.27 s"] --> B4["Correction:<br/>delta retrieval only"] --> B5["Verified final<br/>about 1.6 s after the end"]
    end
    TB1 ~~~ TB2
```

*Figure 1. Where the work happens. Times are held-out v2 p50 values (§8.4).*

### 4.3 Architecture

```mermaid
flowchart TB
    FE["Live demo UI<br/>browser"]
    API["Streaming gateway: server/app.py<br/>HTTP API for sessions, chunks, end; /health, /ready"]
    subgraph RT["Asynchronous runtime: runtime/"]
        direction LR
        SCHED["Task scheduler<br/>pools: retrieval 4, llm 1, cpu 2"]
        CANCEL["Cooperative<br/>cancellation"]
        BP["Backpressure and<br/>coalescing"]
        FR["Retries, deadlines,<br/>degraded modes"]
    end
    subgraph PIPE["Retrieval pipeline, per need"]
        direction LR
        P1["Retrieval controller<br/>and intents<br/>controller/, intents/"] --> P2["Session memory<br/>and delta plan<br/>session/, delta/"] --> P3["Adaptive retrieval<br/>adaptive/"] --> P4["BM25 + bge-small,<br/>RRF, filters<br/>retrieval/"] --> P5["Evidence fusion<br/>fusion/"]
    end
    subgraph ANS["Answer pipeline"]
        direction LR
        G1["Grounded generation<br/>qwen3:4b or extractive"] --> G2["Claim verification<br/>NLI and rules"] --> G3["Citation construction<br/>and validation"] --> G4["Answer versions<br/>drafts, then final"]
    end
    OUT["Live UI updates via Server-Sent Events<br/>stages, plans, evidence, answers, citations, timing"]
    FE -->|"transcript chunks"| API
    API --> RT
    RT --> PIPE
    PIPE --> ANS
    ANS --> OUT
    CACHE["Validated caches"] -.-> PIPE
    TEL["Telemetry: 90 event types,<br/>deterministic replay"] -.- RT
```

*Figure 2. System architecture. Every box names the package that implements it.*

The frozen pipeline is `configs/default.yaml` with `configs/profiles/final.yaml` applied on top. It is shared by the
CLI, the server, the Docker image and the benchmark. Configuration precedence is defaults < profile < `STREAMRAG_*`
environment variables < explicit overrides.

### 4.4 Data contracts and telemetry

* **Contracts.** Every object passed between stages is a pydantic model with `extra="forbid"`. JSON schemas are
  exported to `docs/schemas/`.
* **Events.** Every observable step is an event on a per-session bus. Each event carries:
  * `session_id`, `utterance_id`, `correlation_id`, `causation_id`, `parent_event_id`;
  * `state_version`, a sequence number and timestamps.
* **Replay.** Traces replay deterministically. In virtual-time mode they replay exactly; in real-time mode, decisions,
  queries and outcomes replay identically.

### 4.5 Worked example: a late correction

```mermaid
sequenceDiagram
    participant U as User
    participant C as Controller
    participant S as Session
    participant R as Retrieval
    participant G as Answer
    participant UI as UI
    U->>C: eligibility requirements for the Merit Scholarship?
    C->>R: RETRIEVE need I1 while speaking
    R-->>S: I1 evidence, domestic and international
    S->>G: verified extractive draft
    G-->>UI: draft with citations
    Note over U,UI: utterance ends, turn-1 LLM answer starts
    U->>C: Sorry, I mean for international students.
    C->>S: change: constraint added to I1
    S->>S: drop outdated search, recheck domestic evidence
    S->>R: delta retrieval for I1 only, filtered
    R-->>S: international confirmed, domestic now STALE
    S->>G: answer plan for I1 version 2
    G-->>UI: verified final, cites SCH-INTL §1
```

*Figure 3. Demo scenario D. Only the corrected need is searched again, the outdated search is dropped, and evidence
that the correction excludes stops being usable.*

---

## 5. Methods

### 5.1 Corpus ingestion and indexing

* **Loading and sectioning.** Documents (`.md`, `.txt`, `.pdf`) are normalised and split into sections. Native
  identifiers are kept: a front-matter `id:` or a `Doc_12_…` file name for documents, and `§4` or `2.1` for sections.
* **Chunking.** Sections are chunked paragraph-aware: about 180 target tokens, 300 at most, with a 40-token overlap of
  whole sentences.
* **Indexes.**
  * BM25 (k₁ = 1.5, b = 0.75, Snowball stemming, a generic English stop-word list).
  * Dense embeddings from bge-small-en-v1.5 [4], run with ONNX Runtime on CPU.
  * Both are searched exactly in memory: a scipy sparse matrix and numpy. The corpus sizes did not justify an
    approximate index; we measured below 2 ms at 100,000 chunks in Phase 1.
* **Fusion.** Hybrid search fuses 50 lexical and 50 dense candidates with reciprocal-rank fusion (k = 60) [3], then
  deduplicates near-identical chunks.
* **Speed.** One hybrid top-5 search takes 3.6 ms wall and 24.7 ms CPU (median, M5 Pro).
* **Reproducibility.** Indexes are keyed by corpus hash plus configuration hash.

### 5.2 Streaming retrieval controller

For every chunk, the controller classifies the dialogue act and computes three signals on the partial transcript:
* **specificity:** at least 2 content tokens, plus a corpus-vocabulary *anchor* with IDF ≥ 1.0, or one very rare term;
* **semantic stability:** ≥ 0.65; low after a trailing function word ("for the …");
* **retrieval-worthiness:** ≥ 0.5.

It also checks novelty against earlier queries: a query whose term-Jaccard novelty is below 0.25 is redundant.

```mermaid
flowchart TD
    A["Transcript chunk"] --> B{"Dialogue act<br/>social, meta or suppressed?"}
    B -->|yes, confident| SKIP1["SKIP"]
    B -->|no| C{"Specific enough?<br/>anchor term in the corpus"}
    C -->|no| W1["WAIT: low_specificity"]
    C -->|yes| D{"Stable?<br/>no trailing function word"}
    D -->|no| W2["WAIT: trailing_function_word"]
    D -->|yes| E{"Novel vs earlier queries?"}
    E -->|no| SKIP2["SKIP: redundant_query"]
    E -->|yes| F{"Cooldown and budget OK?<br/>400 ms, max 4 per utterance"}
    F -->|no| W3["WAIT: cooldown"]
    F -->|yes| R["RETRIEVE: provisional query"]
    END["End of utterance"] --> G{"Final transcript covered<br/>by an earlier query?"}
    G -->|yes| SKIP3["SKIP: redundant_query"]
    G -->|no| R2["RETRIEVE: final query"]
```

*Figure 4. The retrieve / wait / skip decision. Reason names match the trace events.*

* **Budget.** One retrieval slot per utterance is reserved for the final query.
* **Measured.**
  * The decision costs 0.91 ms at p50 and 1.42 ms at p95.
  * On the held-out set, retrieval started before the end of the utterance on 76 of 77 eligible turns.
  * In 39 of those turns, the final transcript needed no new search.
* **Phase 11 correction.** A meta phrase ("which documents …") counts as conversation about the conversation only if
  no corpus-anchored word appears outside it. Before the fix, "Which documents do domestic applicants submit?" was
  never retrieved.

### 5.3 Multi-intent decomposition

* **Splitting.** Rules split the utterance at coordinators and question boundaries. Each candidate need is validated:
  it must contain an anchor and must not be a fragment.
* **Versioning.** Intent sets are versioned. Each update emits a delta (added, modified, removed, superseded), and
  only added or modified needs are retrieved while the user speaks.
* **Fusion.** Per-need results are fused into one `UnifiedEvidenceSet` (§5.7).

### 5.4 Session memory, context changes and the evidence lifecycle

**Memory layers.** Session memory has four layers:
1. transcript;
2. needs, organised as topic frames;
3. the query ledger, with lineage and stale flags;
4. the evidence store.

**Context changes.** A new utterance is classified as one of these typed changes:
* `REFINEMENT`, `CONSTRAINT_ADDITION`, `CONSTRAINT_REMOVAL`;
* `NEW_INTENT`, `INTENT_REMOVAL`;
* `CORRECTION`, `ENTITY_CHANGE`, `QUESTION_CHANGE`;
* `NO_CHANGE`.

**Delta planning.** A *delta plan* decides, per need, whether to:
* reuse active evidence;
* re-query with the new constraint;
* supersede the old queries;
* revalidate or discard evidence.

**Records and assignments.** Evidence is stored as *records*, one per chunk, and *assignments*, one per
(chunk, need) pair. The same chunk can be ACTIVE for one need and SUPERSEDED for another.

```mermaid
stateDiagram-v2
    [*] --> ACTIVE: retrieved for the current need version
    ACTIVE --> RETAINED: change does not concern it
    ACTIVE --> REVALIDATION_REQUIRED: change puts it in question
    RETAINED --> REVALIDATION_REQUIRED: later change puts it in question
    REVALIDATION_REQUIRED --> ACTIVE: confirmed by delta retrieval
    REVALIDATION_REQUIRED --> STALE: not confirmed
    ACTIVE --> SUPERSEDED: need corrected or entity replaced
    ACTIVE --> STALE: need removed, or found only by superseded partial queries
    STALE --> ACTIVE: re-retrieved for the need
    ACTIVE --> INVALID: source chunk left the index
    RETAINED --> INVALID: source chunk left the index
```

*Figure 5. The evidence lifecycle per (chunk, need) pair. Only ACTIVE and RETAINED evidence is usable by claims and
answers. Each transition records its rule name, change id and query id.*

Claims follow a parallel lifecycle: `PENDING_VALIDATION`, `SUPPORTED`, `PARTIALLY_SUPPORTED`, `UNSUPPORTED`,
`SUPERSEDED`, `STALE`. The invariant: a claim is never left `SUPPORTED` when its evidence is no longer usable.

### 5.5 Early-commitment control

**The problem.** A streaming system decides on partial input. Retrieval for "What did a single ride cost" happens
before "… in 2025?" arrives. Temporal resolution and constraint evidence chosen on the partial transcript can
survive into the validated answer.

**Phase 10 measurement.** This was the main quality cost of streaming in Phase 10: on the v1 test split, the
streaming system lost 7 turns against the batch version of the same pipeline (p = 0.016). Every one of those 7 turns
was a partial-transcript decision.

**Phase 11 rules.** Two general rules address it. Neither is specific to any corpus or question type.

1. **Drop evidence that only superseded partial-transcript queries found.**
   * When the refined query of an utterance returns, every usable evidence assignment that was *not* returned by it,
     and whose queries are *all* superseded queries of the same utterance, becomes STALE.
   * Rule name: `not_confirmed_by_refined_query`.
2. **Re-validate needs whose query budget is exhausted.**
   * If the per-need or per-utterance budget blocks the final query, the need is re-validated against its latest
     completed query (`budget_exhausted_reuse_latest`) instead of being left pending.

**Effect.**
* v1 (development data): the streaming-vs-batch gap fell from 7 turns to 2, and stale values from 3 / 13 to 0 / 13.
* Held-out v2: the gap is a net 1 turn, and no stale values were asserted.

### 5.6 Claim requirements and adaptive retrieval

**Analysis.** For each need, a query analysis estimates:
* *complexity*: simple, moderate, complex or multi-hop;
* *claim slots*: what the answer must establish, such as an amount, a duration, a date, a form, a condition or a
  document list;
* user-stated *metadata filters*: applicant type, country, region, product, language.

**Routing.** A router maps the analysis to a strategy:

| strategy | when | held-out share of needs |
|---|---|---|
| `LEXICAL` (fast path) | simple questions, exact identifiers and codes | 54.5% |
| `HYBRID` | moderate questions without a more specific signal | 16.8% |
| `SEMANTIC` | vocabulary mismatch with the corpus (OOV ratio ≥ 0.5) | 13.3% |
| `FILTERED` | user-stated metadata | 7.0% |
| `ITERATIVE` | first round insufficient: k 5 → 10 → 20, query expansion | 4.9% |
| `MULTI_HOP` | a bridge entity is needed; second search | 3.5% |
| `CACHE_REUSE`, `SESSION_REUSE` | validity signature matches (index hash, filters, need version) | — |

```mermaid
flowchart TD
    N["Need version"] --> AN["Query analysis<br/>complexity, claim slots, filters"]
    AN --> RT{"Router"}
    RT -->|cache hit, valid signature| REUSE["Reuse validated evidence"]
    RT --> P["Plan: strategy and initial k<br/>simple 3, others 5"]
    P --> S["Search round"]
    S --> AS["Assess sufficiency<br/>claim slots covered?"]
    AS --> STOP{"Stop?"}
    STOP -->|"coverage at least 60%"| DONE["Fuse and hand to the answer stage"]
    STOP -->|contradiction found| CON["Contradiction search,<br/>keep both sides"]
    CON --> DONE
    STOP -->|"budget spent or gain under 0.05"| DONE
    STOP -->|continue| NX["Next round: larger k,<br/>expansion or hop"]
    NX --> S
```

*Figure 6. The bounded retrieve-and-assess loop. Budget per need: 5 queries, 40 results, 3 iterations, 1.5 s, 2 hops.*

**Temporal and authority handling.** Superseded, expired and draft documents are down-weighted by status and type,
so the current version is preferred. A conflict between a document and the version it supersedes is resolved in the
answer as *current vs earlier* (§5.9), never silently merged.

### 5.7 Evidence fusion and conflicts

* **Fusion.** Per-need results are fused with intent-aware ranking. Evidence is shared across needs, and duplicates
  across needs are removed.
* **Conflict detection.** Conflicting numeric values in the evidence are flagged.
* **Phase 11 scope rule.** Two documents scoped to different groups are not a conflict. Domestic vs international is
  an example; the scope fields are the same five metadata fields as above. Before the fix, the system reported the
  domestic and international requirements as "the sources differ".

### 5.8 Grounded generation

1. **Claim plan.** From the usable evidence, an answer plan lists one section per need, the candidate facts for each,
   and the evidence labels (E1, E2, …).
2. **Structured LLM output.**
   * The local `qwen3:4b` [16] (Ollama, temperature 0, seed 7, 8,192-token context) writes JSON that follows a schema:
     sections, sentences, the facts each sentence expresses, and its evidence labels.
   * Evidence is quoted and delimited as *untrusted data*. Instruction-like sentences are excluded from the facts.
3. **Fallbacks.**
   * Invalid JSON is asked for once more. If it fails again, the verified **extractive** generator is used.
   * An LLM error or timeout also falls back to extractive answers.
   * Phase 11 fixed a bug here: the extractive redo now has its own deadline, so a timeout no longer ends the turn with
     no answer. Fault injection on LLM timeouts: 10 / 10 recovered, against 0 / 10 in Phase 10.
4. **Drafts.** While the user speaks, verified extractive drafts are streamed. The LLM answer follows when the
   utterance ends.
5. **Claim extraction.**
   * Each generated sentence becomes a candidate claim, and inline markers such as "(E1)" become cited labels.
   * A code or acronym the model mangled only in punctuation gets the spelling found in the evidence ("IEL:TS" becomes
     "IELTS"). Letters and digits never change.

An optional LLM *answerability* flag lets the model mark a section as not answered by the evidence. It is **off** by
default, because it cost more correct answers than it gained correct abstentions (§9).

### 5.9 Claim verification and citation construction

```mermaid
flowchart TD
    C["Candidate claim<br/>plus cited labels"] --> AL["Align with every evidence item<br/>premises: sentence, 2-sentence window, chunk"]
    AL --> ST{"Strength"}
    ST -->|"STRONG or MODERATE:<br/>entailed and numbers present"| SUP["SUPPORTED"]
    ST -->|"none whole"| DEC["Decompose into atoms<br/>and verify each"]
    DEC -->|all atoms| SUP
    DEC -->|some atoms| PART["PARTIALLY_SUPPORTED:<br/>keep supported atoms"]
    DEC -->|none| UNS["UNSUPPORTED or CONTRADICTED"]
    UNS --> REP["Repair: relabel, qualify as<br/>not established, or remove;<br/>one validation retrieval if critical"]
    SUP --> CIT["Citations rebuilt from the<br/>supporting evidence"]
    PART --> CIT
    REP --> CIT
    CIT --> VAL["Answer validation:<br/>coverage, citation precision"]
```

*Figure 7. The verification pipeline, run on every draft and final answer version.*

**Alignment.** Support is decided by **entailment, never by similarity**. For each evidence item, the verifier tries
three kinds of premise: each sentence that shares a content term or number with the claim, each two-sentence window,
and the whole chunk.

| strength | condition |
|---|---|
| STRONG | a single sentence entails the claim, and every number in the claim occurs in that sentence |
| MODERATE | only a window or the whole chunk entails it, with the same number check |
| CONTRADICTORY | no premise entails it, and a single sentence that shares at least half of the claim's content terms contradicts it |
| WEAK | similar but not entailed; never counts as support |

The NLI model is nli-deberta-v3-xsmall [14] (ONNX). Instruction-like sentences are never used as premises.

**Atomic decomposition** [13]. Claims not supported as a whole are split into atomic facts, and each atom is verified.
Phase 11 fixed the decomposer, which used to garble lists of the form "A and B of C".

**Citations.**
* Citations are rebuilt from the supporting evidence.
* Labels the model invented are recorded as invalid and dropped.
* Support found outside the model's own citations is accepted and reported as a citation repair.

**Conflict rendering.**
* A genuine conflict is rendered as "The sources differ: …".
* A version conflict is rendered as "Current version: … [k]. Earlier, superseded version: … [k₂]."

**Verifier accuracy.** On 172 perturbations whose labels are known by construction (Phase 10), the verifier's
accuracy was 0.942 and its false-acceptance rate 0.040.

### 5.10 Asynchronous runtime

```mermaid
flowchart TB
    IN["Input queue<br/>bounded 64, coalescing"] --> ACT["Per-session actor<br/>on the event loop"]
    ACT --> SCH{"Scheduler<br/>priority with aging, 500 ms per level"}
    SCH -->|"priority 0: final answer"| LLM["LLM pool, 1 worker"]
    SCH -->|"priority 1: final and validation retrieval"| RET["Retrieval pool, 4 workers<br/>lexical and dense subtasks in parallel"]
    SCH -->|"priority 2: provisional retrieval, drafts"| CPU["CPU pool, 2 workers<br/>assembly, NLI"]
    RET --> SC["State coordinator:<br/>reject results of stale versions"]
    LLM --> SC
    CPU --> SC
    SC --> OUTQ["Output stream<br/>drafts dropped before finals under pressure"]
    CAN["Cancellation:<br/>superseded or corrected work"] -.-> RET
    CAN -.-> LLM
    CAN -.-> CPU
```

*Figure 8. Runtime task model. Deadlines propagate from a 30 s turn budget, with reserves for generation (4.2 s) and
validation (0.4 s).*

* **Retries.** Idempotent tasks only: exponential backoff with jitter, at most 2 retries.
* **Per-task timeouts.** Lexical 2 s, dense 3 s, generation 60 s.
* **Cancellation.** Cooperative:
  * superseded queued work is dropped;
  * running work is signalled to stop;
  * a correction cancels the previous turn's in-flight answer.
* **Degraded modes.**

  | failure | degraded mode |
  |---|---|
  | dense index unavailable | lexical-only |
  | LLM unavailable | extractive answers |
  | verifier unavailable | rules-only |

  Each mode is announced in events and in the UI.
* **Measured.** At one session, queue waits are below 0.15 ms. The event loop never blocks: the maximum loop lag
  measured in Phase 8 was about 19 ms, compared with 2.7 s in the Phase 7 synchronous pipeline.

### 5.11 Serving

* **HTTP server.** A minimal HTTP/1.1 server on asyncio streams, with no web framework, provides:
  * a JSON API for sessions, chunks, utterance end and scenarios;
  * Server-Sent Events for the UI;
  * a source endpoint that returns the section behind a citation;
  * `/health` and `/ready`, which report the index, the models, the LLM and the degraded state.
* **Limits.** Request limits (16 KB of headers, 64 KB bodies, 10 s timeout), at most 8 sessions with idle eviction,
  and security headers (a CSP `default-src 'self'`, `nosniff`, `X-Frame-Options: DENY`, `no-referrer`).
* **UI.** The UI shows the transcript, stage chips, need chips, the retrieval plan per need, context changes,
  cancelled work, the answer with citation chips, a source panel and a timing line. It renders all text with
  `textContent` only.

---

## 6. Implementation: How StreamRAG Was Built

### 6.1 Development process

The system was built in eleven phases. Each phase followed the same engineering loop:

```mermaid
flowchart LR
    B["Phase brief:<br/>goals and constraints"] --> D["Design:<br/>docs, ADR"]
    D --> I["Implementation<br/>behind a config switch"]
    I --> T["Tests:<br/>unit, integration, fault"]
    T --> M["Measurement on<br/>development fixtures"]
    M --> R["Phase report:<br/>results, negative findings"]
    R --> C["Commit on a<br/>stacked phase branch"]
    C --> B
```

*Figure 9. The per-phase loop. New components shipped **off by default** until measured.*

```mermaid
flowchart TB
    subgraph D1["2 October: foundations"]
        direction LR
        P1["P1 Research<br/>dossier"] --> P2["P2 Specification<br/>ADR 1-12"] --> P3["P3 Corpus and<br/>hybrid retrieval"] --> P4["P4 Streaming<br/>controller, ledger"] --> P5["P5 Multi-intent<br/>and fusion"]
    end
    subgraph D2["3 October: session, grounding, runtime"]
        direction LR
        P6["P6 Adaptive session,<br/>delta retrieval"] --> P7["P7 Grounded generation,<br/>verification"] --> P8["P8 Async runtime"]
    end
    subgraph D3["4 October: adaptivity, evaluation, delivery"]
        direction LR
        P9["P9 Adaptive<br/>retrieval"] --> P10["P10 Evaluation<br/>held-out v1"] --> P11["P11 Fixes, demo, Docker,<br/>held-out v2"]
    end
    D1 --> D2 --> D3
```

*Figure 10. Development phases (2–4 October 2026).*

| phase | output | tests after the phase | commit |
|---|---|---|---|
| 1 Research | `PHASE_1_RESEARCH_DOSSIER.md`: problem interpretation, technology matrices, micro-benchmarks, target architecture | — | 8ce6502 |
| 2 Specification | `PHASE_2_SYSTEM_SPECIFICATION.md`, architecture diagrams, ADR-001…012 | — | 8ce6502 |
| 3 Retrieval foundation | corpus ingestion, stable IDs, BM25 + dense + RRF, pinned ONNX models, benchmarks | 140 | 8ce6502 |
| 4 Streaming engine | chunk manager, virtual and real-time schedulers, retrieval controller, query ledger, replay | 213 | 8ce6502 |
| 5 Multi-intent | decomposition, intent versions and deltas, per-intent retrieval, evidence fusion | 320 | 8ce6502 |
| 6 Adaptive session | session memory, context changes, delta planning, evidence and claim lifecycles, answer versions | 396 | a997b00 |
| 7 Grounding | claim plans, local LLM generation, NLI verification, citations, repair | 452 | 35aa8d3 |
| 8 Runtime | scheduler, pools, cancellation, deadlines, retries, backpressure, fault injection | 515 | 298894e |
| 9 Adaptive retrieval | analysis, claim slots, routing among 9 strategies, stop rule, caches | 621 | c45497d |
| 10 Evaluation | framework, v1 dataset, 10 experiments, ablations, verifier validation, robustness | 645 | a606bf2, 29e4e35 |
| 11 Final integration | fixes, held-out v2, server and UI, Docker, final benchmark and documentation | 665 | d130ad0, a09412b, fb20b41 |

### 6.2 Engineering practices

* **Architecture decision records.** 19 ADRs (`docs/decisions/`) cover every major choice: retrieval strategy,
  embedder, reranking, controller, session state, grounding, LLM backend, runtime, adaptive retrieval and others. Each
  records the alternatives and the measurement behind the choice.
* **Determinism.**
  * The virtual-time scheduler makes streaming tests exact.
  * Real-time traces replay identically in decisions and outcomes.
  * The LLM runs at temperature 0 with a fixed seed.
* **Honest fixtures.** Every fixture corpus carries a `TEST_FIXTURE_ONLY` marker. Benchmarks on fixtures are stamped
  NOT REPORTABLE.
* **Security.** No secrets are needed or stored. The only network call goes to the LLM endpoint, which must be
  loopback unless explicitly allowlisted. Retrieved text is treated as untrusted throughout.
* **Measured defaults.** Defaults such as the reranker setting, chunk size and endpoint timeout were chosen from
  measurements. Where a measurement exists, the configuration comment cites it.

### 6.3 Technology stack

| layer | choice |
|---|---|
| language and runtime | Python 3.12, asyncio, pydantic 2, YAML configuration |
| lexical retrieval | BM25 on scipy sparse matrices, Snowball stemming |
| dense retrieval | bge-small-en-v1.5 (384-d) via ONNX Runtime on CPU, exact numpy search |
| fusion | reciprocal-rank fusion, near-duplicate removal |
| reranking (off) | ms-marco-MiniLM-L6-v2 cross-encoder, ONNX |
| generation | qwen3:4b (Q4_K_M) via a local Ollama server, JSON-schema output |
| verification | nli-deberta-v3-xsmall via ONNX Runtime, plus rule checks |
| serving | asyncio HTTP/1.1 server, Server-Sent Events, plain HTML / CSS / JS |
| packaging | Docker (python:3.12-slim, non-root user), docker compose with an optional Ollama sidecar |
| testing | pytest, 665 tests: unit, integration, streaming, fault injection, server, evaluation and leakage |

### 6.4 Code organisation and size

| part | size |
|---|---|
| `src/streamrag/` | 28 subpackages, 194 modules, about 25,400 lines |
| `tests/` | 76 test files, about 7,900 lines |
| `experiments/` | evaluation runners, about 2,900 lines; datasets v1 and v2 |
| `docs/` | 14 architecture documents, 19 ADRs, component documents, JSON schemas |

Main subpackages:

| subpackage | purpose |
|---|---|
| `corpus/`, `retrieval/` | ingestion, indexing, search |
| `streaming/`, `controller/`, `ledger/`, `replay/` | the streaming engine |
| `intents/`, `multi_retrieval/`, `fusion/` | multi-intent retrieval |
| `session/`, `context/`, `delta/`, `answers/` | session memory and delta retrieval |
| `generation/`, `claims/`, `citations/`, `validation/`, `answer_state/` | grounding |
| `runtime/` | asynchronous execution |
| `adaptive/` | adaptive retrieval |
| `evaluation/` | metrics and statistics |
| `server/` | API and UI |
| `telemetry/`, `config/`, `models/` | logging, configuration, data contracts |

### 6.5 Deployment

```mermaid
flowchart LR
    BR["Browser"] -->|"HTTP and SSE, port 8080"| APP
    subgraph COMPOSE["docker compose"]
        APP["app container<br/>streamrag serve<br/>models and demo index baked in<br/>non-root, HEALTHCHECK on /ready"]
        OL["ollama container<br/>optional profile llm<br/>qwen3:4b"]
    end
    APP -->|"allowlisted host ollama:11434"| OL
    APP -.->|"or, without an LLM"| EX["Verified extractive answers"]
```

*Figure 11. Deployment. `docker compose up` runs offline with no keys. `--profile llm` adds the local LLM.*

* **Image.** 1.46 GB; healthy 8 s after start.
* **Demo check.** Every demo scenario passes inside the container without an LLM.

### 6.6 Use of AI assistance

* **Development.** The team wrote the phase briefs. The research, design, implementation, tests and documentation
  were produced with substantial help from an AI coding assistant (Claude Code, Anthropic), and reviewed by the team.
  `AI_DISCLOSURE.md` gives the breakdown by feature.
* **Inside the product.** At run time, the system itself uses three local models: an embedder, an NLI verifier and a
  small LLM.
* **Fixtures.** The fixture corpora and evaluation labels are fictional. They were written for testing, which is one
  reason every result is labelled not reportable.

---

## 7. Evaluation Methodology

### 7.1 Research questions and hypotheses

| RQ | question | hypothesis |
|---|---|---|
| RQ1 | Does adaptive retrieval improve the quality–efficiency trade-off? | H1: quality of fixed hybrid retrieval with fewer chunks and embeddings |
| RQ2 | Does claim-driven retrieval improve grounding? | H2: higher claim coverage than query-driven sufficiency |
| RQ3 | Does delta retrieval reduce redundant work? | H3: fewer retrieval calls, unchanged quality |
| RQ4 | Does cancellation reduce wasted computation? | H4: less worker time on corrected questions |
| RQ5 | Does streaming reduce perceived latency? | H5: earlier first evidence and answer content |
| RQ6 | Does session memory reduce retrieval repetition? | H6: cache hits and fewer calls on follow-ups |
| RQ7 | Does contradiction-aware retrieval improve reliability? | H7: fewer stale values, conflicts reported |
| RQ8 | What is the latency cost of stronger verification? | H8: measurable, but small relative to generation |

### 7.2 Datasets

| set | domain | turns | role |
|---|---|---|---|
| development fixtures (`eval/dev_*`, v1 dev split) | several fixture domains | 129 (v1 dev) | development in Phases 3–11 |
| **v1 test** | Northvale transit, 15 documents | 87 (70 sessions, 5 streamed corrections) | Phase 10 held-out set; after its error analysis, development data |
| **v2 test** | Lakeside utility services, 14 documents | 81 (49 single turns, 14 multi-turn sessions, 4 streamed corrections) | **Phase 11 held-out set**, hash-frozen before any Phase 11 change, run once |

**Composition of v2 by query type** (all 14 types are present):

| type | turns |
|---|---|
| SIMPLE | 15 |
| MULTI_CONSTRAINT | 8 |
| EXACT_TERM, MULTI_HOP | 7 each |
| SEMANTIC, TEMPORAL, CONTEXTUAL_FOLLOWUP, ENTITY_CORRECTION | 5 each |
| MULTI_INTENT, AMBIGUOUS, CONTRADICTORY, INSUFFICIENT_EVIDENCE, STREAMING_CORRECTION, REPEATED_QUERY | 4 each |

**Labels per turn:** gold sections, expected claims with key strings, forbidden (stale) values, conflict values and
the expected session state.

**Leakage tests** check three things: the corpora are separate; no v2 string appears in the source code,
configuration or demo data; and the dataset schemas are valid.

### 7.3 Systems compared

| id | system |
|---|---|
| A | naive RAG: dense top-5 on the finished turn, LLM answer |
| B | hybrid RAG: BM25 + dense with RRF, top-5 |
| C | hybrid + cross-encoder reranking |
| D | streaming runtime with fixed (non-adaptive) retrieval |
| S_batch | the adaptive, verified pipeline in batch mode |
| **S** | **the full system**: streaming runtime, session, delta retrieval, cancellation, adaptive retrieval, verified generation |
| ablations | S in batch mode; S with the answerability flag; and on the extractive pipeline, which has no LLM variance: fixed top-5 vs adaptive, no cache, full re-retrieval instead of delta, cancellation on / off on overlapping corrections |

### 7.4 Metrics

* **Retrieval:** Recall@k, MRR and nDCG, against the gold sections.
* **Evidence:** precision, recall and coverage of what reaches the answer stage.
* **Answer:**
  * *correctness*: all expected key strings stated, and no forbidden value;
  * *stale or forbidden value asserted*;
  * *insufficiency handled*: an explicit abstention, without an invented value;
  * *conflict reported*.
* **Grounding:**
  * a *model-free hallucinated-value rate*: claims stating a number, date or name that appears nowhere in the evidence
    or the question;
  * verifier-judged *claim support* and *citation precision*. These are biased in favour of verified systems, because
    they use the system's own verifier. We report them, but do not rely on them.
* **Latency:** TTFE, TTFA and TTVA (§2.4), at p50, p90 and p95.
* **Efficiency:** retrieval calls, embeddings, LLM calls, tokens and worker time.
* **Theme 4 gates:** computed from the runtime traces (§8.7).

### 7.5 Statistics

* All comparisons are paired by turn: exact McNemar [17] for binary metrics, and Wilcoxon signed-rank [18] for
  continuous ones.
* Each comparison reports a bootstrap 95% CI of the mean difference [19] and the effect sizes d_z and rank-biserial.
* No test is run below 20 pairs or 6 non-zero differences. There is no multiple-comparison correction, so p-values
  are descriptive.

### 7.6 Protocol

```mermaid
flowchart TD
    W["Write v2 dataset and corpus<br/>new domain, all 14 query types"] --> F["Freeze: SHA-256 manifest<br/>before any Phase 11 change"]
    F --> DEV["Develop fixes on dev split and v1<br/>never on v2"]
    DEV --> FRZ["Freeze system:<br/>configs/profiles/final.yaml"]
    FRZ --> RUN["Run each system once on v2<br/>raw runs and traces stored"]
    RUN --> SC["Score with one instrument<br/>for every system"]
    SC --> ST["Paired statistics"]
    ST --> TB["Tables generated from stored files<br/>final_tables.py"]
    RUN --> REG["Regression on v1 vs Phase 10<br/>labelled optimistic"]
    REG --> TB
    TB --> REP["Report: negative results kept,<br/>missing values NOT MEASURED"]
```

*Figure 12. The evaluation protocol for the final benchmark.*

* **Re-run rule.** A re-run is allowed only for an instrument or environment fault, and both runs are reported.
* **Environment.**

  | item | value |
  |---|---|
  | machine | Apple M5 Pro, 15 cores, 24 GB, macOS 26.5.1 |
  | runtime | Python 3.12.0 |
  | LLM | qwen3:4b (Q4_K_M) via Ollama, Metal GPU |
  | other models | the ONNX models listed in §6.3 |

---

## 8. Results

All results in this section are on the held-out v2 set (81 turns) unless marked v1. There were no failed turns in any
system.

### 8.1 Phase 10 results (v1) and what they motivated

On v1 (87 turns), Phase 10 found three things.

**1. A negative quality result.** The full system was less accurate than simple baselines:

| system | answer correctness (v1) |
|---|---|
| hybrid RAG | 0.892 |
| hybrid + rerank | 0.878 |
| naive RAG | 0.851 |
| adaptive pipeline, batch | 0.797 |
| **full system** | **0.730** |
| streaming with fixed retrieval | 0.703 |

**2. The early-commitment effect.** Compared with batch mode, streaming lost 7 turns (p = 0.016). It moved first
evidence 442 ms earlier and first answer content 2,177 ms earlier, but the verified answer came 124 ms *later*.

**3. Two components that work.** Verification removed unsupported claims and mis-citations: 15.3% and 12% of claims
without it. Cancellation halved LLM calls on overlapping corrections.

These findings set the Phase 11 agenda: early-commitment control, the LLM-timeout fallback, the meta-question fix and
the claim-decomposition fix. They also set the rule that a **new** held-out set must be written before any change.

### 8.2 Main comparison

| metric | A naive | B hybrid | C hybrid + rerank | D streaming, fixed | S_batch | **S (full system)** |
|---|---|---|---|---|---|---|
| Recall@5 | **0.994** | 0.974 | 0.961 | 0.981 | 0.935 | 0.883 |
| MRR | 0.845 | 0.853 | 0.883 | 0.878 | **0.900** | 0.862 |
| evidence precision | 0.247 | 0.244 | 0.242 | 0.242 | 0.551 | **0.552** |
| answer correctness | 0.761 | 0.747 | **0.803** | 0.620 | 0.732 | 0.718 |
| stale / forbidden value asserted (of 13) | 3 | 4 | 2 | 7 | **0** | **0** |
| insufficiency handled (of 4) | **2** | 1 | 1 | 1 | 1 | 1 |
| hallucinated-value claim rate | 0.070 | 0.093 | 0.062 | **0** | **0** | **0** |
| claim support (verifier, biased) | 0.835 | 0.790 | 0.825 | 1.000 | 1.000 | 1.000 |
| retrieval calls / turn | **1.00** | **1.00** | **1.00** | 1.77 | 1.35 | 1.86 |
| embeddings / turn | 1.00 | 1.00 | 1.00 | 1.77 | **0.83** | 1.06 |
| LLM calls / turn | **1.00** | **1.00** | **1.00** | 1.37 | 1.28 | 1.27 |

### 8.3 Paired comparisons: full system vs each baseline

| comparison (S vs …) | answer correctness | hallucinated-value rate | Recall@5 | evidence precision |
|---|---|---|---|---|
| A naive | −0.042, p = 0.68 (n.s.) | −0.072, p = 0.008 | −0.110, p = 0.004 | +0.31, p < 0.001 |
| B hybrid | −0.028, p = 0.84 (n.s.) | −0.096, p = 0.001 | −0.091, p = 0.030 | +0.31, p < 0.001 |
| C hybrid + rerank | −0.085, p = 0.24 (n.s.) | −0.061, p = 0.008 | −0.078, p = 0.087 (n.s.) | +0.31, p < 0.001 |
| D streaming, fixed | +0.099, p = 0.14 (n.s.) | — (both 0) | −0.097, p = 0.021 | +0.31, p < 0.001 |

### 8.4 Latency and performance profile

| latency (ms, p50 / p95) | A naive | C hybrid + rerank | D streaming, fixed | S_batch | **S** |
|---|---|---|---|---|---|
| TTFE, from the first word | after end | after end | 256 | 767 | **264** |
| TTFA, from the first word | after end | after end | 285 | 2,477 | **271** |
| TTVA after the end of the utterance | **1,411 / 3,191** | 1,489 / 4,198 | 2,275 / 3,874 | 1,659 / 3,827 | 1,643 / 3,989 |

* **Against the batch mode of the same pipeline:** S delivers first answer content 2,266 ms earlier (mean,
  p < 0.001). Its verified answer is 66 ms earlier (mean, p < 0.001); the p50s are equal within 16 ms.
* **Against naive RAG:** the verified answer after the end is 153 ms later on average, which is not significant
  (p = 0.58).

**Per-stage wall time** (full system, from the v2 traces):

| stage | p50 | p95 |
|---|---|---|
| controller decision per chunk | 0.9 ms | 1.4 ms |
| retrieval task (adaptive plan, BM25 and dense) | 9.5 ms | 20.3 ms |
| extractive draft and its verification | 3.7 ms | 21.4 ms |
| LLM generation (qwen3:4b) | 1,491 ms | 2,974 ms |
| final answer task (LLM, verification, citations, repair) | 1,637 ms | 3,965 ms |
| queue wait, any pool | < 0.15 ms | |

**The LLM dominates.** Everything else in the pipeline takes tens of milliseconds.

**Memory:**
* about 1.0 GB peak RSS for the process with the index, BM25, the embedder and the NLI model;
* 3.9 GB for the LLM, resident in Ollama.

**Before vs after Phase 11** (v1, under normal LLM-server timing): TTVA after the end fell from 1,690 to 1,261 ms at
p50, and from 4,833 to 3,531 ms at p95. The cause is not isolated: LLM calls per turn fell only slightly
(1.276 to 1.253), and the LLM server's timing during the Phase 10 run was not logged; §8.10 shows how much that
timing matters.

### 8.5 Grounding, citations and special cases

* **Grounding.** The full system stated no hallucinated value and no stale value.
* **Citations.** It produced 173 citations, and **none** failed to resolve to a section of the corpus.

| case | A naive | B hybrid | C rerank | D | **S** |
|---|---|---|---|---|---|
| conflicting notices: both values reported | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 |
| superseded document: current value, no stale value | 2 / 2 | 1 / 2 | 0 / 2 | 0 / 2 | **2 / 2** |
| temporal: stale value asserted (lower is better) | 1 / 2 | 1 / 2 | 1 / 2 | 2 / 2 | **0 / 2** |
| unanswerable: abstained without inventing | **2 / 4** | 1 / 4 | 1 / 4 | 1 / 4 | 1 / 4 |

### 8.6 Efficiency

* **Cost of streaming.** Streaming costs more work than turn-based RAG: 1.86 retrieval calls and 1.27 LLM calls per
  turn, against 1.00 each (p < 0.001). Provisional searches and drafts are the price of early evidence.
* **Adaptive retrieval in batch mode.** It used 0.83 embeddings per turn, against 1.00 for every baseline, because
  55% of needs took the keyword fast path.
* **What reduces the overhead.** Delta retrieval, the caches and cancellation (§9).

### 8.7 Theme 4 gates

| gate | measured | status |
|---|---|---|
| G1 reproducibility | Docker image builds and is healthy in 8 s; demo check 10 / 10 in the container without an LLM; fixed seeds | met |
| G2 early retrieval ≥ 80% | **76 / 77 = 98.7%** of eligible turns | met |
| G3 multi-intent ≥ 70% | intent count correct on 4 / 4; answers correct on 4 / 4 | met (n = 4) |
| G4 grounding ≥ 85%, no fabricated IDs | claim support 1.000 (biased instrument); 0 of 173 citations unresolvable; 0 hallucinated values | met |
| G5 session refinement | 0.611 streaming vs 0.722 batch, on 18 follow-up, correction and repeat turns | **weak** |
| G6 telemetry 100% | 10,562 / 10,562 events complete and ordered; 81 / 81 utterances completed | met |

### 8.8 Cancellation on overlapping corrections

The same 14 inputs, in which a correction arrives while the first answer is still being produced:

| | total worker time | LLM calls | final turns correct | final TTVA after end, p50 / max | superseded first turns answered |
|---|---|---|---|---|---|
| cancellation off | 21,755 ms | 15 | 5 / 9 | 1,656 / 2,818 ms | 5 / 5 |
| cancellation on | **15,972 ms (−27%)** | **9** | 5 / 9 | **1,509 / 2,165 ms** | 0 / 5, by design |

### 8.9 Robustness under fault injection

Each fault was injected 10 times into the final configuration:
* retrieval failure;
* vector-index failure;
* transient network error;
* LLM timeout;
* LLM error;
* verifier failure;
* malformed query;
* rapid updates.

All 80 runs recovered, with no incorrect answers. Faults with a degraded path finished in that declared mode:
retrieval failure, LLM timeout, LLM error and verifier failure, 10 / 10 each. The LLM-timeout path recovered in 0 / 10
runs in Phase 10.

### 8.10 Regression against Phase 10 (v1)

| full system, v1 | Phase 10 | Phase 11 |
|---|---|---|
| answer correctness | 0.730 | **0.797** |
| stale values (of 13) | 3 | **0** |
| Recall@5 / MRR | 0.908 / 0.891 | 0.933 / 0.916 |
| evidence precision | 0.669 | 0.716 |
| streaming vs batch: turns lost | 7 | **2** |
| TTVA after end, p50 / p95 | 1,690 / 4,833 ms | **1,261 / 3,531 ms** |

* **Optimistic numbers.** These are optimistic: v1 was used to develop the fixes.
* **Retrieval calls.** They rose slightly, from 1.391 to 1.414 per turn. Two "Which documents …" turns that Phase 10
  skipped now retrieve, and both became correct.
* **Disclosure: one run was repeated.**
  * The first Phase 11 v1 run showed a latency *regression*: mean 3,161 ms, p95 7,320 ms.
  * The LLM server's own request log showed its median time per request doubling, from about 1.1 s to 2–4 s, for ten
    minutes, while the requests themselves did not change.
  * The run was repeated under normal timing. Both runs are kept in `FINAL_BENCHMARK_RESULTS/regression_v1/`.

### 8.11 Demo validation

The ten demo scenarios declare their expected behaviour, for example:
* the plan must be *filtered*;
* the answer must cite `SCH-INTL §1`;
* the answer must not contain "10 working days";
* an outdated search must be dropped.

`streamrag demo-check` runs every scenario headlessly. It passes **10 / 10 with the LLM and 10 / 10 without it**.
When the first chunk already contains the question, first evidence arrives 7–14 ms after that chunk.

---

## 9. Ablation Study

| component | ablation | effect (v2 unless noted) | verdict |
|---|---|---|---|
| streaming | batch mode of the same pipeline | first evidence 264 → 767 ms; first answer content 271 → 2,477 ms; verified answer after end 1,643 vs 1,659 ms; correctness 0.718 vs 0.732 (batch alone right on 2 turns, streaming alone on 1) | keep: much earlier output, the same verified answer |
| adaptive retrieval | fixed top-5, extractive answers | evidence precision 0.551 → 0.240 (p < 0.001); stale values 0 → 7 / 13; embeddings 0.83 → 1.06 (p = 0.007); Recall@5 0.935 → 0.981 (n.s.) | keep: precision, cost and staleness |
| adaptive retrieval | streaming with fixed retrieval (D) | correctness 0.718 → 0.620 (n.s.); stale values 0 → 7 / 13; verified answer after end 1,643 → 2,275 ms | keep |
| delta retrieval | full re-retrieval, extractive | retrieval calls 1.35 → 1.49 per turn (p = 0.016); quality identical | keep |
| validated caches | none, extractive | retrieval calls 1.35 → 1.42 (p = 0.031); 7.4% of turns answered without a search; quality identical | keep |
| cancellation | off | worker time +36%; LLM calls 9 → 15; final answers unchanged | keep |
| claim verification | removed (v1, Phase 10) | correctness 0.797 → 0.865, because more true claims are kept; unsupported claims then reach the user (verifier claim support 0.847) | keep: grounding is the requirement |
| citation validation | removed (v1, Phase 10) | correctness 0.797 → 0.770; citations no longer guaranteed to support their claim | keep |
| cross-encoder reranking | on (v1) | no correctness change; +29 ms wall and +262 ms CPU per search | off; re-tune on fresh data |
| LLM answerability flag | on | unanswerable questions recognised 1 → 2 of 4; correctness 0.718 → 0.662 (5 vs 1 discordant turns, p = 0.22) | off |
| claim-driven requirements | query-driven sufficiency (v1) | correctness −2 turns, n.s. | weak evidence |
| early-commitment rules | Phase 10 system (v1) | correctness 0.730 → 0.797; stale values 3 → 0; streaming gap 7 → 2 turns | keep; v2 confirms no stale values |

No single component raised answer correctness significantly on the held-out set. The components that pay for
themselves do so on latency, cost, staleness and grounding.

---

## 10. Error Analysis

Error categories for the full system on v2 (a turn can have several):

| category | turns |
|---|---|
| GENERATION | 17 |
| QUERY_ANALYSIS | 13 |
| RETRIEVAL | 6 |
| ENTITY | 4 |
| EVIDENCE | 2 |
| MEMORY | 2 |
| CLAIM | 0 |
| CITATION | 0 |
| none | 50 of 81 |

The analysed failure patterns follow. None was fixed, because v2 is held out.

1. **Elliptical follow-ups rewritten with the wrong slot.** "And in the south?" was searched as "When are bins
   collected in Service Area North". Batch mode fails the same way.
2. **Entity corrections lose the original question.** "Sorry, I meant Fernhill, not Oakridge" was searched as
   "Fernhill". The answer named the district, not the collection day.
3. **Streaming-only session failures.** These two turns explain the G5 gap:
   * In "And for households on income support?", the previous turn's claim was kept, with "not established" for the
     new need. Batch mode answered (a 40% reduction).
   * "I meant garden waste, not household bins" got no answer in streaming.
4. **An adjacent fact instead of the asked value.** Three of the four unanswerable questions got an adjacent, true
   fact instead of "not in the sources". "Do I get that back?" got the relief rule, not the refund rule.
5. **Recall on multi-constraint and multi-hop questions.**
   * Multi-constraint: 3 / 8 correct, against 8 / 8 for naive RAG. Two misses were retrieval misses and three were
     generation misses.
   * Multi-hop: 4 / 7, against 6 / 7 for hybrid + rerank. "How long does a decision take for pensioners?" retrieved
     the connection document.

Each failure record (system, turn, expected answer, actual answer, categories, trace path) is stored in
`FINAL_BENCHMARK_RESULTS/failure_cases/`.

---

## 11. Discussion

### 11.1 Answers to the research questions

| RQ | answer |
|---|---|
| RQ1 adaptive retrieval | **Partly.** Precision doubles and embeddings and stale values fall, consistently across both held-out sets. Recall is lower, and correctness is not significantly different. |
| RQ2 claim-driven retrieval | **Not established.** The gain is small and not significant (v1). |
| RQ3 delta retrieval | **Yes.** It needs fewer retrieval calls (p = 0.016), with no quality cost on v2. |
| RQ4 cancellation | **Yes, on corrections.** Worker time −27% and LLM calls −40%, with the same final answers. |
| RQ5 streaming latency | **Yes for first evidence and first content** (by about 0.5 s and 2.2 s). **No for the verified answer.** |
| RQ6 session memory | **A little.** 7.4% of turns are served from cache, but follow-ups in a new domain are weak. |
| RQ7 contradiction awareness | **Yes.** No stale values, conflicts reported, current versions preferred. Since Phase 11, this also holds in streaming. |
| RQ8 cost of verification | **Small in time.** Milliseconds per answer version. It removes some true claims along with the unsupported ones. |

### 11.2 What streaming adds to RAG: early commitment

* **The failure mode.** Turn-based RAG decides once, on complete input. A streaming system decides many times, on
  input that will change. Our measurements show the characteristic failure is not latency but *commitment*: evidence,
  temporal choices and constraints decided on a partial transcript leak into the final answer.
* **The general fix.** Every decision made on a partial input needs an explicit confirmation step on the final input.
  It also needs a validity record to say what to drop when that confirmation does not come. The evidence lifecycle is
  that record.
* **The effect.** With the two Phase 11 rules, streaming costs almost nothing in correctness against batch mode: a
  net 1 turn on v2. It keeps its large lead in time to first content.

### 11.3 Omission instead of commission

The verified systems and the baselines make different kinds of errors:
* **the baselines commit errors:** stale values in up to 54% of temporal or versioned turns, and invented values in
  6–9% of claims;
* **the verified system omits:** it says "not established" or states an adjacent fact.

For rules, fees and deadlines, the second failure mode is the safer one. Its real cost is unanswered questions, which
is why answer correctness is not higher.

### 11.4 Precision vs recall on small corpora

* **Why recall falls.** Adaptive retrieval hands the generator about half the noise of top-5. On a 14-document corpus,
  top-5 already contains almost every relevant section, so the precision gain cannot show up as accuracy, while the
  recall loss can.
* **The open question.** Whether the trade-off reverses on a large corpus, where top-5 no longer contains everything,
  is the main open question. It needs the official corpus.

### 11.5 Relevance to device and server deployment

This is a design argument; no Samsung hardware, SDK or model was used, and on-device execution was not measured.

* **The split.** The pipeline separates into two parts:
  * a cheap, model-free front end that reads the raw transcript continuously: the controller, decomposition and
    session state, at about 1 ms per chunk;
  * an expensive back end that needs the corpus and models: retrieval, the LLM and verification.
* **Why it suits voice products.** The split fits a device-plus-server deployment, where the raw transcript could stay
  on the device.
* **Privacy.** In the documented deployments, no transcript, query or answer leaves the machine. The LLM is local,
  and network egress is limited to an explicitly allowlisted LLM endpoint.

---

## 12. Limitations and Threats to Validity

* **External validity.**
  * Fictional fixture corpora of 14–15 short documents, with labels written by the project team.
  * No official corpus, no real ASR, no audio, no human ratings.
  * One machine and one 4B LLM; behaviour on large corpora is NOT MEASURED.
  * The conclusions concern mechanisms, not product quality.
* **Statistical conclusion validity.**
  * 81 held-out turns, with 4–15 per category.
  * Most differences in answer correctness are not significant. Differences in work, latency and grounding are.
  * There is no correction for multiple comparisons.
* **Construct validity.**
  * Answer correctness is key-string matching, so a correct paraphrase of a key fact is counted as missing. This
    applies to every system equally.
  * Verifier-judged metrics are biased in favour of verified systems.
  * The hallucination metric checks only values: numbers, dates and names.
* **Internal validity.**
  * v1 was used to develop the Phase 11 fixes, so its improvements are optimistic. Only v2 is held-out evidence for
    Phase 11.
  * One latency run was repeated because of an environment slowdown; both runs are disclosed.
  * One small change was made after the v2 runs (§5.8, code spelling). A scan of all 5,196 stored answers found no
    affected token.
* **Generality of the rules.**
  * The language rules are English-only.
  * Corpus-derived anchors adapt them to a new corpus, but follow-up rewriting did not transfer to the v2 domain.
* **Deployment.** The server has no authentication, TLS or per-client rate limiting. It binds to localhost by
  default.

---

## 13. Conclusion and Future Work

StreamRAG shows that retrieval-augmented generation can run on a live, changing transcript:
* evidence and verified draft content appear about a quarter of a second after the first word;
* every value stated is grounded in a cited, entailing source;
* late details and corrections re-retrieve only what changed, and obsolete work is cancelled.

The streaming-specific failure mode, early commitment, can be controlled with explicit confirmation and validity
tracking. Against strong turn-based baselines, on two held-out fixture sets, the system did not improve answer
correctness, and it did not deliver the *verified* answer sooner. Its advantage is the error profile and the time to
first useful output.

**Future work:**
1. Run the frozen benchmark protocol unchanged on the official Theme 4 corpus.
2. Feed real ASR output, including recognition errors and revisions.
3. Add a small learned rewriter for elliptical follow-ups and entity corrections, the main held-out weakness, and
   compare it against the rule baseline on a fresh held-out set.
4. Calibrate the insufficiency ("not in the sources") detection.
5. Re-tune the reranker and the adaptive k for multi-constraint questions on fresh held-out data.
6. Measure the model-free front end and the embedder on a phone-class device.

---

## References

[1] P. Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*, 2020.

[2] S. Robertson and H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in
Information Retrieval*, 3(4), 2009.

[3] G. V. Cormack, C. L. A. Clarke and S. Büttcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank
Learning Methods. *SIGIR*, 2009.

[4] S. Xiao, Z. Liu, P. Zhang and N. Muennighoff. C-Pack: Packaged Resources to Advance General Chinese Embedding
(BGE models). arXiv:2309.07597, 2023.

[5] R. Nogueira and K. Cho. Passage Re-ranking with BERT. arXiv:1901.04085, 2019.

[6] Z. Jiang et al. Active Retrieval Augmented Generation (FLARE). *EMNLP*, 2023.

[7] A. Asai et al. Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. *ICLR*, 2024.

[8] S. Jeong et al. Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question
Complexity. *NAACL*, 2024.

[9] S.-Q. Yan et al. Corrective Retrieval Augmented Generation. arXiv:2401.15884, 2024.

[10] H. Trivedi et al. Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step
Questions (IRCoT). *ACL*, 2023.

[11] T. Gao, H. Yen, J. Yu and D. Chen. Enabling Large Language Models to Generate Text with Citations (ALCE).
*EMNLP*, 2023.

[12] L. Gao et al. RARR: Researching and Revising What Language Models Say, Using Language Models. *ACL*, 2023.

[13] S. Min et al. FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.
*EMNLP*, 2023.

[14] P. He, J. Gao and W. Chen. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with
Gradient-Disentangled Embedding Sharing. *ICLR*, 2023.

[15] D. Schlangen and G. Skantze. A General, Abstract Model of Incremental Dialogue Processing. *EACL*, 2009.

[16] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388, 2025.

[17] Q. McNemar. Note on the Sampling Error of the Difference between Correlated Proportions or Percentages.
*Psychometrika*, 12(2), 1947.

[18] F. Wilcoxon. Individual Comparisons by Ranking Methods. *Biometrics Bulletin*, 1(6), 1945.

[19] B. Efron and R. J. Tibshirani. *An Introduction to the Bootstrap*. Chapman & Hall, 1993.

---

## Appendix A. Reproduction

**Run the system.**

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/streamrag fetch-models bge-small-en-v1.5 nli-deberta-v3-xsmall
```

```bash
ollama pull qwen3:4b
```

```bash
.venv/bin/streamrag serve
```

Then open http://127.0.0.1:8080. To run with Docker instead:

```bash
docker compose up --build
```

**Run the tests and the demo check.**

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/streamrag demo-check
```

**Run the final benchmark.** It needs `ollama serve`. Write results to a new directory, then rebuild the tables from
the stored results.

```bash
.venv/bin/python experiments/runners/run_experiments.py --index-root /tmp/streamrag_idx --dataset streamrag_eval_v2 --results-dir runs/final_benchmark --experiments-file experiments/configs/final_benchmark.yaml --only HELDOUT_V2,HELDOUT_V2_CANCELLATION
```

```bash
.venv/bin/python experiments/runners/final_tables.py
```

**Where the evidence is.**

| artefact | path |
|---|---|
| final benchmark: tables, statistics, disclosures | `FINAL_BENCHMARK_RESULTS/README.md`, `tables.md`, `final_summary.json` |
| Phase 10 evaluation | `PHASE_10_EVALUATION_REPORT.md`, `experiments/results/` |
| raw runs and traces | `FINAL_BENCHMARK_RESULTS/*/runs/` |
| datasets and freeze record | `experiments/datasets/streamrag_eval_v1`, `streamrag_eval_v2/FROZEN.sha256` |
| environment | `FINAL_BENCHMARK_RESULTS/environment.json` |

## Appendix B. Key parameters of the frozen pipeline

| component | parameter | value |
|---|---|---|
| chunking | target / max / overlap tokens | 180 / 300 / 40 |
| BM25 | k₁, b | 1.5, 0.75 |
| hybrid | lexical k, dense k, RRF k | 50, 50, 60 |
| controller | min stability, min worthiness, anchor IDF floor | 0.65, 0.5, 1.0 |
| controller | cooldown, max retrievals per utterance, endpoint timeout | 400 ms, 4, 3,000 ms |
| adaptive retrieval | initial k (simple / other), k schedule, final k | 3 / 5; 5 → 10 → 20; 8 |
| adaptive retrieval | coverage to stop, minimum gain | 0.6, 0.05 |
| adaptive retrieval | budget per need | 5 queries, 40 results, 3 iterations, 1,500 ms, 2 hops |
| generation | model, temperature, seed, context, max output | qwen3:4b, 0, 7, 8,192, 1,024 tokens |
| verification | model, mode | nli-deberta-v3-xsmall + rules, strict |
| runtime | pools: retrieval / llm / cpu | 4 / 1 / 2 |
| runtime | turn budget, generation reserve, validation reserve | 30 s, 4.2 s, 0.4 s |
| runtime | retries, cancellation | 2 retries; cancel running work and on correction |
| server | max sessions, idle eviction, body limit | 8, 15 min, 64 KB |

## Appendix C. Glossary

| term | meaning |
|---|---|
| need (intent) | one question the user is asking. An utterance can hold several. |
| claim slot | something a need's answer must establish: an amount, a duration, a form… |
| delta retrieval | re-retrieving only the needs a context change affects |
| early commitment | a decision made on a partial transcript that survives into the final answer |
| TTFE / TTFA / TTVA | time to first evidence / first answer content / verified answer (§2.4) |
| draft / validated final | answer versions while speaking / after the utterance ends |
| fixture | fictional test data, marked TEST FIXTURE ONLY |
| v1 / v2 | the Phase 10 and Phase 11 held-out evaluation sets |
