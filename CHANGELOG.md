# Changelog

Generated from [Conventional Commits](https://www.conventionalcommits.org) by
[git-cliff](https://git-cliff.org). Releases older than the earliest entry below
predate this changelog — see `git log` for their history.

## [0.10.0rc2] - 2026-12-04

### Breaking Changes

- (engine) IOProtocol, PersistenceProtocol, EmbeddingProtocol,
the Outgoing* models and ReceivedData are removed, as is the embedder
argument. process_history takes list[HistoryRecord].
- (tokens) Drop restart_interview and no_answer from CustomToken
- (agents) `ainterviewer.config` and `InterviewConfig` are removed.
`Init` has no `config`, `AInterviewer` takes no `config`, the worker's
`/schema` has no `interview_config` and `/validate` no longer takes `config`.
Changed in place at schema version 1, as 0.8.0 is unreleased.
- (conditions) `InterviewGuide.alt_outro` and
`LocalizedInterviewGuide.alt_outro` are removed, and
`EndInterviewCondition` takes the condition's ending and message. Changed in
place at schema version 1, as 0.10.0 is unreleased.

### Features

- (events) Add engine event contract and HistoryRecord
- (engine) Run AInterviewer on an EngineHost [**breaking**]
- (embedding) Derive chunks from HistoryRecords and emit sections live
- (compat) Convert contract JSON between schema versions
- (worker) Add the runtime server
- (loggers) Choose the agent log destination with AINTERVIEWER_AGENTS_LOG
- (worker) Cut, shuffle and reduce an interview's guide in /prepare
- (conditions) Let an end-interview condition choose what is shown last [**breaking**]

### Internal

- (worker) Build, smoke-test and publish worker images
- (deps) Move polars and pyarrow to the analysis extra
- (engine) Return None for a question that takes no answer
- (tokens) Drop restart_interview and no_answer from CustomToken [**breaking**]
- (agents) Move probing strategies into the probing agent's config [**breaking**]

## [0.10.0rc1] - 2026-11-30

### Breaking Changes

- (engine) IOProtocol, PersistenceProtocol, EmbeddingProtocol,
the Outgoing* models and ReceivedData are removed, as is the embedder
argument. process_history takes list[HistoryRecord].
- (tokens) Drop restart_interview and no_answer from CustomToken
- (agents) `ainterviewer.config` and `InterviewConfig` are removed.
`Init` has no `config`, `AInterviewer` takes no `config`, the worker's
`/schema` has no `interview_config` and `/validate` no longer takes `config`.
Changed in place at schema version 1, as 0.8.0 is unreleased.

### Features

- (events) Add engine event contract and HistoryRecord
- (engine) Run AInterviewer on an EngineHost [**breaking**]
- (embedding) Derive chunks from HistoryRecords and emit sections live
- (compat) Convert contract JSON between schema versions
- (worker) Add the runtime server
- (loggers) Choose the agent log destination with AINTERVIEWER_AGENTS_LOG

### Internal

- (worker) Build, smoke-test and publish worker images
- (deps) Move polars and pyarrow to the analysis extra
- (engine) Return None for a question that takes no answer
- (tokens) Drop restart_interview and no_answer from CustomToken [**breaking**]
- (agents) Move probing strategies into the probing agent's config [**breaking**]

## [0.9.3] - 2026-12-03

### Features

- (survey) Rank between a fewest and a most number of options

## [0.9.2] - 2026-12-03

### Performance

- (conditions) Evaluate classification conditions at once

### Internal

- (interview) Store each message's section and question id

## [0.9.1] - 2026-12-02

### Bug Fixes

- (llm) Treat a structured reply cut short as a bad reply, not an outage

### Internal

- (deps) Bump any-llm-sdk to 1.56.0

## [0.9.0] - 2026-11-29

### Features

- (interview) Judge refusals, exhaustion and answered questions with prompts of their own

### Bug Fixes

- (interview) Don't ask an empty probe or reformulation
- (interview) Reformulate a question without changing what it asks
- (prompts) Set what each prompt injects apart in tags

### Performance

- (probing) Run the checks before a probe side by side

### Internal

- (llm) Route chat() through a provider table
- (lpm) Rename local model name variable
- (probing) Store DICE probes as tasks for evaluation
- (lpm) Remove the unused classification token helpers
- (benchmarks) Add a benchmark for the classification checks
- (benchmarks) Add a benchmark for question reformulation
- (benchmarks) Add a benchmark for the security agent
- (benchmarks) Run against the self-hosted model and older templates

## [0.8.15] - 2026-11-28

### Bug Fixes

- (interview) Stop at once when the model is not there

## [0.8.14] - 2026-11-27

### Features

- (probing) Let a question steer its probes by its suggested probes

### Bug Fixes

- (probing) Don't ask a reworded suggestion again, also after a resume

### Internal

- Describe per-feature preview access
- Point cliff.toml at the platform repo
- Drop the one_question parameter

## [0.8.13] - 2026-11-27

### Bug Fixes

- (probing) Judge a refusal on the latest probe answer only

## [0.8.12] - 2026-11-26

### Bug Fixes

- (llm) Cap generation on the self-hosted model at 4096 tokens

### Performance

- (llm) Let the self-hosted model reason at low effort

## [0.8.11] - 2026-11-25

### Breaking Changes

- (media) `MediaModel.data`, `MediaModel.encode`, `MediaModel.read`,
`LocalizedImage.data` and `ProjectStorage.image_path` are removed. Stored
guides and messages with a `data` key still load; it is ignored. An
application has to serve guide images itself, from its own image directory
under `ProjectStorage.base_path`.

### Internal

- (media) Send guide images by name only [**breaking**]

## [0.8.10] - 2026-11-25

## [0.8.9] - 2026-11-25

### Breaking Changes

- (storage) ProjectStorage.email_attachments_path and qr_code_path,
BaseStorage.video_path, audio_path, get_all_media_paths and entity_path,
and ExperimentStorage.qr_code_path are removed; image_path is only on
ProjectStorage; MediaType is removed. Build those directories from the
storage's base_path.

### Bug Fixes

- (media) Read a guide image from the project's image directory only

### Internal

- (storage) Keep only the storage roots and guide images [**breaking**]

## [0.8.8] - 2026-11-24

### Bug Fixes

- (translate) Write translations idiomatically instead of word for word

## [0.8.7] - 2026-11-24

### Bug Fixes

- (probing) Drop a filler "Er" gpt-oss puts before Danish questions

## [0.8.6] - 2026-11-20

### Features

- (guides) Let a checkbox condition require "and nothing else"

### Bug Fixes

- (guides) Match checkbox conditions when several options are ticked

## [0.8.5] - 2026-11-20

### Internal

- (llm) Route gpt-oss on OpenRouter to Bedrock eu-west-1

## [0.8.4] - 2026-11-19

### Features

- (guides) Let a probing limit of 0 turn probing off

### Internal

- (guides) Remove alternative phrasings of the main question

## [0.8.3] - 2026-11-18

### Features

- (welcome) Make the contact email optional while the contact box is hidden

## [0.8.2] - 2026-11-18

### Bug Fixes

- (guide) Report a question with no text as a problem in the guide

## [0.8.1] - 2026-11-18

### Breaking Changes

- (interview) `PersistenceProtocol.insert_message` takes
`timed_message_id` in place of `timed`, and a stored message is read as timed
by its `timed_message_id`.

### Features

- (interview) Send each timed message once, and as a modal when asked [**breaking**]

## [0.8.0] - 2026-11-18

### Breaking Changes

- (conditions) `Question.conditions` is `list[Condition]` instead of
`Conditions | None`. `Conditions` is renamed `Condition`, and its
`conditions` field `blocks`; the old `Condition` is `ConditionBlock`.
The same goes for the localized models. `ConditionEvaluator`'s
`evaluate_conditions` is `evaluate_condition` and its
`evaluate_condition` is `evaluate_block`. Stored guides must be
migrated.

### Features

- (conditions) Let a question carry several conditions [**breaking**]

## [0.7.15] - 2026-11-17

### Bug Fixes

- (settings) Print no values in settings validation errors

## [0.7.14] - 2026-11-17

### Breaking Changes

- (settings) `settings.secrets` is gone; the provider keys are
`ainterviewer.settings.api_keys` (class `ApiKeys`), under the same
environment variables. A config file holding a secret, or a table key
nothing reads, now fails startup.

### Internal

- Work on each branch in its own worktree
- (settings) Read secrets from the environment only [**breaking**]

## [0.7.13] - 2026-11-17

### Breaking Changes

- (settings) A config that still sets `available_models` fails to load,
rather than being ignored and falling back to defaults under which nothing
could be published. Move its entries into `models` and `test_only_models`.

### Features

- (settings) Split the model list into models and test_only_models [**breaking**]

### Bug Fixes

- (lpm) Apply the per-model settings of alex: models

## [0.7.12] - 2026-11-17

### Features

- (interview) Tell the probing agent how many follow-ups remain
- (interview) Show the probing agent its earlier follow-ups to avoid repeats
- (survey) Shuffle a Likert grid's rows
- (interview) Leave suggested probes the respondent has already answered out of the probing prompt
- (survey) Add list and ranking items

### Internal

- (probing) Add a benchmark for probes that repeat what was said
- (probing) Classify answered suggestions with the production prompt
- (survey) Let each item describe its own answer

## [0.7.11] - 2026-11-14

### Bug Fixes

- (llm) Raise when a structured response has nothing parsed
- (interview) Clean up the prompt for questions generated mid-interview

## [0.7.10] - 2026-11-14

### Features

- (guide) Give generated guides, sections and questions the interviewer's question-writing guidance

### Bug Fixes

- (guide) Keep a generated question's probe time limit as a time limit
- (guide) Keep generated questions from repeating what earlier sections asked
- (guide) Tell the generator that the introduction and outro take no questions

### Internal

- (guide) Show the guide agent the guide as its text, as JSON

## [0.7.9] - 2026-11-13

### Features

- (guide) Shuffle the options of single and multiple choice items

## [0.7.8] - 2026-11-13

### Features

- (guide) Say which question a guide error is in

### Bug Fixes

- (guide) Name questions in condition order errors as the editor numbers them
- (interviews) Fill question references with each referenced answer
- (interviews) Check a resumed question's rules on its own answer
- (interviews) Still ask a question whose probes a rule skips
- (interviews) Check if the second question of a section was answered
- (interviews) Resume past messages that need no answer
- (interviews) Time timed messages from the start of the interview
- (interviews) Judge exhaustion with the section's description
- (interviews) Keep a skipped question's probes skipped on resume
- (interviews) Lose no probes when a reconnect cuts a timed message short

### Internal

- (interviews) Share what follows a main answer across paths
- (interviews) Type the stored message a resume settles on

## [0.7.7] - 2026-11-12

### Features

- (conditions) Compare Likert answers by their place on the scale

## [0.7.6] - 2026-11-11

### Features

- (interviews) Record why a completed interview ended

### Internal

- (deps) Bump any-llm-sdk to 1.50.0
- (deps) Refresh lockfile

## [0.7.5] - 2026-11-11

### Bug Fixes

- (llm) Prefer DeepInfra on OpenRouter only for gpt-oss

### Internal

- (llm) Default to gpt-oss through OpenRouter
- Remove unused agent config templates

## [0.7.4] - 2026-11-10

### Features

- (survey) Add a Likert grid item

### Bug Fixes

- (survey) Accept the ends of a number, slider or date range
- (survey) Keep a checkbox option that contains a comma whole

## [0.7.3] - 2026-11-04

### Features

- (llm) Allow a full base URL for self-hosted vLLM servers

### Internal

- Document commit types and the Preview: trailer

## [0.7.2] - 2026-10-27

### Features

- (interview) Honour a question's can_skip

### Bug Fixes

- (conditions) Treat an unanswered question as unknown

### Internal

- Update any-llm-sdk

## [0.7.1] - 2026-10-22

### Features

- Discriminate survey item unions on `type`

### Internal

- Drop base attributes that subclasses narrow
- (deps) Upgrade dependencies

## [0.7.0] - 2026-10-22

### Features

- First pass at new safety agent implementation
- Second pass at security agent
- Update security agent system prompt
- Handle security override action

### Bug Fixes

- Keep a failed security check from ending the interview

### Internal

- Add raise_condition helper function
- Create InterviewControlCondition union type and reorder their creation

## [0.6.1] - 2026-10-15

### Features

- Tell clients which question a message asks

### Internal

- Format comments

## [0.6.0] - 2026-10-14

### Breaking Changes

- `translate_interview_guide`, `translate_consent` and
`translate_welcome` are replaced by `translate_missing`, which fills the
leaves a language lacks in a localized source.

### Features

- Multilingual guide source with text per language [**breaking**]

### Bug Fixes

- (deps) Depend on email-validator for EmailStr

## [0.5.0] - 2026-10-14

### Breaking Changes

- Fix typo in evaluate_condition task name
- `QuestionContext` serialises `question_index` instead of
`section` and `question`. A condition or reference whose `question_id` names
no question in the guide, or a guide with duplicate section or question ids,
now fails validation.
- A condition or reference without `question_id`, or a
`QuestionContext` in the `{section, question}` shape, fails validation.

### Features

- Stable ids on guide sections and questions; conditions and references by id [**breaking**]

### Bug Fixes

- Fix typo in evaluate_condition task name [**breaking**]
- Shuffle keeps questions a condition reads before the question it gates

### Internal

- Route preview and graduation trailers in the changelog
- Require question_id; migrate stored guides instead of upgrading on load [**breaking**]

## [0.4.4] - 2026-09-21

### Features

- Update models and implement per model configuration for alex endpoint
- Remove default extra traits from interviewees

### Internal

- Run test job on pull requests

## [0.4.3] - 2026-09-14

### Features

- Store condition_carrier message in task context

## [0.4.2] - 2026-09-11

### Breaking Changes

- Make interview_history the source of truth as to what message type is received

### Bug Fixes

- Make interview_history the source of truth as to what message type is received [**breaking**]

## [0.4.1] - 2026-09-10

### Features

- Move html escaping to frontend rendering, so raw text is stored. This makes downstream text analysis tasks easier.
- Add sections as embedding chunks

### Bug Fixes

- (build) Commit only release files in publish recipe

## [0.4.0] - 2026-09-01

### Breaking Changes

- Move vLLM model configuration to proxy repository

### Features

- Move vLLM model configuration to proxy repository [**breaking**]
- Add message embedding components and fix linting

### Internal

- Add citation information
- Fix broken url in readme
- Fix imports
- Update dev deps

## [0.3.5] - 2026-08-21

### Bug Fixes

- Inactive interview status is now set correctly

## [0.3.4] - 2026-08-20

### Internal

- Rename script

## [0.3.3] - 2026-08-19

### Internal

- Remove old unused safety module

## [0.3.2] - 2026-08-19

### Internal

- Remove default_language from InterviewConfig (now lives in backend table instead)

## [0.3.1] - 2026-08-14

### Bug Fixes

- When translating an interview guide, the condition trigger values are now also translated

## [0.3.0] - 2026-08-14

### Breaking Changes

- Move translation to BasePrompts.translation

### Features

- Improve json rendering in jinja templates
- Better traceback for language errors

### Bug Fixes

- Improve language localization prompts and answering agent
- Add explicit current_section=None to GuideAgentPrompts.generate_section_prompt template render
- Move translation to BasePrompts.translation [**breaking**]
- Improve whitespace in jinja templates

### Internal

- Document the dead language templates in the codebase

## [0.2.17] - 2026-08-12

### Internal

- Implement cliff and release note strategy
