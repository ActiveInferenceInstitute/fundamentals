---
name: aii-choose-learning-path
description: "Choose an Active Inference course level, find a short beginner activity that needs no install, or plan a perception-to-action study sequence for a learner, class, or reading group."
---


# Choose a learning path

Start with one outcome the learner can demonstrate, such as using a prior and a likelihood to explain a change in belief. Ask about mathematical preparation, available time, and whether they want a conceptual discussion, an interactive activity, or a program they can run.

## Assemble a sequence

1. Follow the `education-contract/v1` member registry to the qualification details and authored unit. Keep the upstream unit ID, objective ID, source path, and revision together. Select the audience level independently of the topic or pedagogical stratum.
2. Add missing hard prerequisites before the target lesson. Offer soft prerequisites only where they help. If a repository has no qualified education bundle, mark the proposed order as a recommendation and cite the authors' lesson or guide directly.
3. Give the learner a first activity, a way to check their answer, and a next skill. Where the activity needs a runtime, provide an alternate reading path and state which result the learner can still check by hand.

## Report the path

Write the goal and estimated time for each activity, then link to its source. Keep the learner result separate from the published expected answer. Use paths such as `cognitive/bayesian_inference` and `cognitive/generative_model` as glossary cross-references, and leave course, START, and cognitive glossary identities in their own source namespaces. The MIT Press textbook route uses the publisher's edition and original learning notes. [Education contract](https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/docs/workflows/education.md) · [Active Skillference pointer policy](https://github.com/ActiveInferenceInstitute/Active_Skillference/blob/8d43314db5930f038a5e6cce377ec5884559c514/data/course_material_sources.yaml) · [Cognitive glossary](https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/glossary.md) · [MIT Press textbook](https://doi.org/10.7551/mitpress/12441.001.0001)

## Fit the route to the learner's time and tools

A learner with 20 minutes, no installation, and a goal of explaining precision can start with one START fixture. Ask them to predict which posterior will be narrower, then check the two widths on paper or in the saved lab. Continue to the categorical observation-swap exercise when the learner can distinguish the prior, observation and posterior.

Give the learner an ordered list of activities, with the objective, minutes, runtime, prerequisite and checkpoint for each. Put an unmet prerequisite before its dependent exercise and omit activities outside the time or runtime limit. Record an answer as observed only when the learner supplies it.

## First check

For a learner with 20 minutes and no package installation, use the paper option in the START Gaussian lab. Give a first activity and a checkpoint that asks the learner to identify the narrower result and explain why. If the learner can calculate both means but confuses width with mean, repeat a width comparison before advancing to a categorical likelihood lesson.

## Choose a reference

- [First lessons by audience and goal](references/first-lesson.md). Open to match a learner’s goal and available time to a concrete first lesson and checkpoint.
- [A worked sequence from perception to action](references/perception-to-action.md). Open for a progression through START, Active Skillference, Step-by-Step, and College 101 Action.

## Inputs

- Learning goal and available time
- Current mathematics and programming experience
- Preferred format or accessibility needs

## Expected outputs

- Short lesson sequence with exact source links
- Prerequisites and a learner checkpoint

## Sources

- <https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/docs/workflows/education.md>
- <https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/software/docs/COURSE_CATALOG.md>
- <https://github.com/ActiveInferenceInstitute/Active_Skillference/blob/8d43314db5930f038a5e6cce377ec5884559c514/data/course_material_sources.yaml>
- <https://github.com/ActiveInferenceInstitute/cognitive/blob/ed2259834f590634ee69590824c0e89e2423dda3/knowledge_base/glossary.md>
- <https://github.com/ActiveInferenceInstitute/Start/blob/01c1af532416a4519daa5186b1f609bdba87f33e/specs/education/gaussian-perception.json>
- <https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/catalog/lessons.json>
