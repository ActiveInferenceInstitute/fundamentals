# First lessons by audience and goal

## Choose the first lesson

| Learner goal | First stop | Checkpoint |
|---|---|---|
| Talk through a first example with minimal mathematics | Choose the Elementary, Family, or Middle School track appropriate to the audience and use its Systems or Perception activity. | Explain the difference between what was observed and what the observer inferred. [Course catalogue](https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/software/docs/COURSE_CATALOG.md) |
| Explain precision and belief updating in 20 minutes | Use the START Gaussian perception lab on paper or open the bundled simulator in a browser. The calculations work offline after acquiring the HTML file. | Predict how the same observation gains weight as sensory precision rises and compare the posterior widths. [START lab](https://github.com/ActiveInferenceInstitute/Start/blob/01c1af532416a4519daa5186b1f609bdba87f33e/docs/guides/gaussian_perception_lab.md) |
| Build a first discrete model | Choose College 101 or the relevant mathematics and computer science units, then follow the Step-by-Step foundations lesson. | Label the meanings and dimensions of the likelihood and prior, calculate a posterior, and compare it with a recorded output. [Course catalogue](https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/software/docs/COURSE_CATALOG.md) · [Step-by-Step lesson registry](https://github.com/ActiveInferenceInstitute/Step_By_Step_Active_Inference/blob/30c25a2a730e639c97858b286b447e9e711d46cd/catalog/lessons.json) |
| Prepare an advanced reading group or learn research methods | Choose Advanced 401, the Core mathematics units, or a worked example from Fundamentals. | Identify the assumptions in a chosen derivation and verify a limited numerical case. [Course catalogue](https://github.com/ActiveInferenceInstitute/courses/blob/86eeddc24e8ce491a628be59a5ed732ede608d2e/software/docs/COURSE_CATALOG.md) · [Fundamentals](https://github.com/ActiveInferenceInstitute/fundamentals/blob/e409b2e30bcf0a4f3530489fd50a6b91c089e0ec/README.md) |

## Check that a learner can transfer one step

After a short discrete-perception explanation, offer the same observation model with a different prior. Ask which state gets more posterior mass and why before showing the calculation. If the learner uses only likelihood, return to prior-times-likelihood with a two-state table. Move to policy selection after the learner can separate updated belief from the action a policy recommends.

## Select remediation from the learner's response

Give the paper variant of the precision lab to a learner without the runtime. Ask them first to predict the direction of change and then to compare the two widths. If they can reproduce the mean shift but conflate width with the location of the mean, add a brief width-only comparison before moving to an observation swap. Record the observed response separately from the planned checkpoint. A learner who has supplied no answer can still receive the plan.
