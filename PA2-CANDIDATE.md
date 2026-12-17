# Cascade-LLM PA-2.0 source review candidate

This branch is a source-only review handoff. It is not a release, an image, or a production deployment. The default and maintenance branch are unchanged.

The corresponding sealed R2 candidate passed a 20-case single-RTX-3090 correctness subset: 244 full-vocabulary comparisons met the frozen numeric and ordered Top-10 gates. This does not establish all configuration cells, long-running service behavior, official reservation-gated qualifications, or stable performance rankings. The public branch's own CI remains a separate check.

No private runs, model data, wheel, archive, or logs are included. The legacy Docker image/source manifest checks are unresolved and must not be bypassed. A separate release artifact and a complete inventory review are needed before release.
