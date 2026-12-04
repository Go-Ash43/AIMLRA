# Audit notes
- Audit start: 2026-12-04T19:58:01+05:30
- Original: /home/shure/datasets/AIMLRA_clean/v1 ; repo has no commits (HEAD unborn), all content untracked.
- Disclosure: one initial plain `git status` (without GIT_OPTIONAL_LOCKS=0) ran at ~19:57:39 before this audit;
  it bumped the mtime of AIMLRA_clean/.git/ (transient lock), no files under .git were added/changed; nothing under v1 touched.
  All later git reads use GIT_OPTIONAL_LOCKS=0.
- Takeover verifier initially reported an ordering-only difference due to locale. Canonical sorted path/hash manifests match exactly. Verifier now compares sorted complete manifests and fails on any real mismatch; original baseline files are untouched.
