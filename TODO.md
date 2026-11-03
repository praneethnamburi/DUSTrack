# TODO

Deferred work for DUSTrack. Shipped history lives in `CHANGELOG.md`;
cross-portfolio sequencing in `pn-portfolio/ROADMAP.md`.

## External-user onboarding

Raised by the first external-user bug report (2026-10-29: training failed on
DeepLabCut 3.0.x stable; fixed in `3269ffd`). The bug surfaced because
DUSTrack was only ever exercised against DLC `3.0.0rc13/rc14`, so it pointed
at three gaps:

- [ ] **Release 1.3.3** with the DLC 3.0.x fix. Until then, external users
      must install from GitHub `main`.
- [ ] **Exact, tested environment.** Publish a pinned lockfile (exact versions
      of DUSTrack, DeepLabCut, torch/CUDA, pydantic, numpy, …) alongside the
      loose `requirements.yml`. Also state the supported DeepLabCut range in
      the README/docs, and test against current DLC stable (CI or a
      pre-release smoke run of create project → training set → train 1 epoch)
      so a DLC release can't silently break the GUI again.
- [ ] **Step-by-step tutorial.** A video walkthrough of the full GUI workflow:
      import video → annotate → create DLC project → train → analyze →
      refine → retrain. Also rewrite the readthedocs walkthrough to match it;
      the external user found the current docs unclear.
