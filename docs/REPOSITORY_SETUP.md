# Repository maintenance

Before distributing the project, review the applicable dataset and model licences. Confirm you may redistribute the annotated benchmark queries, cached model scores and derived binary masks before publishing. Otherwise keep those materials in the private LMS archive and explain the restricted inputs in the public README.

1. Extract this ZIP to a folder. Clone https://github.com/Rukh-sana/nothing-to-segment-Image-Segmentation-.git using GitHub Desktop or Git.
2. Copy the complete contents of the extracted ZIP into the cloned repository (including every folder and .gitignore). Do not overwrite the hidden .git folder. Do not upload only the ZIP or only the root-level files.
3. Review the changed files in GitHub Desktop; commit, then push to origin/main. Alternatively, use git add . then git status, git commit -m "Update reproducible segmentation project", and git push origin main. Do not force-push.
4. The root must show scripts/, qscv/, nts/, tests/, work/, notebooks/, audited_results/, docs/, reproduce_pilot.py, requirements-cpu.txt, README.md and readme.txt.
5. Open the public repo in a fresh browser session; verify the relative README links and clone it again. Run python -m pip install -r requirements-cpu.txt and python reproduce_pilot.py (python main.py is an alias). Nine evaluation/triage tests must pass, and the final message must identify cached CPU replay, not fresh GPU inference.

This bundle omits the private LMS deck, video, proposal, original photo overlays and notebook outputs. It includes the supplied derived masks, query manifests and score files needed for reproducibility; do not publish them without appropriate permission.
