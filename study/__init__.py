"""GPU study: a trained bridge from a frozen expert into a frozen language model, with controls.

Run the modules from the repository root, for example ``python -m study.extract --help``.
The design and the bar of the go/no-go test are in ``study/REGISTERED_gate.md``.
"""

# Every public download is pinned to a commit so a run can be repeated exactly.
REVISIONS = {
    "yerevann/coco-karpathy": "448fdb1bc7b2d09e46881c4541a14d796a3d41e8",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Falconsai/nsfw_image_detection": "96cb0d0342c7afb80cab76ecc58b265fa44da256",
    "google/vit-base-patch16-224-in21k": "b4569560a39a0f1af58e3ddaf17facf20ab919b0",
    "google/vit-base-patch16-224": "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
}


def revision(repo: str) -> str:
    """The pinned commit of a repository; an unpinned repository is an error, not a silent 'latest'."""
    if repo not in REVISIONS:
        raise KeyError(f"{repo} has no pinned revision in study/__init__.py")
    return REVISIONS[repo]
