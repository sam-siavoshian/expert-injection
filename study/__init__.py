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
    # further experts and reference encoders (commits checked against the hub on 25 Dec 2026)
    "dima806/facial_emotions_image_detection": "747cf16692eea925b54b7b543cf436848128b68d",
    "NTQAI/pedestrian_gender_recognition": "5bbae752fe1c7793c43f727b94198f385e53e2a6",
    "cvmil/dinov2-base_rice-leaf-disease-augmented_fft": "f80ba1b9970dce5aa7583be5fd57f6c49f61e407",
    "Ateeqq/ai-vs-human-image-detector": "60e82406916921b823616bee33397baab38af3f0",
    "rukundob451/convnext-tiny-224-finetuned-papsmear": "61e609039ac5d7b5dec2889b92b3d1b4b3b198ef",
    "varcoder/resnet-101-CivilEng11k_3Classes": "294ea30676e381b8069a9856ae4ffe636e296a3b",
    "microsoft/resnet-50": "34c2154c194f829b11125337b98c8f5f9965ff19",
    "facebook/dinov2-base": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    # the conversion pull request that adds safetensors weights; the main branch has pickled weights only
    "openai/clip-vit-base-patch16": "5ef227a78de3f75873f373246dac80def63b0003",
    # the experts' parent checkpoints; the first three are safetensors conversion pull requests (refs/pr/3, 4, 2)
    "microsoft/beit-base-patch16-224-pt22k-ft22k": "2ca3c80e490c7d8e2a99e5702af66039f21a3841",
    "facebook/convnext-tiny-224": "754ee4efa2810dce51a80eff8b21737c8da9a92f",
    "microsoft/resnet-101": "5b977138c80713ccee33a115e91899aea7a2f9a6",
    "google/siglip2-base-patch16-224": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    # labelled image sets in three experts' own domains (block O; study/domain.py)
    "Project-AgML/rice_leaf_disease_classification_india": "07f0debab8a2b52f731759bf7b859ab3f10dd3b1",
    "gabriellidenor/facial_emotion_images": "66ed6d322d737db165df2ab3059662281c6594c0",
    "Parveshiiii/AI-vs-Real": "bce7ac5b95c36c5013389341b94c75aa44882165",
}


def revision(repo: str) -> str:
    """The pinned commit of a repository; an unpinned repository is an error, not a silent 'latest'."""
    if repo not in REVISIONS:
        raise KeyError(f"{repo} has no pinned revision in study/__init__.py")
    return REVISIONS[repo]
