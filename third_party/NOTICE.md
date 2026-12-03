# Upstream attribution

PDN-S, PDN-M and the autoencoder in `braid/networks.py` are adapted from
[nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD), commit
`fcab5146f84ae17597044ad5ddf1656ccf805401`, under Apache-2.0. The original
license is included as `EfficientAD-LICENSE`. Network layer definitions and
state-dict key ordering are unchanged; torchvision dataset helpers were removed.

The loss formulas and training hyperparameters in `braid/engine.py` follow
the same repository's `efficientad.py`. Data handling, tiled inference,
metrics, checkpoint format, resource checks and launch commands are adapted
for the braid experiment. The repository is an **unofficial reproduction**.

Paper: Kilian Batzner, Lars Heckler, Rebecca König, “EfficientAD: Accurate
Visual Anomaly Detection at Millisecond-Level Latencies”, WACV 2024.
https://openaccess.thecvf.com/content/WACV2024/papers/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.pdf

Teacher checkpoint sources are pinned to the same revision in
`braid/weights.py`; download verifies byte length and Git blob identity and
records SHA-256. They are not re-published in this repository. Existing DINOv3
weights are not compatible with these PDN parameter shapes.
