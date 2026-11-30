# ASF adaptation boundary

Primary reference: Dong-Hee Paek and Seung-Hyun Kong, “Availability-aware
Sensor Fusion via Unified Canonical Space,” NeurIPS 2025
([official proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/80bd5c815cdb033ac23eb27605adaaba-Abstract-Conference.html),
[arXiv 2503.07029](https://arxiv.org/abs/2503.07029)).

The paper uses sensor-specific BEV encoders, Unified Canonical Projection
(UCP), Cross-Attention across Sensors Along Patches (CASAP), and training across
sensor combinations. This project adopts those principles but does not claim an
exact reproduction.

| Aspect | Paper | This project |
|---|---|---|
| Sensors | Camera, LiDAR, 4D Radar | `front_l` camera and OS2 LiDAR only |
| Fusion unit | Spatial BEV patches | One Camera/LiDAR token pair per physical proposal |
| Canonical space | Learned sensor-specific UCP | Two separate 2-layer UCP projections to 256-D |
| CASAP | Attention across sensors along spatial patches | Attention across the two sensor tokens for one object patch |
| SCL | Sensor-combination robustness objective | Same-weight category task loss over full/camera-only/LiDAR-only plus a small consistency term |
| Availability | Attention adapts under degradation/failure | Explicit supervised availability heads plus hard missing-sensor masks |
| Detection | Learned detection framework | Deterministic class-agnostic raw-XYZ proposals followed by learned object semantics |

No paper code, K-Radar data, or paper checkpoint is imported. The implementation
is therefore named **Camera–LiDAR adaptation inspired by ASF**. Its results may
not be compared numerically to the paper as if they were the same task or model.
