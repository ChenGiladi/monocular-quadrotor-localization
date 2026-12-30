# Data and model index

No recordings, test poses, pretrained weights or third-party code are included. Follow each provider's terms. Run code from the recorded_flights tree.

| Task | Source | Where to start |
|---|---|---|
| Object position from one camera | MAV6D, sampled using CTU and original lists | [flight preparation](../gate/mav/README.md) |
| Two-aircraft overlap | DPJAIT v6, R04_D2 | [flight retrieval](../gate/flights/README.md), [tracking](track/README.md) |
| Outdoor transfer | ETH image-center annotations | [outdoor tests](../gate/other/README.md) |
| Frozen DA2 outdoor Small, DP2 Small, DA3 Small, DA3 Metric Large and DPT Large | Provider code and weight identifiers | [direct inference](backends/FAST.md) |
| Jeveration BF16 | Released dense prediction head | [lab and workstation reproduction](backends/JEVERATION.md) |
| Point correspondence | CoTracker3 offline and CoWTracker2 | See below |

## Retrospective point check

Use upstream facebookresearch repositories co-tracker and cowtracker2. Extract them in internal/points/co-tracker and internal/points/cowtracker2. The upstream main ZIP files used for this experiment had SHA-256 digests 9bfa89b01c9b8dd024a5edebdd4a6c44c6f9e65af635e294c1a8bd0d0ccf77e7 and 349c1112f1257b823026dee59067c1d49afea9b50aa39938f8a0d1865718f8c0 respectively. Check the upstream revision before comparing results. Obtain the local files below from their official Hugging Face pages and verify them. Use an isolated environment with the upstream model dependencies and a compatible CUDA build of PyTorch. No token is required for the public checkpoints.

| Repository | File in internal/points | SHA-256 |
|---|---|---|
| facebook/cotracker3 | scaled_offline.pth | 2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834 |
| facebook/cowtracker2 | cowtracker2.safetensors | 207ddcc0e8aca0edd618d631d7c1089db079dbadb60d41c1a19b76d73b9d8587 |

## Scope

The map comparison uses one configuration per row. It does not pool different input sizes, weight quantizations or frame counts. Historical model audits on unrelated images cannot supply scores here. A run needs the same ordered observations and a full set of finite outputs. Iris-Z Small has no eligible run because the required base component was unavailable. Marigold V2 requires the full transformer, adapters and a separate streaming environment. Only rows with complete paired measurements appear in result tables.
