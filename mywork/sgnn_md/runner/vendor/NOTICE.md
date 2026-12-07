# Vendored files (unmodified copies)

- **`sgnn_ts.py`:** TorchScript port of DMFF's `MolGNNForce` by the openmm-phyneo-plugin developer.
  - From branch `add-dod-sgnn-md-example`, commit `4ef5e9c910c658404579d251a9007cdd674356bf` of https://github.com/junminchen/openmm-phyneo-plugin (`examples/dod_sgnn_md/sgnn_ts.py`).
  - Copied unmodified from Codex's workspace `/mnt/home/rli10/PhyNEO_codex/mywork/sgnn_train/train_1204/hex_slab_350K_sgnn/sgnn_ts.py` (alpha cluster).
  - The surrounding repository's license applies (see the top-level LICENSE of the plugin repository).
- **`build_torch_plugin.sh`:** written by Codex (2026-12-06). It rebuilds the OpenMM-Torch v1.5 core and CUDA libraries against the OpenMM 8.5.1 headers and PyTorch 2.8.0+cu128, because the prebuilt OpenMM-Torch 1.5 CUDA wheel crashed at Context construction on the RTX PRO 6000 Blackwell.
  - Upstream source: tag `v1.5`, commit `9ef733c071f70a77588ac0f076b1a7a0848a7550` of https://github.com/openmm/openmm-torch.
  - It expects a `torch_runtime/` directory next to it containing PyTorch (installed with `pip --target`).
  - It writes `torch_runtime/local_plugin/libOpenMMTorch{,CUDA}.so`.
