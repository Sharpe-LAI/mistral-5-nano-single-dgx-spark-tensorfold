# Credits

- **Mistral AI / NVIDIA:** official Mistral 5 Nano open weights and model documentation.
- **sharpe-nl:** the Cyber fine-tune checkpoint, available with `CYBER=1`.
- **Ash Hart and TensorFold contributors:** the dedicated Zig/CUDA inference engine and
  the `tensorfold-nemochonk` build target.
- **AlexanderYW:** the single-DGX-Spark NemoChonk/TensorFold recipe was used as a
  technical reference for the pinned engine revision, SM12.1 build target, and lifecycle
  patterns.
- **MiaAI-Lab:** the single-Spark TensorFold recipe provided additional lifecycle and
  configuration patterns.
- **Mistral:** the official NemoChonk vLLM repository documents the model's native MTP,
  tokenizer, reasoning, and serving behavior.

This repository is an independent all-in-one implementation. It does not include model
weights or third-party source trees in Git. Refer to `NOTICE` for license and source
links, and to the upstream projects for their complete notices.
