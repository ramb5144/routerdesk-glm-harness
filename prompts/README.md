# Prompt profile

`astra-local/` contains the compact runtime profile used by the GLM harness. It is an adaptation inspired by a third-party public prompt collection: [CL4R1T4S](https://github.com/elder-plinius/CL4R1T4S/tree/main/OPENAI/Codex_Desktop). It is not an official OpenAI distribution, and the collection's authenticity has not been established.

The larger upstream prompt and tool-schema archives were not needed by the runtime and are not included. The profile loader reads only `system.md` and `tools.json` in `astra-local/`. Use `--profile minimal` to select the smaller baseline.
