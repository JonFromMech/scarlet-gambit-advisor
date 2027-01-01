# Scarlet Gambit Advisor (Standalone Rust Engine)

Standalone, zero-Python CPU inference server for the Silver Palace Scarlet Gambit mod (`BalatroAdvisor.exe`). Embeds the trained `s2_best` Set-Transformer weights (`s2_best.bin`, 581,834 FP32 parameters), the Rust state encoder, and the 12 config tables into a single binary.

Note: The in-game `.pak` / `.utoc` UI mod is distributed on Nexus Mods. This repo holds the full source for `BalatroAdvisor.exe` so anyone can audit and build it themselves.

## Related Repositories
- Silver Palace PPO Model & Rust Sim: https://github.com/JonFromMech/silver-palace-scarlet-gambit-RL
- Silver Palace Local Remake: https://github.com/JonFromMech/silver-palace-scarlet-gambit-remake
- Tooltip.GG Remake: https://github.com/JonFromMech/scarlet-gambit-Tooltip-remake
- Tooltip.GG PPO Model: https://github.com/JonFromMech/scarlet-gambit-tooltip-ppo-model-

## Build From Source
Requires Rust (`cargo`). No Python, CUDA, or external DLLs required.

~~~bash
cargo build --release
~~~
Output: `target/release/balatro_advisor.exe` (rename to `BalatroAdvisor.exe` if replacing the packaged binary).

## How It Works
- Listens locally on `http://127.0.0.1:4176` (no external network connections).
- Reads `BalatroLiveState.json` from Silver Palace's `Saved/` directory (checks `--saved-dir`, `BalatroAdvisor_Config.txt` next to the `.exe`, or default install path; prompts once and saves if not found).

### HTTP Endpoints
- `GET /health` - Health check
- `GET /advise` / `POST /advise` - Full JSON recommendation
- `GET /advise_text` - Formatted overlay text (official Scarlet Gambit names)
- `GET /advise_kv` - Structured directive header + overlay text for the in-game mod

### CLI Flags
~~~text
--port <u16>         Override HTTP port (default: 4176)
--saved-dir <path>   Override SilverPalace\Saved directory
--self-test          Read state JSON from stdin and emit raw logits/value/mask JSON
~~~

## Layout
- `src/main.rs` - HTTP server, config discovery, action rollout, and formatting
- `src/nn.rs` - Pure-Rust `SilverSetActorCritic` forward pass (FP32)
- `src/encode.rs` - Live JSON state encoder (`720`-float + `17`-ID obs, `36`-action mask)
- `src/names.rs` - Official Scarlet Gambit display names
- `src/sim/` - Vendored simulator modules (`data.rs`, `engine.rs`, `rng.rs`, `scoring.rs`, `types.rs`)
- `tables/` - 12 JSON config tables embedded at compile time
- `s2_best.bin` - Flat FP32 weights (`2,327,336` bytes) embedded at compile time

---

## Attribution & Disclaimer

- **Silver Palace & Scarlet Gambit**: *Silver Palace*, *Scarlet Gambit*, and all associated characters, artwork, music, card designs, and in-game assets are the intellectual property and copyright of Silver Studios (and/or its respective publishers/licensors). This project is an independent, unofficial fan-made research study and is not affiliated with, endorsed by, or sponsored by Silver Studios.
- **Balatro**: *Balatro* is created by LocalThunk and published by Playstack. *Scarlet Gambit* is an in-game minigame inspired by Balatro mechanics.
- **Tooltip.GG**: Tooltip.GG is an independent fan resource website. This repository does not contain or redistribute any proprietary code, scripts, compiled binaries, page dumps, or data tables belonging to Tooltip.GG. All third-party Tooltip.GG files originally referenced during early exploratory research have been completely removed from this repository and its version history at the request of the site owner.
- **Non-Commercial / Educational Use**: This repository and all accompanying code, models, and data are provided strictly for educational, academic, and reinforcement learning research purposes under fair use. No commercial use or monetization is intended.
- **Warranty Disclaimer**: All software and models are provided "as is" without warranty of any kind, express or implied. Use of any accompanying game modifications or standalone tools is done at the user's own discretion and risk.
