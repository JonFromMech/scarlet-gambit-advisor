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