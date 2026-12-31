#[allow(dead_code)]
#[path = "sim/data.rs"]
mod data;
#[allow(dead_code)]
#[path = "sim/engine.rs"]
mod engine;
#[allow(dead_code)]
#[path = "sim/rng.rs"]
mod rng;
#[allow(dead_code)]
#[path = "sim/scoring.rs"]
mod scoring;
#[allow(dead_code)]
#[path = "sim/types.rs"]
mod types;

mod encode;
mod names;
mod nn;

use data::GameData;
use encode::encode_live;
use nn::SilverNet;
use serde_json::{json, Value};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const DEFAULT_SAVED: &str = r"C:\Program Files\SilverPalaceLauncherGlobal\Silver Palace\SilverPalace\Saved";
const CONFIG_FILE: &str = "BalatroAdvisor_Config.txt";
const CKPT_LABEL: &str = "s2_best";

fn pause_exit(msg: &str) -> ! {
    eprintln!("\n{}", msg);
    eprint!("Press Enter to exit...");
    let _ = io::stderr().flush();
    let mut s = String::new();
    let _ = io::stdin().read_line(&mut s);
    std::process::exit(1);
}

fn exe_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_else(|| PathBuf::from("."))
}

fn resolve_saved_dir(cli_dir: Option<PathBuf>) -> PathBuf {
    if let Some(d) = cli_dir {
        if d.exists() { return d; }
    }
    let cfg_path = exe_dir().join(CONFIG_FILE);
    if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
        for line in raw.lines() {
            if let Some(val) = line.trim().strip_prefix("saved_dir=") {
                let p = PathBuf::from(val.trim());
                if p.exists() { return p; }
            }
        }
    }
    let def = PathBuf::from(DEFAULT_SAVED);
    if def.exists() { return def; }

    println!("Could not find Silver Palace Saved folder automatically.");
    println!("Paste full path to SilverPalace\\Saved (e.g. D:\\Games\\Silver Palace\\SilverPalace\\Saved):");
    loop {
        print!("> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).is_err() {
            pause_exit("Failed to read path.");
        }
        let cleaned = line.trim().trim_matches('"');
        let p = PathBuf::from(cleaned);
        if p.exists() {
            let _ = std::fs::write(&cfg_path, format!("saved_dir={}\r\n", p.display()));
            println!("Saved config to {}", cfg_path.display());
            return p;
        }
        println!("Path not found: {} (try again)", p.display());
    }
}

fn card_label(c: &Value) -> String {
    let bt = c["buff_type"].as_u64().unwrap_or(0);
    let base = if bt == 8 {
        "Chaos".to_string()
    } else {
        format!("{}{}", names::rank_name(c["number"].as_u64().unwrap_or(0)), names::suit_name(c["suit"].as_u64().unwrap_or(0)))
    };
    let ed = names::ed_name(c["edition"].as_u64().unwrap_or(0));
    let bn = if bt == 8 { "" } else { names::buff_name(bt) };
    let mut tags = Vec::new();
    if !ed.is_empty() { tags.push(ed); }
    if !bn.is_empty() { tags.push(bn); }
    if tags.is_empty() { base } else { format!("{}[{}]", base, tags.join("/")) }
}

fn describe_action(a: usize, st: &Value, card_order: &[usize], joker_order: &[usize], shop_slots: &[usize]) -> String {
    let data = GameData::global();
    let hand = st["hand"].as_array();
    let cons = st["consumables"].as_array();
    let shop = st["shop_items"].as_array();
    let jokers = st["jokers"].as_array();
    if a < 13 {
        if let (Some(h), Some(&li)) = (hand, card_order.get(a)) {
            if let Some(c) = h.get(li) { return format!("Pick #{} ({})", li + 1, card_label(c)); }
        }
        return format!("Pick [{}]", a);
    }
    if a == 13 { return "PLAY".to_string(); }
    if a == 14 { return "DISCARD".to_string(); }
    if a == 15 || a == 16 {
        let i = a - 15;
        let nm = cons.and_then(|arr| arr.get(i)).map(|x| names::tarot_name(x["id"].as_u64().unwrap_or(0) as u8)).unwrap_or("?");
        return format!("USE Seal #{}: {}", i + 1, nm);
    }
    if a == 17 || a == 18 {
        let i = a - 17;
        let nm = cons.and_then(|arr| arr.get(i)).map(|x| names::tarot_name(x["id"].as_u64().unwrap_or(0) as u8)).unwrap_or("?");
        return format!("SELL Seal #{}: {}", i + 1, nm);
    }
    if (19..=22).contains(&a) {
        let si = a - 19;
        let li = shop_slots.get(si).copied().unwrap_or(si);
        if let Some(o) = shop.and_then(|arr| arr.get(li)) {
            let it = o["item_type"].as_u64().unwrap_or(0);
            let oid = o["id"].as_u64().unwrap_or(0) as u8;
            let ed_i = o["edition"].as_u64().unwrap_or(1).max(1) as u8;
            let mut pr = o["price"].as_i64().unwrap_or(0) as i32;
            if pr <= 0 {
                pr = match it {
                    1 => data.jokers.get(oid as usize).and_then(|x| x.as_ref()).map(|j| j.pick_buy_price(ed_i)).unwrap_or(0),
                    2 => data.planets.get(oid as usize).and_then(|x| x.as_ref()).map(|p| p.buy_price).unwrap_or(0),
                    3 => data.tarots.get(oid as usize).and_then(|x| x.as_ref()).map(|t| t.buy_price).unwrap_or(0),
                    _ => 0,
                };
            }
            return match it {
                1 => {
                    let ed = names::ed_name(ed_i as u64);
                    let et = if o["is_eternal"].as_bool().unwrap_or(false) { " [ET]" } else { "" };
                    let pfx = if ed.is_empty() { String::new() } else { format!("{} ", ed) };
                    format!("BUY #{}: {}{}{} (${})", li + 1, pfx, names::joker_name(oid), et, pr)
                }
                2 => format!("BUY #{}: {} (${})", li + 1, names::planet_name(oid), pr),
                3 => format!("BUY #{}: {} (${})", li + 1, names::tarot_name(oid), pr),
                _ => format!("BUY #{}", li + 1),
            };
        }
        return format!("BUY #{}", li + 1);
    }
    if a == 23 {
        let rc = st["refresh_cost"].as_i64().unwrap_or(4 + st["shop_refresh_count"].as_i64().unwrap_or(0));
        return format!("REROLL (${})", rc);
    }
    if a == 24 { return "NEXT ROUND".to_string(); }
    let ji = a - 25;
    if let (Some(js), Some(&li)) = (jokers, joker_order.get(ji)) {
        if let Some(j) = js.get(li) {
            return format!("SELL #{}: {}", li + 1, names::joker_name(j["joker_id"].as_u64().unwrap_or(0) as u8));
        }
    }
    format!("Act {}", a)
}

fn eval_masked(net: &SilverNet, enc: &encode::EncodedState) -> (usize, f32, [f32; 36]) {
    let (raw_logits, val) = net.forward(&enc.obs, &enc.ids);
    let mut best_a = 0usize;
    let mut mx = f32::NEG_INFINITY;
    let mut masked = [f32::NEG_INFINITY; 36];
    for a in 0..36 {
        if enc.mask[a] != 0 {
            masked[a] = raw_logits[a];
            if raw_logits[a] > mx { mx = raw_logits[a]; best_a = a; }
        }
    }
    let mut probs = [0.0f32; 36];
    let mut sum_e = 0.0f32;
    for a in 0..36 {
        if enc.mask[a] != 0 {
            let e = (masked[a] - mx).exp();
            probs[a] = e;
            sum_e += e;
        }
    }
    if sum_e > 0.0 {
        for p in &mut probs { *p /= sum_e; }
    }
    (best_a, val, probs)
}

fn rollout_from(net: &SilverNet, st: &Value, first_a: usize, enc0: &encode::EncodedState) -> (usize, Vec<usize>, String, Vec<String>) {
    let mut picked_live = Vec::new();
    let mut sel_mask = 0u16;
    let mut last_sel: i32;
    let mut cur_a = first_a;
    for _ in 0..6 {
        if cur_a < 13 {
            if let Some(&li) = enc0.card_live_order.get(cur_a) { picked_live.push(li); }
            sel_mask |= 1u16 << cur_a;
            last_sel = cur_a as i32;
            let e = encode_live(st, sel_mask, last_sel);
            cur_a = eval_masked(net, &e).0;
        } else {
            break;
        }
    }
    let hand = st["hand"].as_array();
    let picked_labels: Vec<String> = picked_live.iter().filter_map(|&li| {
        hand.and_then(|h| h.get(li)).map(|c| format!("#{} {}", li + 1, card_label(c)))
    }).collect();
    let cmd_label = describe_action(cur_a, st, &enc0.card_live_order, &enc0.joker_live_order, &enc0.shop_live_slots);
    (cur_a, picked_live, cmd_label, picked_labels)
}

fn advise(net: &SilverNet, st: &Value) -> Value {
    let bs = st["blind_state"].as_u64().unwrap_or(0);
    let hand_len = st["hand"].as_array().map(|a| a.len()).unwrap_or(0);
    let round = st["current_round"].as_i64().unwrap_or(0);
    if bs == 0 || (bs == 1 && hand_len == 0) {
        return json!({
            "ok": true, "ckpt": CKPT_LABEL, "blind_state": bs, "round": round, "value": 0.0,
            "summary": "WAITING (transition)", "command_action": -1, "command_label": "WAIT",
            "picked_live_indices_0": [], "picked_live_indices_1": [], "picked_cards": [],
            "needs_joker_sort": false, "joker_live_order_0": [], "joker_sort_labels": [],
            "top_actions": [], "alt_plan": Value::Null,
        });
    }

    let enc0 = encode_live(st, 0, -1);
    if enc0.mask.iter().all(|&m| m == 0) {
        return json!({
            "ok": true, "ckpt": CKPT_LABEL, "blind_state": bs, "round": round, "value": 0.0,
            "summary": "WAITING (no legal actions)", "command_action": -1, "command_label": "WAIT",
            "picked_live_indices_0": [], "picked_live_indices_1": [], "picked_cards": [],
            "needs_joker_sort": false, "joker_live_order_0": [], "joker_sort_labels": [],
            "top_actions": [], "alt_plan": Value::Null,
        });
    }

    let (a0, v0, probs0) = eval_masked(net, &enc0);
    let mut valid: Vec<usize> = (0..36).filter(|&a| enc0.mask[a] != 0).collect();
    valid.sort_by(|&x, &y| probs0[y].partial_cmp(&probs0[x]).unwrap_or(std::cmp::Ordering::Equal));
    let top_actions: Vec<Value> = valid.iter().copied().take(4).map(|a| {
        json!({
            "action": a,
            "prob": ((probs0[a] as f64) * 10000.0).round() / 10000.0,
            "label": describe_action(a, st, &enc0.card_live_order, &enc0.joker_live_order, &enc0.shop_live_slots),
        })
    }).collect();

    let (cur_a, picked_live, cmd_label, picked_labels) = rollout_from(net, st, a0, &enc0);
    let summary = if picked_labels.is_empty() { cmd_label.clone() } else { format!("{}: {}", cmd_label, picked_labels.join(", ")) };

    // In Playing mode, roll out the #2 branch as a concrete ALT plan (instead of confusing Pick #...)
    let mut alt_plan = Value::Null;
    if bs == 1 {
        if let Some(&a1) = valid.get(1) {
            let p1 = probs0[a1];
            if p1 >= 0.02 {
                let (_ca, _pl, al_cmd, al_cards) = rollout_from(net, st, a1, &enc0);
                let al_sum = if al_cards.is_empty() { al_cmd.clone() } else { format!("{}: {}", al_cmd, al_cards.join(", ")) };
                if al_sum != summary {
                    alt_plan = json!({
                        "prob": ((p1 as f64) * 10000.0).round() / 10000.0,
                        "command_label": al_cmd,
                        "picked_cards": al_cards,
                        "summary": al_sum,
                    });
                }
            }
        }
    }

    let needs_sort = enc0.joker_live_order.len() > 1 && enc0.joker_live_order.iter().enumerate().any(|(i, &v)| i != v);
    let jokers = st["jokers"].as_array();
    let sort_labels: Vec<String> = enc0.joker_live_order.iter().filter_map(|&li| {
        jokers.and_then(|js| js.get(li)).map(|j| format!("#{} {}", li + 1, names::joker_name(j["joker_id"].as_u64().unwrap_or(0) as u8)))
    }).collect();

    json!({
        "ok": true, "ckpt": CKPT_LABEL, "blind_state": bs, "round": round,
        "value": ((v0 as f64) * 1000.0).round() / 1000.0,
        "best_prob": ((probs0[a0] as f64) * 10000.0).round() / 10000.0,
        "summary": summary, "command_action": cur_a, "command_label": cmd_label,
        "picked_live_indices_0": picked_live,
        "picked_live_indices_1": picked_live.iter().map(|x| x + 1).collect::<Vec<_>>(),
        "picked_cards": picked_labels,
        "needs_joker_sort": needs_sort,
        "joker_live_order_0": enc0.joker_live_order,
        "joker_sort_labels": sort_labels,
        "shop_live_slots_0": enc0.shop_live_slots,
        "top_actions": top_actions,
        "alt_plan": alt_plan,
    })
}

fn format_hud_text(adv: &Value) -> String {
    if adv["command_action"].as_i64().unwrap_or(-1) == -1 {
        return format!("R{} | {}", adv["round"].as_i64().unwrap_or(0), adv["summary"].as_str().unwrap_or("WAITING"));
    }
    let bs = adv["blind_state"].as_u64().unwrap_or(0);
    let pct = adv["best_prob"].as_f64().unwrap_or(0.0) * 100.0;
    let mut lines = vec![format!("R{}  |  V={:.2}  |  {}", adv["round"].as_i64().unwrap_or(0), adv["value"].as_f64().unwrap_or(0.0), CKPT_LABEL)];

    let picked = adv["picked_cards"].as_array().cloned().unwrap_or_default();
    if !picked.is_empty() {
        lines.push(format!("BEST ({:.0}%): {}", pct, adv["command_label"].as_str().unwrap_or("")));
        for chunk in picked.chunks(3) {
            let s: Vec<&str> = chunk.iter().filter_map(|x| x.as_str()).collect();
            lines.push(format!("  {}", s.join(", ")));
        }
    } else {
        lines.push(format!("BEST: {}", adv["summary"].as_str().unwrap_or("")));
    }

    if bs == 1 {
        if let Some(alt) = adv.get("alt_plan").and_then(|x| x.as_object()) {
            let ap = alt.get("prob").and_then(|x| x.as_f64()).unwrap_or(0.0) * 100.0;
            let ac = alt.get("command_label").and_then(|x| x.as_str()).unwrap_or("");
            lines.push(format!("ALT ({:.0}%): {}", ap, ac));
            if let Some(cards) = alt.get("picked_cards").and_then(|x| x.as_array()) {
                for chunk in cards.chunks(3) {
                    let s: Vec<&str> = chunk.iter().filter_map(|x| x.as_str()).collect();
                    if !s.is_empty() { lines.push(format!("  {}", s.join(", "))); }
                }
            }
        }
    } else if bs == 2 {
        if let Some(top) = adv["top_actions"].as_array() {
            if !top.is_empty() {
                lines.push("TOP OPTIONS:".to_string());
                for ta in top.iter().take(3) {
                    lines.push(format!("  {:4.0}%  {}", ta["prob"].as_f64().unwrap_or(0.0) * 100.0, ta["label"].as_str().unwrap_or("")));
                }
            }
        }
    }

    if adv["needs_joker_sort"].as_bool().unwrap_or(false) {
        lines.push("REORDER (top->bottom):".to_string());
        if let Some(jl) = adv["joker_sort_labels"].as_array() {
            for (i, jv) in jl.iter().enumerate() {
                lines.push(format!("  {}. {}", i + 1, jv.as_str().unwrap_or("")));
            }
        }
    }
    lines.join("\n")
}


fn format_kv_and_hud(adv: &Value) -> String {
    let cmd = adv["command_action"].as_i64().unwrap_or(-1);
    let bs = adv["blind_state"].as_u64().unwrap_or(0);
    let jsort = if adv["needs_joker_sort"].as_bool().unwrap_or(false) { 1 } else { 0 };
    let picks = adv["picked_live_indices_1"].as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v.to_string())).collect::<Vec<_>>().join(","))
        .unwrap_or_default();
    let jorder = adv["joker_live_order_0"].as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v.to_string())).collect::<Vec<_>>().join(","))
        .unwrap_or_default();
    let sslots = adv["shop_live_slots_0"].as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v.to_string())).collect::<Vec<_>>().join(","))
        .unwrap_or_default();
    let rnd = adv["round"].as_i64().unwrap_or(0);
    format!(
        "cmd={}\nbs={}\nrnd={}\npicks={}\njsort={}\njorder={}\nsslots={}\n---\n{}",
        cmd, bs, rnd, picks, jsort, jorder, sslots, format_hud_text(adv)
    )
}

fn send_http(stream: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let hdr = format!("HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", status, ctype, body.len());
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn read_state_retry(path: &Path) -> Option<Value> {
    for _ in 0..4 {
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(v) = serde_json::from_str::<Value>(&raw) { return Some(v); }
        }
        std::thread::sleep(Duration::from_millis(12));
    }
    None
}

fn handle_conn(mut stream: TcpStream, net: &SilverNet, state_path: &Path, last_log: &Mutex<String>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut buf = vec![0u8; 65536];
    let n = match stream.read(&mut buf) { Ok(n) if n > 0 => n, _ => return };
    let req = String::from_utf8_lossy(&buf[..n]).to_string();
    let first = req.lines().next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let full_path = parts.next().unwrap_or("/");
    let path = full_path.split('?').next().unwrap_or("/");

    match (method, path) {
        ("GET", "/health") => {
            let b = serde_json::to_vec(&json!({"ok": true, "ckpt": CKPT_LABEL, "engine": "rust_standalone"})).unwrap();
            send_http(&mut stream, "200 OK", "application/json", &b);
        }
        ("GET", "/advise") | ("GET", "/advise_text") | ("GET", "/advise_kv") => {
            match read_state_retry(state_path) {
                Some(st) => {
                    let adv = advise(net, &st);
                    if path == "/advise_kv" {
                        let txt = format_kv_and_hud(&adv);
                        if adv["command_action"].as_i64().unwrap_or(-1) != -1 {
                            let msg = format!("[HTTP] R{} {} (V={})", adv["round"].as_i64().unwrap_or(0), adv["summary"].as_str().unwrap_or(""), adv["value"]);
                            if let Ok(mut guard) = last_log.lock() {
                                if *guard != msg {
                                    *guard = msg.clone();
                                    println!("{}", msg);
                                }
                            }
                        }
                        send_http(&mut stream, "200 OK", "text/plain; charset=utf-8", txt.as_bytes());
                    } else if path == "/advise_text" {
                        let txt = format_hud_text(&adv);
                        send_http(&mut stream, "200 OK", "text/plain; charset=utf-8", txt.as_bytes());
                    } else {
                        let b = serde_json::to_vec(&adv).unwrap();
                        send_http(&mut stream, "200 OK", "application/json", &b);
                    }
                }
                None => {
                    if path == "/advise_text" || path == "/advise_kv" {
                        send_http(&mut stream, "200 OK", "text/plain; charset=utf-8", b"cmd=-1\nbs=0\n---\nWaiting for Balatro state...");
                    } else {
                        send_http(&mut stream, "404 Not Found", "application/json", br#"{"ok":false,"error":"state not found"}"#);
                    }
                }
            }
        }
        ("POST", "/advise") => {
            let body_str = req.split("\r\n\r\n").nth(1).unwrap_or("");
            match serde_json::from_str::<Value>(body_str) {
                Ok(st) => {
                    let b = serde_json::to_vec(&advise(net, &st)).unwrap();
                    send_http(&mut stream, "200 OK", "application/json", &b);
                }
                Err(e) => {
                    let b = serde_json::to_vec(&json!({"ok": false, "error": e.to_string()})).unwrap();
                    send_http(&mut stream, "400 Bad Request", "application/json", &b);
                }
            }
        }
        _ => send_http(&mut stream, "404 Not Found", "application/json", br#"{"ok":false}"#),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let net = Arc::new(SilverNet::load_embedded());

    if args.iter().any(|a| a == "--self-test") {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).expect("stdin");
        let st: Value = serde_json::from_str(&s).expect("json");
        let enc = encode_live(&st, 0, -1);
        let (logits, val) = net.forward(&enc.obs, &enc.ids);
        println!("{}", json!({"logits": logits.to_vec(), "value": val, "mask": enc.mask.to_vec()}));
        return;
    }

    let mut port: u16 = 4176;
    let mut cli_saved: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--port" && i + 1 < args.len() {
            port = args[i + 1].parse().unwrap_or(4176);
            i += 2;
        } else if args[i] == "--saved-dir" && i + 1 < args.len() {
            cli_saved = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let saved_dir = resolve_saved_dir(cli_saved);
    let state_path = saved_dir.join("BalatroLiveState.json");
    let last_log = Arc::new(Mutex::new(String::new()));
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => pause_exit(&format!("Port {} already in use or failed to bind: {}", port, e)),
    };
    println!("=== BalatroAdvisor Standalone (Rust, zero Python) ===");
    println!("Model:     {} embedded (581,834 params, FP32 CPU)", CKPT_LABEL);
    println!("Listening: http://127.0.0.1:{}", port);
    println!("Watching:  {}", state_path.display());

    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            let n = Arc::clone(&net);
            let sp = state_path.clone();
            let ll = Arc::clone(&last_log);
            std::thread::spawn(move || handle_conn(stream, &n, &sp, &ll));
        }
    }
}