use crate::data::GameData;
use crate::engine::GameState;
use crate::scoring;
use crate::types::*;
use serde_json::Value;

pub const CARD_FEAT_DIM: usize = 32;
pub const JOKER_FEAT_DIM: usize = 14;
pub const CONS_FEAT_DIM: usize = 6;
pub const SHOP_FEAT_DIM: usize = 14;
pub const GLOB_DIM: usize = 82;
pub const FLOAT_OBS_DIM: usize =
    MAX_HAND_SLOTS * CARD_FEAT_DIM +
    MAX_JOKER_SLOTS * JOKER_FEAT_DIM +
    MAX_CONSUMABLE_SLOTS * CONS_FEAT_DIM +
    MAX_SHOP_SLOTS * SHOP_FEAT_DIM +
    GLOB_DIM; // 720

pub struct EncodedState {
    pub obs: Vec<f32>,
    pub ids: Vec<i64>,
    pub mask: [u8; ACTION_DIM],
    pub card_live_order: Vec<usize>,
    pub joker_live_order: Vec<usize>,
    pub shop_live_slots: Vec<usize>,
}

#[inline]
fn shop_offer_vocab_id(offer: &ShopOffer) -> i64 {
    match offer.item_type {
        ITEM_JOKER => offer.id as i64,
        ITEM_PLANET => 72 + offer.id as i64,
        ITEM_TAROT => 81 + offer.id as i64,
        _ => 0,
    }
}

pub fn encode_live(v: &Value, sel_mask: u16, last_sel: i32) -> EncodedState {
    let data = GameData::global();
    let player_id = v["player_id"].as_u64().unwrap_or(1).clamp(1, 6) as u8;
    let field_id_in = v["field_id"].as_i64().unwrap_or(0) as i32;
    let mut level_id = v["level_id"].as_i64().unwrap_or(0) as i32;
    if level_id == 0 && field_id_in > 0 {
        if let Some(lv) = data.levels.values().find(|lv| lv.field_id == field_id_in && lv.character_id == player_id) {
            level_id = lv.id;
        } else if let Some(lv) = data.levels.values().find(|lv| lv.field_id == field_id_in) {
            level_id = lv.id;
        }
    }
    if level_id == 0 {
        level_id = match player_id { 1 => 108, 2 => 203, 3 => 303, 4 => 403, 5 => 503, 6 => 603, _ => 108 };
    }
    let current_round = v["current_round"].as_i64().unwrap_or(1).max(1) as i32;
    let mut gs = GameState::new(1, player_id, level_id, current_round, true);

    if field_id_in > 0 { gs.field_id = field_id_in; }
    if let Some(lr) = v["last_round"].as_i64() { if lr > 0 { gs.last_round = lr as i32; } }
    if let Some(hs) = v["hell_start"].as_i64() { gs.hell_start = hs as i32; }
    if let Some(bn) = v["blue_notes"].as_bool() { gs.blue_notes = bn; }
    if let Some(er) = v["eternal_rate"].as_f64() { gs.eternal_rate = er as f32; }

    gs.game_state = v["game_state"].as_u64().unwrap_or(1) as u8;
    gs.blind_state = v["blind_state"].as_u64().unwrap_or(1) as u8;
    gs.current_round = current_round;
    gs.target_score = v["target_score"].as_i64().unwrap_or(gs.target_score);
    gs.total_score = v["total_score"].as_i64().unwrap_or(0);
    gs.max_hand_score = v["max_hand_score"].as_i64().unwrap_or(0);
    gs.current_money = v["current_money"].as_i64().unwrap_or(0) as i32;
    gs.hands_remaining = v["hands_remaining"].as_i64().unwrap_or(0) as i32;
    gs.discards_remaining = v["discards_remaining"].as_i64().unwrap_or(0) as i32;
    gs.hand_limit = v["hand_limit"].as_i64().unwrap_or(8) as i32;
    gs.max_joker_slots = v["max_joker_slots"].as_i64().unwrap_or(5) as i32;
    gs.max_consumable_slots = v["max_consumable_slots"].as_i64().unwrap_or(2) as i32;
    gs.shop_refresh_count = v["shop_refresh_count"].as_i64().unwrap_or(0) as i32;
    gs.refresh_cost = v["refresh_cost"].as_i64().unwrap_or((data.gc.shop_refresh_cost + gs.shop_refresh_count) as i64) as i32;

    let mut hand_pairs: Vec<(Card, usize)> = Vec::new();
    if let Some(arr) = v["hand"].as_array() {
        for (idx, c) in arr.iter().enumerate() {
            let mut card = Card::new(c["number"].as_u64().unwrap_or(0) as u8, c["suit"].as_u64().unwrap_or(0) as u8);
            card.buff_type = c["buff_type"].as_u64().unwrap_or(0) as u8;
            card.buff_value = c["buff_value"].as_i64().unwrap_or(0) as i16;
            card.edition = c["edition"].as_u64().unwrap_or(0) as u8;
            hand_pairs.push((card, idx));
        }
    }
    let weight = |c: &Card| -> u8 { if c.number == 0 { 0 } else if c.number == 1 { 14 } else { c.number } };
    hand_pairs.sort_by(|(a, ia), (b, ib)| {
        weight(b).cmp(&weight(a))
            .then_with(|| a.suit.cmp(&b.suit))
            .then_with(|| b.buff_type.cmp(&a.buff_type))
            .then_with(|| b.edition.cmp(&a.edition))
            .then_with(|| ia.cmp(ib))
    });
    let card_live_order: Vec<usize> = hand_pairs.iter().map(|(_, idx)| *idx).collect();
    gs.hand = hand_pairs.into_iter().map(|(c, _)| c).collect();

    gs.jokers.clear();
    if let Some(arr) = v["jokers"].as_array() {
        for (idx, jv) in arr.iter().enumerate() {
            let jid = jv["joker_id"].as_u64().unwrap_or(0) as u8;
            let ed = jv["edition"].as_u64().unwrap_or(1) as u8;
            let is_et = jv["is_eternal"].as_bool().unwrap_or(false);
            if let Some(mut j) = scoring::create_joker(data, jid, ed, is_et, &mut gs.rng) {
                j.pending_rec = idx as i32;
                if let Some(sp) = jv["sale_price"].as_i64() { if sp > 0 { j.sale_price = sp as i32; } }
                // Only copy dynamic fields on joker types that actually store them in rust_sim_sp training
                let t = j.joker_type;
                if matches!(t, 22 | 35 | 51 | 71 | 74 | 78 | 79) {
                    if let Some(ch) = jv["chips"].as_f64() { if ch != 0.0 { j.chips = ch; } }
                }
                if matches!(t, 65 | 68 | 75 | 84) {
                    if let Some(mu) = jv["mult"].as_f64() { if mu != 0.0 { j.mult = mu; } }
                }
                if matches!(t, 38 | 47 | 50 | 52 | 66 | 71 | 79 | 81) {
                    if let Some(mm) = jv["mult_mul"].as_f64() { if mm != 0.0 && mm != 1.0 { j.mult_mul = mm; } }
                }
                if let Some(a0) = jv["aux0"].as_i64() { j.aux0 = a0 as i32; }
                if let Some(a1) = jv["aux1"].as_i64() { j.aux1 = a1 as i32; }
                if t == 22 {
                    if let Some(ts) = jv["target_suit"].as_u64() { if ts > 0 { j.target_suit = ts as u8; } }
                }
                if matches!(t, 63 | 65) {
                    if let Some(lh) = jv["last_hand"].as_u64() { if lh > 0 { j.last_hand = lh as u8; } }
                }
                gs.jokers.push(j);
            }
        }
    }
    scoring::auto_sort_jokers(data, &mut gs.jokers, gs.shop_refresh_count);
    let joker_live_order: Vec<usize> = gs.jokers.iter().map(|j| j.pending_rec as usize).collect();

    gs.consumables.clear();
    if let Some(arr) = v["consumables"].as_array() {
        for cv in arr {
            let itype = cv["item_type"].as_u64().unwrap_or(ITEM_TAROT as u64) as u8;
            let id = cv["id"].as_u64().unwrap_or(0) as u8;
            let trow = data.tarots.get(id as usize).and_then(|x| x.as_ref());
            let sub = cv["subtype"].as_u64().filter(|&x| x > 0).map(|x| x as u8).unwrap_or_else(|| trow.map(|t| t.tarot_type).unwrap_or(id));
            let quality = cv["quality"].as_u64().filter(|&x| x > 0).map(|x| x as u8).unwrap_or_else(|| trow.map(|t| t.quality).unwrap_or(1));
            let price = cv["price"].as_i64().filter(|&x| x > 0).map(|x| x as i32).unwrap_or_else(|| trow.map(|t| t.buy_price).unwrap_or(3));
            let sale = cv["sale"].as_i64().filter(|&x| x > 0).map(|x| x as i32).unwrap_or_else(|| trow.map(|t| t.sell_price).unwrap_or(1));
            let use_count = cv["use_count"].as_u64().filter(|&x| x > 0).map(|x| x as u8).unwrap_or_else(|| trow.and_then(|t| t.use_count).unwrap_or(1));
            gs.consumables.push(ConsumableSlot { item_type: itype, id, subtype: sub, quality, price, sale, use_count, param: 0 });
        }
    }

    gs.shop_items.clear();
    let mut shop_live_slots: Vec<usize> = Vec::new();
    if let Some(arr) = v["shop_items"].as_array() {
        for (live_slot, sv) in arr.iter().enumerate() {
            if sv["is_sold"].as_bool() == Some(true) { continue; }
            let itype = sv["item_type"].as_u64().unwrap_or(0) as u8;
            let id = sv["id"].as_u64().unwrap_or(0) as u8;
            if itype == 0 || id == 0 { continue; }
            let ed = sv["edition"].as_u64().unwrap_or(1).max(1) as u8;
            let is_et = sv["is_eternal"].as_bool().unwrap_or(false);
            let mut sub = sv["subtype"].as_u64().unwrap_or(0) as u8;
            let mut quality = sv["quality"].as_u64().unwrap_or(0) as u8;
            let mut price = sv["price"].as_i64().unwrap_or(0) as i32;
            let mut tht = sv["target_hand_type"].as_u64().unwrap_or(0) as u8;
            match itype {
                ITEM_JOKER => if let Some(jr) = data.jokers.get(id as usize).and_then(|x| x.as_ref()) {
                    if sub == 0 { sub = jr.joker_type; }
                    if quality == 0 { quality = jr.quality; }
                    if price <= 0 { price = jr.pick_buy_price(ed); }
                },
                ITEM_PLANET => if let Some(pr) = data.planets.get(id as usize).and_then(|x| x.as_ref()) {
                    if sub == 0 { sub = pr.planet_type; }
                    if quality == 0 { quality = pr.quality; }
                    if price <= 0 { price = pr.buy_price; }
                    if tht == 0 { tht = pr.target_hand_type.first().copied().unwrap_or(0); }
                },
                ITEM_TAROT => if let Some(tr) = data.tarots.get(id as usize).and_then(|x| x.as_ref()) {
                    if sub == 0 { sub = tr.tarot_type; }
                    if quality == 0 { quality = tr.quality; }
                    if price <= 0 { price = tr.buy_price; }
                },
                _ => {}
            }
            if quality == 0 { quality = 1; }
            if sub == 0 { sub = id; }
            shop_live_slots.push(live_slot);
            gs.shop_items.push(ShopOffer { item_type: itype, id, subtype: sub, quality, edition: ed, is_eternal: is_et, price, sale: 0, target_hand_type: tht, use_count: 1, param: 0 });
        }
    }

    if let Some(arr) = v["hand_levels"].as_array() {
        for hv in arr {
            let ht = hv["hand_type"].as_u64().unwrap_or(0) as usize;
            if ht < 14 {
                gs.hand_levels[ht] = hv["level"].as_i64().unwrap_or(1) as i32;
                gs.played_hand_counts[ht] = hv["played"].as_i64().unwrap_or(0) as i32;
            }
        }
    }
    if let Some(tp) = v["total_planets_used"].as_i64() {
        gs.used_planet_types = [0; 10];
        gs.used_planet_types[1] = tp as i32;
    } else {
        let approx: i32 = [4usize,5,6,7,8,9,10,11,12].iter().map(|&ht| (gs.hand_levels[ht] - 1).max(0)).sum();
        gs.used_planet_types = [0; 10];
        gs.used_planet_types[1] = approx;
    }

    gs.deck.clear();
    if let Some(arr) = v["deck"].as_array() {
        for dv in arr {
            let mut c = Card::new(dv["number"].as_u64().unwrap_or(0) as u8, dv["suit"].as_u64().unwrap_or(0) as u8);
            c.buff_type = dv["buff_type"].as_u64().unwrap_or(0) as u8;
            c.edition = dv["edition"].as_u64().unwrap_or(0) as u8;
            gs.deck.push(c);
        }
    }
    if gs.deck.is_empty() {
        if let Some(dl) = v["deck_len"].as_u64() { gs.deck.resize(dl as usize, Card::default()); }
    }
    gs.discard_pile.clear();
    if let Some(tc) = v["total_cards"].as_u64() {
        let known = gs.deck.len() + gs.hand.len();
        if (tc as usize) > known { gs.discard_pile.resize((tc as usize) - known, Card::default()); }
    }

    // Write mask
    let sc = sel_mask.count_ones() as usize;
    let mut mask = [0u8; ACTION_DIM];
    if gs.blind_state == BLIND_PLAYING {
        let n = gs.hand.len().min(MAX_HAND_SLOTS);
        if sc < 5 {
            let start = (last_sel + 1).max(0) as usize;
            for i in start..n { mask[ACT_PICK_START + i] = 1; }
        }
        if sc >= 1 && sc <= 5 && gs.hands_remaining > 0 { mask[ACT_PLAY] = 1; }
        if sc >= 1 && sc <= 5 && gs.discards_remaining > 0 { mask[ACT_DISCARD] = 1; }
        for ci in 0..gs.consumables.len().min(MAX_CONSUMABLE_SLOTS) {
            let item = &gs.consumables[ci];
            let (min_c, max_c) = GameState::tarot_sel_bounds(item);
            let ok_sel = if min_c == 0 { sc == 0 } else { sc >= min_c && sc <= max_c };
            if ok_sel && item.item_type == ITEM_TAROT { mask[ACT_USE_CONS_START + ci] = 1; }
            mask[ACT_SELL_CONS_START + ci] = 1;
        }
    } else if gs.blind_state == BLIND_SHOP {
        for ci in 0..gs.consumables.len().min(MAX_CONSUMABLE_SLOTS) {
            let item = &gs.consumables[ci];
            if item.item_type == ITEM_TAROT && item.subtype == 4 { mask[ACT_USE_CONS_START + ci] = 1; }
            mask[ACT_SELL_CONS_START + ci] = 1;
        }
        for si in 0..gs.shop_items.len().min(MAX_SHOP_SLOTS) {
            let ui_slot_ok = gs.shop_items[si].item_type != ITEM_JOKER || (gs.jokers.len() as i32) < gs.max_joker_slots;
            if ui_slot_ok && gs.can_buy_shop_item(si) { mask[ACT_BUY_START + si] = 1; }
        }
        if gs.current_money >= gs.refresh_cost { mask[ACT_REROLL] = 1; }
        mask[ACT_NEXT_ROUND] = 1;
    }
    for ji in 0..gs.jokers.len().min(MAX_JOKER_SLOTS) {
        if !gs.jokers[ji].is_eternal { mask[ACT_SELL_JOKER_START + ji] = 1; }
    }

    // Write float obs + ids
    let mut out = vec![0.0f32; FLOAT_OBS_DIM];
    let mut ids = vec![0i64; 17];
    let mut off = 0usize;

    for i in 0..gs.hand.len().min(MAX_HAND_SLOTS) {
        let c = &gs.hand[i];
        let base = off + i * CARD_FEAT_DIM;
        out[base] = 1.0;
        if !c.is_stone() {
            if c.number >= 1 && c.number <= 13 { out[base + c.number as usize] = 1.0; }
            if c.suit >= 1 && c.suit <= 4 && !c.is_wild() { out[base + 13 + c.suit as usize] = 1.0; }
        }
        if c.buff_type >= 1 && c.buff_type <= 8 { out[base + 17 + c.buff_type as usize] = 1.0; }
        if c.edition >= 2 && c.edition <= 5 { out[base + 24 + c.edition as usize] = 1.0; }
        if (sel_mask & (1u16 << i)) != 0 { out[base + 30] = 1.0; }
        if c.is_face() { out[base + 31] = 1.0; }
    }
    off += MAX_HAND_SLOTS * CARD_FEAT_DIM;

    for i in 0..gs.jokers.len().min(MAX_JOKER_SLOTS) {
        let j = &gs.jokers[i];
        ids[i] = j.joker_id as i64;
        let base = off + i * JOKER_FEAT_DIM;
        out[base] = 1.0;
        if j.edition >= 1 && j.edition <= 5 { out[base + j.edition as usize] = 1.0; }
        if j.is_eternal { out[base + 6] = 1.0; }
        out[base + 7] = (j.quality as f32) / 4.0;
        out[base + 8] = (j.sale_price as f32) / 10.0;
        out[base + 9] = ((j.chips / 100.0) as f32).clamp(-5.0, 20.0);
        out[base + 10] = ((j.mult / 50.0) as f32).clamp(-5.0, 20.0);
        out[base + 11] = (((j.mult_mul - 1.0) / 5.0) as f32).clamp(-1.0, 20.0);
        out[base + 12] = ((j.aux0 as f32) / 20.0).clamp(0.0, 20.0);
        out[base + 13] = if j.joker_type == 22 { (j.target_suit as f32) / 4.0 } else { (j.last_hand as f32) / 12.0 };
    }
    off += MAX_JOKER_SLOTS * JOKER_FEAT_DIM;

    for i in 0..gs.consumables.len().min(MAX_CONSUMABLE_SLOTS) {
        let c = &gs.consumables[i];
        ids[11 + i] = if c.item_type == ITEM_TAROT { 81 + c.id as i64 } else { 0 };
        let base = off + i * CONS_FEAT_DIM;
        let (min_c, max_c) = GameState::tarot_sel_bounds(c);
        let usable = if gs.blind_state == BLIND_PLAYING {
            if min_c == 0 { sc == 0 } else { sc >= min_c && sc <= max_c }
        } else {
            gs.blind_state == BLIND_SHOP && c.subtype == 4
        };
        out[base] = 1.0;
        out[base + 1] = (c.sale as f32) / 5.0;
        out[base + 2] = (min_c as f32) / 3.0;
        out[base + 3] = (max_c as f32) / 3.0;
        out[base + 4] = if usable { 1.0 } else { 0.0 };
        out[base + 5] = if c.subtype == 4 { 1.0 } else { 0.0 };
    }
    off += MAX_CONSUMABLE_SLOTS * CONS_FEAT_DIM;

    for i in 0..gs.shop_items.len().min(MAX_SHOP_SLOTS) {
        let o = &gs.shop_items[i];
        ids[13 + i] = shop_offer_vocab_id(o);
        let base = off + i * SHOP_FEAT_DIM;
        out[base] = 1.0;
        if o.item_type >= 1 && o.item_type <= 3 { out[base + o.item_type as usize] = 1.0; }
        if o.item_type == ITEM_JOKER && o.edition >= 1 && o.edition <= 5 { out[base + 3 + o.edition as usize] = 1.0; }
        if o.is_eternal { out[base + 9] = 1.0; }
        out[base + 10] = (o.price as f32) / 15.0;
        out[base + 11] = if gs.current_money >= o.price { 1.0 } else { 0.0 };
        let slot_ok = match o.item_type {
            ITEM_JOKER => {
                let nb = if o.edition == ED_NEG { data.gc.negative_slot } else { 0 };
                (gs.jokers.len() as i32) < (gs.max_joker_slots + nb)
            }
            ITEM_PLANET => true,
            ITEM_TAROT => (gs.consumables.len() as i32) < gs.max_consumable_slots,
            _ => false,
        };
        out[base + 12] = if slot_ok { 1.0 } else { 0.0 };
        out[base + 13] = (o.quality as f32) / 4.0;
    }
    off += MAX_SHOP_SLOTS * SHOP_FEAT_DIM;

    let g = &mut out[off..off + GLOB_DIM];
    g[0] = if gs.blind_state == BLIND_PLAYING { 1.0 } else { 0.0 };
    g[1] = if gs.blind_state == BLIND_SHOP { 1.0 } else { 0.0 };
    g[2] = (gs.current_round as f32) / 24.0;
    g[3] = ((gs.last_round - gs.current_round).max(0) as f32) / 24.0;
    g[4] = if gs.current_round > gs.last_round && gs.last_round > 0 { 1.0 } else { 0.0 };
    g[5] = ((gs.total_score.max(0) as f64).ln_1p() / 15.0) as f32;
    g[6] = ((gs.target_score.max(0) as f64).ln_1p() / 15.0) as f32;
    g[7] = if gs.target_score > 0 { (gs.total_score as f32 / gs.target_score as f32).min(2.0) } else { 0.0 };
    g[8] = ((gs.max_hand_score.max(0) as f64).ln_1p() / 25.0) as f32;
    g[9] = (gs.hands_remaining as f32) / 6.0;
    g[10] = (gs.discards_remaining as f32) / 6.0;
    g[11] = (gs.hand_limit as f32) / 13.0;
    g[12] = ((gs.current_money as f32) / 50.0).clamp(-1.0, 10.0);
    g[13] = if gs.player_id == 4 { 0.0 } else { 1.0 };
    g[14] = (gs.refresh_cost as f32) / 15.0;
    g[15] = (gs.shop_refresh_count as f32) / 10.0;
    g[16] = (gs.jokers.len() as f32) / 11.0;
    g[17] = (gs.max_joker_slots as f32) / 11.0;
    g[18] = (gs.consumables.len() as f32) / 2.0;
    g[19] = (gs.total_planets_used() as f32) / 20.0;
    g[20] = (sc as f32) / 5.0;
    g[21] = (gs.deck.len() as f32) / 52.0;
    g[22] = ((gs.deck.len() + gs.hand.len() + gs.played_cards.len() + gs.discard_pile.len()) as f32) / 52.0;
    if gs.player_id >= 1 && gs.player_id <= 6 { g[22 + gs.player_id as usize] = 1.0; }
    g[29] = (gs.last_round as f32) / 24.0;
    g[30] = (gs.hell_start as f32) / 24.0;
    g[31] = if gs.blue_notes { 1.0 } else { 0.0 };
    g[32] = gs.eternal_rate;
    g[33] = ((gs.next_target_preview().max(0) as f64).ln_1p() / 15.0) as f32;
    let active_hands = [4usize,5,6,7,8,9,10,11,12];
    for (i, &ht) in active_hands.iter().enumerate() {
        g[34 + i] = ((gs.hand_levels[ht] - 1) as f32) / 10.0;
        g[43 + i] = (gs.played_hand_counts[ht].min(50) as f32) / 20.0;
    }
    for c in &gs.deck {
        if !c.is_stone() {
            if c.number >= 1 && c.number <= 13 { g[51 + c.number as usize] += 0.125; }
            if c.suit >= 1 && c.suit <= 4 { g[64 + c.suit as usize] += 1.0 / 26.0; }
        }
        if c.buff_type >= 1 && c.buff_type <= 8 { g[68 + c.buff_type as usize] += 0.1; }
        if c.edition >= 2 && c.edition <= 5 { g[75 + c.edition as usize] += 0.2; }
    }
    g[81] = (last_sel + 1) as f32 / (MAX_HAND_SLOTS as f32);

    EncodedState { obs: out, ids, mask, card_live_order, joker_live_order, shop_live_slots }
}