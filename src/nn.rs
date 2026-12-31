const WEIGHTS_BYTES: &[u8] = include_bytes!("../s2_best.bin");

struct Cursor<'a> {
    data: &'a [u8],
    off: usize,
}
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let b = [self.data[self.off], self.data[self.off + 1], self.data[self.off + 2], self.data[self.off + 3]];
            v.push(f32::from_le_bytes(b));
            self.off += 4;
        }
        v
    }
}

struct Linear {
    out_dim: usize,
    in_dim: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}
impl Linear {
    fn load(c: &mut Cursor, out_dim: usize, in_dim: usize) -> Self {
        let w = c.take(out_dim * in_dim);
        let b = c.take(out_dim);
        Self { out_dim, in_dim, w, b }
    }
    #[inline]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = self.b[o];
            for i in 0..self.in_dim {
                sum += row[i] * x[i];
            }
            out[o] = sum;
        }
    }
}

struct LayerNorm {
    dim: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}
impl LayerNorm {
    fn load(c: &mut Cursor, dim: usize) -> Self {
        let w = c.take(dim);
        let b = c.take(dim);
        Self { dim, w, b }
    }
    #[inline]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        let inv = 1.0 / (self.dim as f32);
        let mut mean = 0.0f32;
        for &v in x { mean += v; }
        mean *= inv;
        let mut var = 0.0f32;
        for &v in x { let d = v - mean; var += d * d; }
        let rstd = 1.0 / (var * inv + 1e-5).sqrt();
        for i in 0..self.dim {
            out[i] = (x[i] - mean) * rstd * self.w[i] + self.b[i];
        }
    }
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-ax * ax).exp();
    sign * y
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

struct EncoderLayer {
    d_model: usize,
    nhead: usize,
    ff: usize,
    in_proj: Linear,
    out_proj: Linear,
    linear1: Linear,
    linear2: Linear,
    norm1: LayerNorm,
    norm2: LayerNorm,
}
impl EncoderLayer {
    fn load(c: &mut Cursor, d_model: usize, nhead: usize, ff: usize) -> Self {
        let in_proj = Linear::load(c, d_model * 3, d_model);
        let out_proj = Linear::load(c, d_model, d_model);
        let linear1 = Linear::load(c, ff, d_model);
        let linear2 = Linear::load(c, d_model, ff);
        let norm1 = LayerNorm::load(c, d_model);
        let norm2 = LayerNorm::load(c, d_model);
        Self { d_model, nhead, ff, in_proj, out_proj, linear1, linear2, norm1, norm2 }
    }

    fn forward(&self, x: &mut [f32], seq_len: usize, pad_mask: &[bool]) {
        let d = self.d_model;
        let hd = d / self.nhead;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Pre-norm + Self-Attention
        let mut xn = vec![0.0f32; seq_len * d];
        let mut qkv = vec![0.0f32; seq_len * d * 3];
        for t in 0..seq_len {
            self.norm1.forward(&x[t * d..(t + 1) * d], &mut xn[t * d..(t + 1) * d]);
            self.in_proj.forward(&xn[t * d..(t + 1) * d], &mut qkv[t * d * 3..(t + 1) * d * 3]);
        }

        let mut attn_concat = vec![0.0f32; seq_len * d];
        let mut scores = vec![0.0f32; seq_len];
        for h in 0..self.nhead {
            let ho = h * hd;
            for i in 0..seq_len {
                let qi = &qkv[i * d * 3 + ho..i * d * 3 + ho + hd];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..seq_len {
                    if pad_mask[j] {
                        scores[j] = f32::NEG_INFINITY;
                    } else {
                        let kj = &qkv[j * d * 3 + d + ho..j * d * 3 + d + ho + hd];
                        let mut dot = 0.0f32;
                        for k in 0..hd { dot += qi[k] * kj[k]; }
                        let s = dot * scale;
                        scores[j] = s;
                        if s > mx { mx = s; }
                    }
                }
                let mut sum_e = 0.0f32;
                for j in 0..seq_len {
                    if scores[j].is_finite() {
                        let e = (scores[j] - mx).exp();
                        scores[j] = e;
                        sum_e += e;
                    } else {
                        scores[j] = 0.0;
                    }
                }
                let inv_s = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                let oi = &mut attn_concat[i * d + ho..i * d + ho + hd];
                for j in 0..seq_len {
                    let w = scores[j] * inv_s;
                    if w > 0.0 {
                        let vj = &qkv[j * d * 3 + 2 * d + ho..j * d * 3 + 2 * d + ho + hd];
                        for k in 0..hd { oi[k] += w * vj[k]; }
                    }
                }
            }
        }
        let mut proj = vec![0.0f32; d];
        for t in 0..seq_len {
            self.out_proj.forward(&attn_concat[t * d..(t + 1) * d], &mut proj);
            for k in 0..d { x[t * d + k] += proj[k]; }
        }

        // 2. Pre-norm + Feed-forward
        let mut x2 = vec![0.0f32; d];
        let mut ff_buf = vec![0.0f32; self.ff];
        let mut ff_out = vec![0.0f32; d];
        for t in 0..seq_len {
            self.norm2.forward(&x[t * d..(t + 1) * d], &mut x2);
            self.linear1.forward(&x2, &mut ff_buf);
            for v in &mut ff_buf { *v = gelu_exact(*v); }
            self.linear2.forward(&ff_buf, &mut ff_out);
            for k in 0..d { x[t * d + k] += ff_out[k]; }
        }
    }
}

pub struct SilverNet {
    card_cls: Vec<f32>,
    joker_cls: Vec<f32>,
    id_emb: Vec<f32>,
    card_in_l: Linear,
    card_in_n: LayerNorm,
    card_enc0: EncoderLayer,
    card_enc1: EncoderLayer,
    joker_in_l: Linear,
    joker_in_n: LayerNorm,
    joker_enc0: EncoderLayer,
    cons_in_l: Linear,
    cons_in_n: LayerNorm,
    shop_in_l: Linear,
    shop_in_n: LayerNorm,
    trunk0_l: Linear,
    trunk0_n: LayerNorm,
    trunk1_l: Linear,
    trunk1_n: LayerNorm,
    pick_head: Linear,
    use_cons_head: Linear,
    sell_cons_head: Linear,
    buy_head: Linear,
    sell_joker_head: Linear,
    cmd_head: Linear,
    val0: Linear,
    val2: Linear,
}

impl SilverNet {
    pub fn load_embedded() -> Self {
        let mut c = Cursor { data: WEIGHTS_BYTES, off: 0 };
        let s = Self {
            card_cls: c.take(128),
            joker_cls: c.take(96),
            id_emb: c.take(100 * 32),
            card_in_l: Linear::load(&mut c, 128, 32),
            card_in_n: LayerNorm::load(&mut c, 128),
            card_enc0: EncoderLayer::load(&mut c, 128, 4, 256),
            card_enc1: EncoderLayer::load(&mut c, 128, 4, 256),
            joker_in_l: Linear::load(&mut c, 96, 46),
            joker_in_n: LayerNorm::load(&mut c, 96),
            joker_enc0: EncoderLayer::load(&mut c, 96, 4, 192),
            cons_in_l: Linear::load(&mut c, 64, 38),
            cons_in_n: LayerNorm::load(&mut c, 64),
            shop_in_l: Linear::load(&mut c, 96, 46),
            shop_in_n: LayerNorm::load(&mut c, 96),
            trunk0_l: Linear::load(&mut c, 256, 466),
            trunk0_n: LayerNorm::load(&mut c, 256),
            trunk1_l: Linear::load(&mut c, 256, 256),
            trunk1_n: LayerNorm::load(&mut c, 256),
            pick_head: Linear::load(&mut c, 1, 384),
            use_cons_head: Linear::load(&mut c, 1, 320),
            sell_cons_head: Linear::load(&mut c, 1, 320),
            buy_head: Linear::load(&mut c, 1, 352),
            sell_joker_head: Linear::load(&mut c, 1, 352),
            cmd_head: Linear::load(&mut c, 4, 256),
            val0: Linear::load(&mut c, 128, 256),
            val2: Linear::load(&mut c, 1, 128),
        };
        assert_eq!(c.off, WEIGHTS_BYTES.len(), "weight cursor mismatch");
        s
    }

    #[inline]
    fn emb(&self, id: i64) -> &[f32] {
        let idx = if id >= 0 && (id as usize) < 100 { id as usize } else { 0 };
        &self.id_emb[idx * 32..(idx + 1) * 32]
    }

    pub fn forward(&self, obs: &[f32], ids: &[i64]) -> ([f32; 36], f32) {
        let o_card = 0usize;
        let o_joker = o_card + 13 * 32;
        let o_cons = o_joker + 11 * 14;
        let o_shop = o_cons + 2 * 6;
        let o_glob = o_shop + 4 * 14;

        // 1. Cards (CLS + 13)
        let mut c_seq = vec![0.0f32; 14 * 128];
        c_seq[0..128].copy_from_slice(&self.card_cls);
        let mut c_pad = [false; 14];
        let mut tmp128 = [0.0f32; 128];
        for i in 0..13 {
            let feat = &obs[o_card + i * 32..o_card + (i + 1) * 32];
            c_pad[1 + i] = feat[0] < 0.5;
            self.card_in_l.forward(feat, &mut tmp128);
            self.card_in_n.forward(&tmp128, &mut c_seq[(1 + i) * 128..(2 + i) * 128]);
            for v in &mut c_seq[(1 + i) * 128..(2 + i) * 128] { *v = gelu_exact(*v); }
        }
        self.card_enc0.forward(&mut c_seq, 14, &c_pad);
        self.card_enc1.forward(&mut c_seq, 14, &c_pad);

        // 2. Jokers (CLS + 11)
        let mut j_seq = vec![0.0f32; 12 * 96];
        j_seq[0..96].copy_from_slice(&self.joker_cls);
        let mut j_pad = [false; 12];
        let mut jin = [0.0f32; 46];
        let mut tmp96 = [0.0f32; 96];
        for i in 0..11 {
            let feat = &obs[o_joker + i * 14..o_joker + (i + 1) * 14];
            j_pad[1 + i] = feat[0] < 0.5;
            jin[0..14].copy_from_slice(feat);
            jin[14..46].copy_from_slice(self.emb(ids[i]));
            self.joker_in_l.forward(&jin, &mut tmp96);
            self.joker_in_n.forward(&tmp96, &mut j_seq[(1 + i) * 96..(2 + i) * 96]);
            for v in &mut j_seq[(1 + i) * 96..(2 + i) * 96] { *v = gelu_exact(*v); }
        }
        self.joker_enc0.forward(&mut j_seq, 12, &j_pad);

        // 3. Consumables (2, masked mean pool)
        let mut co_tok = [[0.0f32; 64]; 2];
        let mut co_pool = [0.0f32; 64];
        let mut co_cnt = 0.0f32;
        let mut coin = [0.0f32; 38];
        let mut tmp64 = [0.0f32; 64];
        for i in 0..2 {
            let feat = &obs[o_cons + i * 6..o_cons + (i + 1) * 6];
            coin[0..6].copy_from_slice(feat);
            coin[6..38].copy_from_slice(self.emb(ids[11 + i]));
            self.cons_in_l.forward(&coin, &mut tmp64);
            self.cons_in_n.forward(&tmp64, &mut co_tok[i]);
            for v in &mut co_tok[i] { *v = gelu_exact(*v); }
            if feat[0] > 0.5 {
                co_cnt += 1.0;
                for k in 0..64 { co_pool[k] += co_tok[i][k]; }
            }
        }
        if co_cnt > 1.0 {
            let inv = 1.0 / co_cnt;
            for v in &mut co_pool { *v *= inv; }
        }

        // 4. Shop (4, masked mean pool)
        let mut s_tok = [[0.0f32; 96]; 4];
        let mut s_pool = [0.0f32; 96];
        let mut s_cnt = 0.0f32;
        let mut sin = [0.0f32; 46];
        for i in 0..4 {
            let feat = &obs[o_shop + i * 14..o_shop + (i + 1) * 14];
            sin[0..14].copy_from_slice(feat);
            sin[14..46].copy_from_slice(self.emb(ids[13 + i]));
            self.shop_in_l.forward(&sin, &mut tmp96);
            self.shop_in_n.forward(&tmp96, &mut s_tok[i]);
            for v in &mut s_tok[i] { *v = gelu_exact(*v); }
            if feat[0] > 0.5 {
                s_cnt += 1.0;
                for k in 0..96 { s_pool[k] += s_tok[i][k]; }
            }
        }
        if s_cnt > 1.0 {
            let inv = 1.0 / s_cnt;
            for v in &mut s_pool { *v *= inv; }
        }

        // 5. Trunk
        let mut tin = [0.0f32; 466];
        tin[0..128].copy_from_slice(&c_seq[0..128]);
        tin[128..224].copy_from_slice(&j_seq[0..96]);
        tin[224..288].copy_from_slice(&co_pool);
        tin[288..384].copy_from_slice(&s_pool);
        tin[384..466].copy_from_slice(&obs[o_glob..o_glob + 82]);

        let mut h0 = [0.0f32; 256];
        let mut h1 = [0.0f32; 256];
        self.trunk0_l.forward(&tin, &mut h0);
        self.trunk0_n.forward(&h0, &mut h1);
        for v in &mut h1 { *v = gelu_exact(*v); }
        self.trunk1_l.forward(&h1, &mut h0);
        self.trunk1_n.forward(&h0, &mut h1);
        for v in &mut h1 { *v = gelu_exact(*v); }

        // 6. Pointer & command heads -> 36 logits + value
        let mut logits = [0.0f32; 36];
        let mut buf384 = [0.0f32; 384];
        let mut out1 = [0.0f32; 1];
        for i in 0..13 {
            buf384[0..128].copy_from_slice(&c_seq[(1 + i) * 128..(2 + i) * 128]);
            buf384[128..384].copy_from_slice(&h1);
            self.pick_head.forward(&buf384, &mut out1);
            logits[i] = out1[0];
        }
        let mut cmd = [0.0f32; 4];
        self.cmd_head.forward(&h1, &mut cmd);
        logits[13] = cmd[0];
        logits[14] = cmd[1];
        logits[23] = cmd[2];
        logits[24] = cmd[3];

        let mut buf320 = [0.0f32; 320];
        for i in 0..2 {
            buf320[0..64].copy_from_slice(&co_tok[i]);
            buf320[64..320].copy_from_slice(&h1);
            self.use_cons_head.forward(&buf320, &mut out1);
            logits[15 + i] = out1[0];
            self.sell_cons_head.forward(&buf320, &mut out1);
            logits[17 + i] = out1[0];
        }

        let mut buf352 = [0.0f32; 352];
        for i in 0..4 {
            buf352[0..96].copy_from_slice(&s_tok[i]);
            buf352[96..352].copy_from_slice(&h1);
            self.buy_head.forward(&buf352, &mut out1);
            logits[19 + i] = out1[0];
        }
        for i in 0..11 {
            buf352[0..96].copy_from_slice(&j_seq[(1 + i) * 96..(2 + i) * 96]);
            buf352[96..352].copy_from_slice(&h1);
            self.sell_joker_head.forward(&buf352, &mut out1);
            logits[25 + i] = out1[0];
        }

        let mut vbuf = [0.0f32; 128];
        self.val0.forward(&h1, &mut vbuf);
        for v in &mut vbuf { *v = gelu_exact(*v); }
        self.val2.forward(&vbuf, &mut out1);

        (logits, out1[0])
    }
}