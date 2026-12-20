use std::collections::HashMap;
use std::env;
use std::fs;
use std::process;

/// One table of numbers from a safetensors file.
#[derive(Debug)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    values: Vec<f32>,
}

// a single head layer norm
fn layer_norm(row: &[f32], w: &[f32], b: &[f32], n_embd: usize) -> Vec<f32> {
    assert_eq!(row.len(), n_embd);
    assert_eq!(w.len(), n_embd);
    assert_eq!(b.len(), n_embd);
    let mut out = vec![0f32; n_embd];
    let mean = row.iter().sum::<f32>() / (row.len() as f32);
    let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / row.len() as f32;
    let ln_x: Vec<f32> = row
        .iter()
        .map(|v| (v - mean) / (var + 0.00001).sqrt())
        .collect();
    assert_eq!(ln_x.len(), n_embd);
    // linear(&ln_x, w, b, &mut out, 1, h_size, h_size);
    for ((o, lnx), scale) in out.iter_mut().zip(ln_x).zip(w) {
        *o = lnx * scale
    }
    vec_add_inplace(b, &mut out);
    out
}

// TODO: we might no need copy here
fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = values.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|x| x / sum).collect()
}

fn dot_product(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(&a, &b)| a * b).sum()
}

// x:  [1, n] W: [n, m]
// out [1, m]
fn vec_mul_mat(x: &[f32], w: &[f32], out: &mut [f32], m: usize) {
    assert_eq!(x.len(), w.len() / m);
    for (i, &x_i) in x.iter().enumerate() {
        let w_row = &w[i * m..(i + 1) * m];
        for (o, &w_j) in out.iter_mut().zip(w_row) {
            *o += x_i * w_j
        }
    }
}

// x:   [a, m] e.g. m = 768
// y:   [m, n]
fn mat_mul(x: &[f32], y: &[f32], out: &mut [f32], a: usize, m: usize, n: usize) {
    assert_eq!(x.len() / a, m);
    for i in 0..a {
        let x_i = &x[i * m..(i + 1) * m];
        let out_i = &mut out[i * n..(i + 1) * n];
        vec_mul_mat(x_i, y, out_i, n);
    }
}

fn _mat_scale(out: &mut [f32], scale: f32) {
    for x in out.iter_mut() {
        *x /= scale;
    }
}

// out = out + y
fn vec_add_inplace(y: &[f32], out: &mut [f32]) {
    assert_eq!(out.len(), y.len());
    for (o, b) in out.iter_mut().zip(y) {
        *o += b;
    }
}

// x: n * a
// w: a * m
// b: 1 * m
fn linear(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], n: usize, a: usize, m: usize) {
    assert_eq!(out.len(), m * n);
    mat_mul(x, w, out, n, a, m);
    for i in 0..n {
        vec_add_inplace(b, &mut out[i * m..(i + 1) * m]);
    }
}

fn gelu(row: &mut [f32]) {
    use std::f32::consts::E;
    use std::f32::consts::PI;
    for x in row {
        let y = (2.0 / PI).sqrt() * (*x + 0.044715 * (*x).powf(3.0));
        *x = 0.5 * *x * (1. + ((2. / (1. + E.powf(-2. * y))) - 1.));
    }
}

// out = x + y
fn vec_add(x: &[f32], y: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    assert_eq!(out.len(), y.len());
    for ((o, a), b) in out.iter_mut().zip(x).zip(y) {
        *o = a + b;
    }
}

impl Tensor {
    fn cols(&self) -> usize {
        *self.shape.last().unwrap() as usize
    }

    fn get_row(&self, i: usize) -> &[f32] {
        let cols = self.cols();
        let rows = self.values.len() / cols;
        if i >= rows {
            panic!("row {i} out of range: {rows} lines total!")
        }
        return &self.values[i * cols..(i + 1) * cols];
    }
}

/// Reads every tensor in a safetensors file, with all of its numbers.
fn load_tensors(path: &str) -> HashMap<String, Tensor> {
    let file = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(file[0..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&file[8..8 + header_len]).unwrap();
    let data = &file[8 + header_len..];

    let mut tensors = HashMap::new();
    for (name, info) in &header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"].as_str().unwrap().to_string();
        let shape: Vec<u64> = info["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|dim| dim.as_u64().unwrap())
            .collect();
        let offsets = info["data_offsets"].as_array().unwrap();
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        let values: Vec<f32> = data[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| {
                let bits = u32::from_le_bytes(*chunk);
                match dtype.as_str() {
                    "F32" => f32::from_bits(bits),
                    "I32" => bits as i32 as f32,
                    _ => {
                        eprintln!("unsupported dtype {dtype}");
                        process::exit(1);
                    }
                }
            })
            .collect();
        tensors.insert(
            name.clone(),
            Tensor {
                dtype,
                shape,
                values,
            },
        );
    }
    tensors
}

struct Config {
    n_embd: usize,
    n_head: usize,
    n_layer: usize,
}

struct Model {
    config: Config,
    tensors: HashMap<String, Tensor>,
}

impl Model {
    fn embed(&self, ids: &[usize]) -> (Vec<f32>, usize) {
        let wpe = tensor(&self.tensors, "wpe.weight");
        let wte = tensor(&self.tensors, "wte.weight");
        let n_embd = wpe.cols();
        let mut out = vec![0.0f32; ids.len() * n_embd];
        for (pos, (&id, row)) in ids.iter().zip(out.chunks_exact_mut(n_embd)).enumerate() {
            let pos_row = wpe.get_row(pos);
            let token_row = wte.get_row(id);
            vec_add(pos_row, token_row, row);
        }
        (out, n_embd)
    }

    fn block(&self, input: &[f32], idx: usize) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let n_head = self.config.n_head;
        let n = input.len() / n_embd;
        let c_atten_weight = weight(&self.tensors, &format!("h.{}.attn.c_attn.weight", idx));
        let c_atten_bias = weight(&self.tensors, &format!("h.{}.attn.c_attn.bias", idx));
        let c_proj_weight = weight(&self.tensors, &format!("h.{}.attn.c_proj.weight", idx));
        let c_proj_bias = weight(&self.tensors, &format!("h.{}.attn.c_proj.bias", idx));
        let ln1_w = weight(&self.tensors, &format!("h.{}.ln_{}.weight", idx, 1));
        let ln1_b = weight(&self.tensors, &format!("h.{}.ln_{}.bias", idx, 1));
        let lay_out = ln(&input, ln1_w, ln1_b, n_embd);
        assert_eq!(lay_out.len(), n * n_embd);
        let mut attn = calc_attention(
            &lay_out,
            c_atten_weight,
            c_atten_bias,
            c_proj_weight,
            c_proj_bias,
            n_embd,
            n_head,
        );
        // residual connection
        residual(&input, &mut attn, n_embd);

        //  the MLP part
        let input = attn;
        let ln2_w = weight(&self.tensors, &format!("h.{}.ln_{}.weight", idx, 2));
        let ln2_b = weight(&self.tensors, &format!("h.{}.ln_{}.bias", idx, 2));
        let mlp_c_fc_weight = weight(&self.tensors, &format!("h.{}.mlp.c_fc.weight", idx,));
        let mlp_c_fc_bias = weight(&self.tensors, &format!("h.{}.mlp.c_fc.bias", idx,));
        let mlp_c_proj_weight = weight(&self.tensors, &format!("h.{}.mlp.c_proj.weight", idx,));
        let mlp_c_proj_bias = weight(&self.tensors, &format!("h.{}.mlp.c_proj.bias", idx,));
        let lay_out = ln(&input, ln2_w, ln2_b, n_embd);
        let mut mlp_out = mlp(
            &lay_out,
            mlp_c_fc_weight,
            mlp_c_fc_bias,
            mlp_c_proj_weight,
            mlp_c_proj_bias,
            n_embd,
        );
        residual(&input, &mut mlp_out, n_embd);
        mlp_out
    }

    fn blocks(&self, input: &[f32]) -> Vec<f32> {
        let n_layer = self.config.n_layer;
        let mut inner = input.to_vec();
        for idx in 0..n_layer {
            // TODO: more rust-ish?
            inner = self.block(&inner, idx);
        }
        inner
    }

    fn logits(&self, input: &[f32]) -> Vec<f32> {
        let ln_w = weight(&self.tensors, "ln_f.weight");
        let ln_b = weight(&self.tensors, "ln_f.bias");
        let last_row = &input.chunks(self.config.n_embd).last().unwrap();
        let l = layer_norm(last_row, ln_w, ln_b, self.config.n_embd);

        let wte = weight(&self.tensors, "wte.weight"); // ~ 50000 * n_embd
        let tokens = wte.chunks(self.config.n_embd);
        tokens.map(|t| dot_product(&l, t)).collect()
    }
}

fn main() {
    // You can use print statements as follows for debugging, they'll be visible when running tests.
    // eprintln!("Logs from your program will appear here!");

    let args: Vec<String> = env::args().collect();
    match args[1].as_str() {
        "logits" => {
            let tensors = load_tensors(&args[2]);
            let config = fs::read(&args[3]).unwrap();
            let config: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&config).unwrap();
            let n_embd = config.get("n_embd").unwrap().as_u64().unwrap() as usize;
            let n_head = config.get("n_head").unwrap().as_u64().unwrap() as usize;
            let n_layer = config.get("n_layer").unwrap().as_u64().unwrap() as usize;
            let config = Config {
                n_embd,
                n_head,
                n_layer,
            };
            let ids = fs::read(&args[4]).unwrap();
            let ids: Vec<usize> = serde_json::from_slice(&ids).unwrap();
            let model = Model { tensors, config };
            let (input, x) = model.embed(&ids);
            assert_eq!(x, model.config.n_embd);
            let blocks_out = model.blocks(&input);
            assert_eq!(blocks_out.len(), ids.len() * model.config.n_embd);
            let logits_out = model.logits(&blocks_out);
            let res = serde_json::json!(logits_out);
            println!("{}", res);
        }
        "block" => {
            let tensors = load_tensors(&args[2]);
            let config = fs::read(&args[3]).unwrap();
            let config: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&config).unwrap();
            let idx: usize = args[4].parse().unwrap();
            let input = fs::read(&args[5]).unwrap();
            let input: Vec<Vec<f32>> = serde_json::from_slice(&input).unwrap();
            let n_embd = config.get("n_embd").unwrap().as_u64().unwrap() as usize;
            let n_head = config.get("n_head").unwrap().as_u64().unwrap() as usize;
            assert_eq!(input[0].len(), n_embd);
            let input: Vec<f32> = input.into_iter().flatten().collect();
            let model = Model {
                tensors,
                config: Config {
                    n_embd,
                    n_head,
                    n_layer: 1,
                },
            };
            let mlp_out = model.block(&input, idx);
            let res: Vec<&[f32]> = mlp_out.chunks(n_embd).collect();
            let res = serde_json::json!(res);
            println!("{}", res);
        }
        "attn" => {
            let tensors = load_tensors(&args[2]);
            let config = fs::read(&args[3]).unwrap();
            let config: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&config).unwrap();

            let idx: usize = args[4].parse().unwrap();
            let input = fs::read(&args[5]).unwrap();
            let input: Vec<Vec<f32>> = serde_json::from_slice(&input).unwrap();
            let n_embd = config.get("n_embd").unwrap().as_u64().unwrap() as usize;
            let n_head = config.get("n_head").unwrap().as_u64().unwrap() as usize;
            assert_eq!(input[0].len(), n_embd);
            let input: Vec<f32> = input.into_iter().flatten().collect();
            let c_atten_weight = weight(&tensors, &format!("h.{}.attn.c_attn.weight", idx));
            let c_atten_bias = weight(&tensors, &format!("h.{}.attn.c_attn.bias", idx));
            let c_proj_weight = weight(&tensors, &format!("h.{}.attn.c_proj.weight", idx));
            let c_proj_bias = weight(&tensors, &format!("h.{}.attn.c_proj.bias", idx));
            let attn = calc_attention(
                &input,
                c_atten_weight,
                c_atten_bias,
                c_proj_weight,
                c_proj_bias,
                n_embd,
                n_head,
            );
            let res: Vec<&[f32]> = attn.chunks(n_embd).collect();
            let res = serde_json::json!(res);
            println!("{}", res);
        }
        "embed" => {
            let tensors = load_tensors(&args[2]);
            let ids = fs::read(&args[3]).unwrap();
            let ids: Vec<usize> = serde_json::from_slice(&ids).unwrap();

            let model = Model {
                tensors,
                config: Config {
                    n_embd: 0,
                    n_head: 0,
                    n_layer: 0,
                },
            };
            let (out, n_embd) = model.embed(&ids);
            let rows: Vec<&[f32]> = out.chunks(n_embd).collect();
            let x_json = serde_json::json!(rows);
            println!("{}", x_json);
        }
        "inspect" => {
            let tensors = load_tensors(&args[2]);
            let mut names: Vec<&String> = tensors.keys().collect();
            names.sort();
            let summaries: Vec<serde_json::Value> = names
                .iter()
                .map(|name| {
                    let tensor = &tensors[*name];
                    let first = &tensor.values[..tensor.values.len().min(4)];
                    serde_json::json!({
                        "name": name,
                        "dtype": tensor.dtype,
                        "shape": tensor.shape,
                        "first": first,
                    })
                })
                .collect();
            println!("{}", serde_json::to_string(&summaries).unwrap());
        }
        _unknown => {
            eprintln!("Unknown command {}", args[1]);
            process::exit(1);
        }
    }
}

fn residual(input: &[f32], out: &mut [f32], n_embd: usize) {
    for (i, row) in input.chunks_exact(n_embd).enumerate() {
        vec_add_inplace(row, &mut out[i * n_embd..(i + 1) * n_embd]);
    }
}

fn ln(input: &[f32], ln_w: &[f32], ln_b: &[f32], n_embd: usize) -> Vec<f32> {
    let mut lay_out = Vec::with_capacity(input.len());
    for (i, x) in input.chunks_exact(n_embd).enumerate() {
        assert_eq!(lay_out.len(), i * n_embd, "line: {i}");
        lay_out.extend(layer_norm(&x, ln_w, ln_b, n_embd));
    }
    lay_out
}

fn mlp(
    input: &[f32],         //  n x n_embd
    c_fc_weight: &[f32],   //  n_embd x 4*n_embd
    c_fc_bias: &[f32],     //  1      x 4*n_embd
    c_proj_weight: &[f32], //  4*n_embd x n_embd
    c_proj_bias: &[f32],   //  1 x n_embed
    n_embd: usize,
) -> Vec<f32> {
    let n = input.len() / n_embd;
    let mut out = vec![0.0f32; n * n_embd];
    let mut inner = vec![0.0f32; n * 4 * n_embd];
    linear(
        input,
        c_fc_weight,
        c_fc_bias,
        &mut inner,
        n,
        n_embd,
        4 * n_embd,
    );
    gelu(&mut inner);
    linear(
        &inner,
        c_proj_weight,
        c_proj_bias,
        &mut out,
        n,
        4 * n_embd,
        n_embd,
    );
    out
}

fn calc_attention(
    embeddings: &[f32],     //  n x n_embd
    c_atten_weight: &[f32], //  n_embd x 3*n_embd
    c_atten_bias: &[f32],   //  1      x 3*n_embd
    c_proj_weight: &[f32],  //  n_embd x n_embd
    c_proj_bias: &[f32],    //  1 x embed
    n_embd: usize,
    n_head: usize,
) -> Vec<f32> {
    let n = embeddings.len() / n_embd;
    let mut attn = vec![0.0f32; n * n_embd]; // rows x n_embd
    let mut qkv = vec![0.0f32; n * 3 * n_embd];
    linear(
        embeddings,
        c_atten_weight,
        c_atten_bias,
        &mut qkv,
        n,
        n_embd,
        n_embd * 3,
    );
    let get_row = |i| &qkv[i * (3 * n_embd)..(i + 1) * (3 * n_embd)];
    let head_size = n_embd / n_head;
    for i in 0..n {
        let mut out_i = vec![0.0f32; n_embd]; // after V before c_proj
        for h in 0..n_head {
            let out_i_h = &mut out_i[h * head_size..(h + 1) * head_size];
            let row = get_row(i);
            let q_i_h = &row[h * head_size..(h + 1) * head_size];
            let mut scores = Vec::with_capacity(i + 1);
            // causal attention
            for j in 0..=i {
                let k_j_h = &get_row(j)[(n_embd + h * head_size)..(n_embd + (h + 1) * head_size)];
                scores.push(dot_product(q_i_h, k_j_h) / ((head_size as f32).sqrt()));
            }
            let weights = softmax(&scores);
            for (j, &w) in weights.iter().enumerate() {
                let v_j_h =
                    &get_row(j)[(2 * n_embd + h * head_size)..(2 * n_embd + (h + 1) * head_size)];
                for (o, &v) in out_i_h.iter_mut().zip(v_j_h) {
                    *o += w * v;
                }
            }
        }
        // col(v) x n_embd
        let attn_i = &mut attn[i * n_embd..(i + 1) * n_embd];
        linear(
            &out_i,
            c_proj_weight,
            c_proj_bias,
            attn_i,
            1,
            n_embd,
            n_embd,
        );
    }
    attn
}

fn weight<'a>(tensors: &'a HashMap<String, Tensor>, name: &str) -> &'a [f32] {
    &tensor(tensors, name).values
}

fn tensor<'a>(tensors: &'a HashMap<String, Tensor>, name: &str) -> &'a Tensor {
    tensors
        .get(name)
        .unwrap_or_else(|| panic!("missing tensor {name}"))
}
