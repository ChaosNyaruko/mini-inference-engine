use std::collections::HashMap;
#[allow(unused_imports)]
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

fn vec_add(x: &[f32], y: &[f32], out: &mut [f32]) {
    for (i, (a, b)) in x.iter().zip(y).enumerate() {
        out[i] = a + b;
    }
}

impl Tensor {
    fn cols(&self) -> usize {
        if self.shape.len() > 1 {
            self.shape[1] as usize
        } else {
            // a single list/row
            self.shape[0] as usize
        }
    }

    fn get_row(&self, i: usize) -> &[f32] {
        let cols = self.cols();
        let rows = if self.shape.len() > 1 {
            self.shape[0] as usize
        } else {
            1
        };
        if i >= rows {
            panic!("get_row lines overflow!")
        }
        return &self.values[i * cols..(i + 1) * cols];
    }
}

/// Reads every tensor in a safetensors file, with all of its numbers.
#[allow(dead_code)]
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

fn main() {
    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

    let args: Vec<String> = env::args().collect();
    match args[1].as_str() {
        "embed" => {
            let tensors = load_tensors(&args[2]);
            let wte = tensors.get("wte.weight").unwrap();
            let wpe = tensors.get("wpe.weight").unwrap();
            let ids = fs::read(&args[3]).unwrap();
            let ids: Vec<usize> = serde_json::from_slice(&ids).unwrap();
            let mut x: Vec<_> = vec![vec![0.0; wpe.cols()]; ids.len()];
            for (pos, id) in ids.iter().enumerate() {
                let embedded = &mut x[pos];
                let pos_row = wpe.get_row(pos);
                let token_row = wte.get_row(*id);
                vec_add(pos_row, token_row, embedded);
            }
            let x = serde_json::json!(x);
            println!("{}", x);
            // eprintln!("{:?}, {:?}, {:?}", ids, wte, wpe);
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
        unknown => {
            eprintln!("Unknown command {}", args[1]);
            process::exit(1);
        }
    }
}
