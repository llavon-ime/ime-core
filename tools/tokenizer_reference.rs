//! Runs the training repository's copied source; compiled only by the audit tool.
#![allow(dead_code)]
mod model;
mod sample_reference;
mod segment;

use model::{Encoder, Model, TokenKind};
use sample_reference::{Stats, Unit, Vocab, context_start};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::Path;

fn encode_case(encoder: &Encoder, cases: &mut Vec<Value>, seen: &mut HashSet<String>, text: String) {
    if !seen.insert(text.clone()) { return; }
    let ids = encoder.encode(&text);
    cases.push(json!({"text":text, "decoded":encoder.decode(&ids).unwrap(), "ids":ids}));
}

fn decode_case(encoder: &Encoder, cases: &mut Vec<Value>, ids: Vec<u32>) {
    cases.push(json!({"decoded":encoder.decode(&ids).ok(), "ids":ids}));
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    anyhow::ensure!(args.len() == 3, "usage: tokenizer-reference MODEL OUTPUT");
    let encoder = Encoder::new(Model::load(Path::new(&args[1]))?)?;
    let mut cases = Vec::new();
    let mut seen = HashSet::new();
    let bytes = encoder.model().token_bytes();
    for (token, raw) in encoder.model().tokens.iter().zip(&bytes) {
        if token.kind == TokenKind::Character {
            encode_case(&encoder, &mut cases, &mut seen, token.text.clone());
        } else if token.kind == TokenKind::Merge {
            if let Ok(text) = std::str::from_utf8(raw) {
                encode_case(&encoder, &mut cases, &mut seen, text.to_owned());
                encode_case(&encoder, &mut cases, &mut seen, format!("a{text}b"));
                encode_case(&encoder, &mut cases, &mut seen, format!("{text}{text}"));
            }
        }
    }
    let alphabet = ['中', '文', 'a', 'B', 'é', '\u{301}', '1', ' ', '\n', '-', '+', '_',
        '안', '😂', '\u{200d}', '\u{fe0f}', 'Я', '，', '\u{200b}', '🏻', '🇹', '🇼',
        '\u{20e3}', '𠮷', '𐐀', 'あ', 'ㄇ', 'Ω', 'א', 'ع', 'क', 'ก', 'Ա'];
    let mut random = 20261201u64;
    for sample in 0..4096 {
        let mut text = String::new();
        for _ in 0..sample % 96 + 1 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            text.push(alphabet[((random >> 32) as usize) % alphabet.len()]);
        }
        encode_case(&encoder, &mut cases, &mut seen, text);
    }
    for count in [0, 1, 255, 256, 257, 511, 512, 513] {
        for text in ["a".repeat(count), "ab".repeat(count), "é".repeat(count), "😂".repeat(count)] {
            encode_case(&encoder, &mut cases, &mut seen, text);
        }
    }

    let mut decode_cases = Vec::new();
    decode_case(&encoder, &mut decode_cases, vec![]);
    for id in 0..=encoder.model().tokens.len() as u32 {
        decode_case(&encoder, &mut decode_cases, vec![id]);
    }
    for left in 0..=255u8 {
        for right in 0..=255u8 {
            decode_case(&encoder, &mut decode_cases, vec![encoder.byte_token(left), encoder.byte_token(right)]);
        }
    }
    let edges = [0, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xff];
    for first in [0xe0, 0xed, 0xef, 0xf0, 0xf4] {
        for second in edges {
            for third in edges {
                decode_case(&encoder, &mut decode_cases,
                    [first, second, third].map(|b| encoder.byte_token(b)).to_vec());
                if first >= 0xf0 {
                    for fourth in edges {
                        decode_case(&encoder, &mut decode_cases,
                            [first, second, third, fourth].map(|b| encoder.byte_token(b)).to_vec());
                    }
                }
            }
        }
    }

    let vocab = Vocab::new(&encoder, &HashSet::new())?;
    let mut prompt_cases = Vec::new();
    let mut contexts: Vec<_> = [0, 1, 1023, 1024, 1025, 1300].into_iter().map(|length| {
        if length == 0 { String::new() }
        else { format!("{}，{}", "前".repeat(length / 2), "文".repeat(length - length / 2 - 1)) }
    }).collect();
    contexts.extend([
        "前".repeat(1100), format!("{}，{}", "前".repeat(75), "文".repeat(1024)),
        format!("{}，", "前".repeat(1024)), "𠮷".repeat(1100), "OpenAI".repeat(200),
    ]);
    for literal in ["iphone", "iphXone", "iphne", "IPHONE", "4.9%", "café", "😮‍💨", "", "ab"] {
        for context in &contexts {
            for boundary in 0..4 {
                let mut span = Vec::new();
                let mut picked = Vec::new();
                let literal_part = |text: &str, span: &mut Vec<Unit>, picked: &mut Vec<bool>| {
                    span.extend(text.chars().map(|c| Unit { c, syllable: None }));
                    picked.extend(text.chars().map(|_| false));
                };
                literal_part(literal, &mut span, &mut picked);
                span.push(Unit { c: '你', syllable: encoder.token_for_syllable("ㄋㄧˇ") });
                picked.push(false);
                literal_part(literal, &mut span, &mut picked);
                span.push(Unit { c: '好', syllable: encoder.token_for_syllable("ㄏㄠˇ") });
                picked.push(true);
                span.push(Unit { c: '你', syllable: encoder.token_for_syllable("ㄋㄧˇ") });
                picked.push(false);
                literal_part("。", &mut span, &mut picked);
                let context_units: Vec<_> = context.chars().map(|c| Unit { c, syllable: None }).collect();
                let cut = context_start(&context_units, context_units.len(), 1024);
                let full = vocab.sample(&context_units[cut..], &span, &picked, boundary, &mut Stats::default());
                let answer: String = span.iter().map(|u| u.c).collect();
                let mut answer_ids = encoder.encode(&answer);
                answer_ids.push(vocab.eos);
                let ids = full[..full.len() - answer_ids.len()].to_vec();
                let padding: Vec<_> = span.iter().zip(&picked).map(|(u, hand)| {
                    if !hand && vocab.maps_to_syllable(u) {
                        json!({"reading":encoder.model().tokens[u.syllable.unwrap() as usize].text})
                    } else { json!({"literal":u.c.to_string()}) }
                }).collect();
                prompt_cases.push(json!({"context":context,"padding":padding,"boundary":boundary,
                    "ids":ids,"answer":answer,"answer_ids":answer_ids}));
            }
        }
    }
    eprintln!("reference: {} encode cases, {} decode cases, {} training samples",
        cases.len(), decode_cases.len(), prompt_cases.len());
    let output = json!({"generator":"current training source: Encoder + Vocab::sample + context_start",
        "cases":cases,"decode_cases":decode_cases,"prompt_cases":prompt_cases});
    serde_json::to_writer(std::io::BufWriter::new(std::fs::File::create(&args[2])?), &output)?;
    Ok(())
}
