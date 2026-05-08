// ============================================================
//  rpow2.com CLI Miner — Rust Edition (Speed Optimized)
//  Target: ratusan MH/s via SHA-NI + zero-alloc inner loop
//
//  Setup:
//    cargo build --release
//    ./target/release/rpow2-miner
//
//  .env:
//    RPOW_SESSION=<session cookie>
//    WALLET=<wallet address>
//    PROCESSES=<thread count, default = logical CPU count>
//    CONTINUOUS=true
// ============================================================

use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dotenvy::dotenv;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// ─────────────────────────── Config ────────────────────────────

struct Config {
    session:       String,
    wallet:        String,
    num_threads:   usize,
    continuous:    bool,
    api_base:      String,
}

impl Config {
    fn from_env() -> Self {
        dotenv().ok();
        let num_cpu = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Config {
            session:     std::env::var("RPOW_SESSION").unwrap_or_default(),
            wallet:      std::env::var("WALLET").unwrap_or_default(),
            num_threads: std::env::var("PROCESSES")
                             .ok()
                             .and_then(|s| s.parse().ok())
                             .unwrap_or(num_cpu),
            continuous:  std::env::var("CONTINUOUS")
                             .unwrap_or_else(|_| "true".into())
                             .to_lowercase() == "true",
            api_base:    "https://api.rpow2.com".into(),
        }
    }
}

// ─────────────────────────── API types ─────────────────────────

#[derive(Deserialize, Debug)]
struct ChallengeResp {
    challenge_id:    String,
    nonce_prefix:    String,
    difficulty_bits: u32,
}

#[derive(Serialize)]
struct MintReq<'a> {
    challenge_id:   &'a str,
    solution_nonce: String,
}

// ─────────────────────────── HTTP client ───────────────────────

fn make_client(cfg: &Config) -> Client {
    let mut headers = reqwest::header::HeaderMap::new();
    macro_rules! hdr {
        ($k:expr, $v:expr) => {
            headers.insert($k, reqwest::header::HeaderValue::from_static($v));
        };
    }
    hdr!(reqwest::header::ACCEPT,          "*/*");
    hdr!(reqwest::header::ACCEPT_LANGUAGE, "en-US,en;q=0.9");
    hdr!(reqwest::header::ORIGIN,          "https://rpow2.com");
    hdr!(reqwest::header::REFERER,         "https://rpow2.com/");

    // Build cookie header if session is set
    let cookie_val = if cfg.session.is_empty() {
        String::new()
    } else {
        format!("rpow_session={}", cfg.session)
    };

    let builder = Client::builder()
        .default_headers(headers)
        .danger_accept_invalid_certs(true)
        .timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::limited(5))
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36 Edg/147.0.0.0");

    let builder = if !cookie_val.is_empty() {
        builder.default_headers({
            let mut h = reqwest::header::HeaderMap::new();
            h.insert(
                reqwest::header::COOKIE,
                reqwest::header::HeaderValue::from_str(&cookie_val).unwrap(),
            );
            h
        })
    } else {
        builder
    };

    builder.build().expect("Gagal membuat HTTP client")
}

fn get_challenge(client: &Client, cfg: &Config) -> Option<ChallengeResp> {
    let url = format!("{}/challenge", cfg.api_base);
    match client.post(&url).body("").send() {
        Ok(resp) => match resp.json::<ChallengeResp>() {
            Ok(data) => {
                println!("[+] Challenge: id={} prefix={} bits={}",
                    data.challenge_id, data.nonce_prefix, data.difficulty_bits);
                Some(data)
            }
            Err(e) => { eprintln!("[!] Parse challenge gagal: {e}"); None }
        },
        Err(e) => { eprintln!("[!] Challenge request gagal: {e}"); None }
    }
}

fn mint(client: &Client, cfg: &Config, challenge_id: &str, nonce: i64) -> bool {
    let url = format!("{}/mint", cfg.api_base);
    let body = MintReq {
        challenge_id,
        solution_nonce: nonce.to_string(),
    };
    match client.post(&url).json(&body).send() {
        Ok(resp) => {
            let status = resp.status();
            let text   = resp.text().unwrap_or_default();
            println!("[+] Mint ({status}): {}", &text[..text.len().min(300)]);
            status.is_success()
        }
        Err(e) => { eprintln!("[!] Mint request gagal: {e}"); false }
    }
}

// ─────────────────────────── Mining ────────────────────────────

/// Pre-computed difficulty parameters (computed once per challenge)
#[derive(Clone)]
struct DiffParams {
    full_bytes:  usize,   // berapa byte penuh harus == 0x00
    remain_bits: u32,     // sisa bits di byte berikutnya
    mask:        u8,      // mask untuk partial byte (0 jika tidak ada)
}

impl DiffParams {
    fn new(bits: u32) -> Self {
        let full_bytes  = (bits / 8) as usize;
        let remain_bits = bits % 8;
        let mask        = if remain_bits > 0 {
            (0xFFu8 << (8 - remain_bits)) as u8
        } else {
            0
        };
        DiffParams { full_bytes, remain_bits, mask }
    }

    #[inline(always)]
    fn matches(&self, digest: &[u8]) -> bool {
        // Early-exit pada byte pertama yang bukan 0
        for i in 0..self.full_bytes {
            // SAFETY: digest is always 32 bytes from SHA256
            if unsafe { *digest.get_unchecked(i) } != 0 {
                return false;
            }
        }
        if self.remain_bits > 0 {
            // SAFETY: full_bytes < 32 guaranteed for reasonable difficulty
            return unsafe { digest.get_unchecked(self.full_bytes) } & self.mask == 0;
        }
        true
    }
}

/// Satu mining worker — dijalankan di thread terpisah
///
/// OPTIMASI UTAMA:
///   1. `sha2` dengan fitur `asm` → pakai SHA-NI instruction kalau CPU support
///   2. Zero heap allocation per iterasi: buffer di-truncate/extend in place
///   3. `itoa` untuk format integer → string tanpa alokasi
///   4. `Ordering::Relaxed` pada atomics (tidak butuh memory fence)
///   5. Cek `found` hanya setiap BATCH iterasi (kurangi atomic read)
fn mine_worker(
    prefix_bytes: Arc<Vec<u8>>,
    params:       DiffParams,
    start_nonce:  i64,
    step:         i64,
    thread_id:    usize,
    found:        Arc<AtomicBool>,
    result:       Arc<AtomicI64>,
) {
    const BATCH: i64 = 1 << 10; // cek `found` setiap 1024 iterasi

    let prefix_len = prefix_bytes.len();

    // Pre-allocate buffer sekali — prefix + max 20 digit angka
    let mut buf: Vec<u8> = Vec::with_capacity(prefix_len + 20);
    buf.extend_from_slice(&prefix_bytes);

    let mut nonce  = start_nonce;
    let mut itr    = itoa::Buffer::new();

    // Stats untuk progress display
    let mut attempts: u64 = 0;
    let t0 = Instant::now();

    loop {
        // Batch loop: jalankan BATCH hash tanpa atomic read
        let batch_end = nonce + BATCH * step;
        while nonce != batch_end {
            // Format nonce ke dalam buffer tanpa alokasi heap
            let nonce_str = itr.format(nonce);

            // Reuse buffer: truncate ke panjang prefix, lalu append nonce
            // SAFETY: hanya memperpendek len, semua byte di [0..prefix_len] valid
            unsafe { buf.set_len(prefix_len) };
            buf.extend_from_slice(nonce_str.as_bytes());

            // One-shot SHA256 — sha2 mengoptimalkan ini dengan SHA-NI jika tersedia
            let digest = Sha256::digest(&buf);

            if params.matches(&digest) {
                result.store(nonce, Ordering::Relaxed);
                found.store(true, Ordering::Release);
                return;
            }

            nonce += step;
        }

        attempts += BATCH as u64;

        // Cek apakah thread lain sudah menemukan
        if found.load(Ordering::Relaxed) {
            return;
        }

        // Progress print setiap ~10 juta hash (hanya thread 0)
        if thread_id == 0 && attempts % 10_000_000 < BATCH as u64 {
            let elapsed = t0.elapsed().as_secs_f64();
            let mhs = if elapsed > 0.0 { attempts as f64 / elapsed / 1e6 } else { 0.0 };
            // \r agar overwrite baris yang sama
            eprint!("\r  [mining] {:.0}M hashes | {:.2} MH/s (thread-0)   ", attempts as f64 / 1e6, mhs);
        }
    }
}

/// Spawn semua thread dan tunggu sampai salah satu nemuin nonce
fn mine(prefix: &str, difficulty_bits: u32, num_threads: usize) -> (i64, f64, f64) {
    let exp = 2u64.pow(difficulty_bits.min(62));
    println!(
        "[*] Mining | bits={difficulty_bits} | threads={num_threads} | ~{:.1}M hashes expected",
        exp as f64 / 1e6
    );

    let params       = DiffParams::new(difficulty_bits);
    let prefix_bytes = Arc::new(prefix.as_bytes().to_vec());
    let found        = Arc::new(AtomicBool::new(false));
    let result       = Arc::new(AtomicI64::new(0));

    // Seed nonces secara acak agar thread tidak overlap
    let base_nonce: i64 = rand::random::<u32>() as i64 * 100_000;

    let t0 = Instant::now();

    let handles: Vec<_> = (0..num_threads)
        .map(|i| {
            let prefix_bytes = Arc::clone(&prefix_bytes);
            let params       = params.clone();
            let found        = Arc::clone(&found);
            let result       = Arc::clone(&result);

            std::thread::spawn(move || {
                mine_worker(
                    prefix_bytes,
                    params,
                    base_nonce + i as i64,
                    num_threads as i64,
                    i,
                    found,
                    result,
                );
            })
        })
        .collect();

    // Tunggu sampai semua thread selesai (yang ketemu nonce akan set found=true,
    // thread lain akan exit di batch check)
    for h in handles {
        let _ = h.join();
    }

    let elapsed  = t0.elapsed().as_secs_f64();
    let nonce    = result.load(Ordering::Relaxed);
    let eff_mhs  = exp as f64 / elapsed / 1e6;

    // Hitung hash untuk verifikasi
    let hash_str = {
        let input = format!("{prefix}{nonce}");
        let d = Sha256::digest(input.as_bytes());
        hex::encode(d)
    };

    eprintln!(); // clear progress line
    println!("[✓] nonce   = {nonce}");
    println!("    hash    = {hash_str}");
    println!("    waktu   = {elapsed:.3}s");
    println!("    eff.    = {eff_mhs:.2} MH/s");

    (nonce, elapsed, eff_mhs)
}

// ─────────────────────────── Main loop ─────────────────────────

fn run(cfg: &Config) {
    let client       = make_client(cfg);
    let mut rounds   = 0u64;
    let mut minted   = 0u64;
    let mut times    = Vec::<f64>::new();

    loop {
        rounds += 1;
        let avg = if times.is_empty() { 0.0 } else { times.iter().sum::<f64>() / times.len() as f64 };
        let best = times.iter().cloned().fold(f64::INFINITY, f64::min);

        println!("\n{}", "=".repeat(60));
        println!("  Round #{rounds} | {} | Minted: {minted}", chrono_now());
        if !times.is_empty() {
            println!("  Avg: {avg:.1}s | Best: {best:.1}s");
        }
        println!("{}", "=".repeat(60));

        let challenge = match get_challenge(&client, cfg) {
            Some(c) => c,
            None => {
                eprintln!("[!] Retry dalam 5s...");
                std::thread::sleep(Duration::from_secs(5));
                continue;
            }
        };

        let (nonce, elapsed, _mhs) = mine(
            &challenge.nonce_prefix,
            challenge.difficulty_bits,
            cfg.num_threads,
        );
        times.push(elapsed);

        if mint(&client, cfg, &challenge.challenge_id, nonce) {
            minted += 1;
        }

        if !cfg.continuous {
            break;
        }
    }
}

fn chrono_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let h = (secs % 86400) / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02} UTC")
}

// ─────────────────────────── Entry point ───────────────────────

fn main() {
    let cfg = Config::from_env();

    println!("{}", "=".repeat(60));
    println!("  rpow2.com CLI Miner — Rust Edition");
    println!("  Tribute to Hal Finney (1956-2014)");
    println!("{}", "=".repeat(60));
    println!("  Threads  : {}", cfg.num_threads);
    println!("  Wallet   : {}", if cfg.wallet.is_empty() { "(tidak diset)" } else { &cfg.wallet });
    println!(
        "  Session  : {}",
        if cfg.session.is_empty() {
            "✗ KOSONG!".to_string()
        } else {
            format!("✓ {}...", &cfg.session[..cfg.session.len().min(20)])
        }
    );
    println!("  Mode     : {}", if cfg.continuous { "Continuous ♾" } else { "Single round" });
    println!("{}", "=".repeat(60));

    if cfg.session.is_empty() {
        eprintln!("\n[!] ERROR: RPOW_SESSION kosong di .env!");
        std::process::exit(1);
    }

    // Handle Ctrl+C dengan graceful exit
    ctrlc::set_handler(|| {
        println!("\n[*] Mining dihentikan.");
        std::process::exit(0);
    }).ok();

    run(&cfg);
}
