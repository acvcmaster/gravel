//! Serves the mock backend, for the end-to-end checks with the official SDKs.
//!
//! Usage: `mock_server [PORT] [--web-search exa | --no-web-search]`. `GRAVEL_API_KEY`, if set, turns on authentication. Prints
//! `listening on ADDR`, flushed, once it accepts connections. It generates nothing real, and its
//! GPU metrics are made-up values to exercise the exposition. The web search is made up too and uses no network. It
//! claims to be `ddg`, or `exa` with the option. `GRAVEL_MOCK_LOAD`, 1 or 2, makes the metrics of so many cards move as
//! under load, for the web page. With 2 cards there are drafts too, and predicted experts, of which the main card uses about
//! half; with 1 prediction is off, as by default. `GRAVEL_MOCK_SSD=1` beside it keeps 2,421 experts in RAM and reads the
//! others from a made-up SSD, with a quarter of the lookups missing the cache and three of four prefetched experts used; without
//! it, all experts are in RAM, as by default.
//! Like the real server, it samples its metrics every second and serves them at `/metrics/history`, which the page loads
//! when it opens.

use std::io::Write as _;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use gravel_metrics::{
    CacheResult, DraftPosition, Drafter, GpuId, GpuSnapshot, Registry, Tier, TierPlacement,
    VramPurpose,
};
use gravel_server::mock::{MockBackend, MockSearch};
use gravel_server::{
    ApiKey, SearchProvider, Server, ServerConfig, ServerError, ServerParts, WebSearch,
};

/// One GiB.
const GIB: i64 = 1 << 30;

/// All routed experts of the model, as the engine counts them.
const EXPERTS_TOTAL: i64 = 10_240;

/// The bytes of one routed expert, about 1.69 MiB.
const EXPERT_BYTES: u64 = 1_771_776;

/// What the mock's metrics pretend that the server has.
#[derive(Clone, Copy, Debug)]
struct Load {
    /// The cards, 1 or 2.
    cards: usize,
    /// Whether some experts are on the SSD.
    ssd: bool,
}

/// Publishes what stays the same: the placement and the memory.
fn place((metrics, Load { cards, ssd }): (&Registry, Load)) {
    let tiers = [
        (Tier::Main, 40, true),
        (Tier::Peer, 35, cards > 1),
        (Tier::Ram, if cards > 1 { 25 } else { 60 }, true),
    ];
    for (tier, percent, _) in tiers.into_iter().filter(|(_, _, is_there)| *is_there) {
        metrics.record_placement(&TierPlacement {
            tier,
            percent: f64::from(percent),
            experts: 100 * i64::from(percent),
            bytes: GIB / 6 * i64::from(percent),
        });
    }

    for (purpose, bytes) in [
        (VramPurpose::Dense, 2 * GIB),
        (VramPurpose::Experts, 6 * GIB),
        (VramPurpose::Kv, GIB),
        (VramPurpose::Scratch, GIB),
    ] {
        metrics.record_vram(((GpuId::new(0), purpose), bytes));
    }

    if cards > 1 {
        metrics.record_vram(((GpuId::new(1), VramPurpose::Experts), 12 * GIB));
    }

    metrics.count_predictions((GpuId::new(0), [0, 0]));
    metrics
        .experts
        .ram_experts
        .set(if ssd { 2421 } else { EXPERTS_TOTAL });
    metrics.memory.pinned_ram.set(18 * GIB);
    metrics.memory.kv_cells_total.set(4096);
    metrics.pipeline.slots_total.set(1);
}

/// Moves the metrics by a half second of work. Every power is a whole number, so that a test can recognize it.
fn advance((metrics, Load { cards, ssd }, step): (&Registry, Load, u32)) {
    let wave = f64::from(step % 40) / 40.0;
    metrics.pipeline.decode_tokens.add(50);
    metrics.pipeline.prefill_tokens.add(200);
    metrics.pipeline.slots_active.set(1);
    metrics
        .memory
        .kv_cells_used
        .set(i64::from(step * 50 % 4096));
    let experts = &metrics.experts;
    experts.hits.get(Tier::Main).add(700);
    experts.hits.get(Tier::Ram).add(100);
    experts.swaps.add(3);
    experts.bytes_moved.get(Tier::Main).add(5_000_000);
    if cards > 1 {
        experts.hits.get(Tier::Peer).add(200);
        experts.bytes_moved.get(Tier::Peer).add(2_000_000);
        experts
            .peer_round_trip
            .observe_duration(Duration::from_micros(150));
        let labels = (Drafter::Mtp, DraftPosition::new(1));
        metrics.drafting.proposed.get(labels).add(40);
        metrics.drafting.accepted.get(labels).add(30);
        metrics.drafting.windows.get(Drafter::Mtp).add(20);
        metrics.count_predictions((GpuId::new(0), [4, u64::from(1 + step % 3)]));
    }

    if ssd {
        experts.ram_lookups.get(CacheResult::Hit).add(75);
        experts.ram_lookups.get(CacheResult::Miss).add(25);
        experts.ssd_reads.add(25);
        experts.ssd_read_bytes.add(25 * EXPERT_BYTES);
        experts.prefetches.add(4);
        experts.prefetch_hits.add(u64::from(2 + step % 3));
    }

    let ngram = &metrics.ngram;
    ngram.cache_lookups.get(CacheResult::Hit).add(90);
    ngram.cache_lookups.get(CacheResult::Miss).add(10);
    ngram.reads.add(10);
    ngram
        .read_latency
        .observe_duration(Duration::from_micros(80 + u64::from(step % 7) * 10));
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    for (gpu, limit) in [(0, 250.0), (1, 180.0)].into_iter().take(cards) {
        metrics.record_gpu(&GpuSnapshot {
            gpu,
            utilization_percent: (60.0 + 30.0 * wave).round(),
            power_watts: (limit * (0.5 + 0.4 * wave)).round(),
            power_limit_watts: limit,
            sampled_seconds: now.as_secs_f64(),
            graphics_clock_mhz: 2700.0,
            memory_clock_mhz: 14_000.0,
            temperature_celsius: (50.0 + 10.0 * wave).round(),
            memory_used_bytes: 11 * GIB,
            memory_total_bytes: if gpu == 0 { 12 } else { 16 } * GIB,
        });
        metrics.record_pcie((gpu, [2e9 * wave, 3e8 * wave]));
    }
}

/// Keeps the metrics moving until the process ends.
fn keep_moving((metrics, load): (Arc<Registry>, Load)) {
    place((&metrics, load));
    std::thread::spawn(move || {
        let mut step = 0u32;
        loop {
            advance((&metrics, load, step));
            step = step.wrapping_add(1);
            std::thread::sleep(Duration::from_millis(500));
        }
    });
}

fn main() -> Result<(), ServerError> {
    let port = std::env::args()
        .nth(1)
        .and_then(|port| port.parse().ok())
        .unwrap_or(0);
    let has = |wanted: &str| std::env::args().any(|argument| argument == wanted);
    let provider = if has("exa") {
        SearchProvider::Exa
    } else {
        SearchProvider::Ddg
    };
    let metrics = Arc::new(Registry::new());
    metrics.record_gpu(&GpuSnapshot {
        gpu: 0,
        utilization_percent: 12.5,
        power_watts: 42.0,
        ..GpuSnapshot::default()
    });
    let load = std::env::var("GRAVEL_MOCK_LOAD")
        .ok()
        .and_then(|cards| cards.parse().ok());
    if let Some(cards) = load {
        let ssd = std::env::var("GRAVEL_MOCK_SSD").is_ok_and(|on| on == "1");
        keep_moving((Arc::clone(&metrics), Load { cards, ssd }));
    }

    let server = Server::bind(ServerParts {
        config: ServerConfig {
            addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            web_search: (!has("--no-web-search"))
                .then(|| Arc::new(MockSearch { provider }) as Arc<dyn WebSearch>),
            api_key: std::env::var("GRAVEL_API_KEY").ok().map(ApiKey::new),
            ..ServerConfig::default()
        },
        backend: Arc::new(MockBackend::new()),
        metrics,
    })?;
    let addr = server.local_addr()?;
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "listening on {addr}")?;
    stdout.flush()?;
    drop(stdout);
    server.run();
    Ok(())
}
