//! The cache of experts in RAM against the pack on the SSD: the bytes it gives, what it keeps, prefetches and reads that go past
//! it. No card is needed.
//!
//! `GRAVEL_TEST_PACK=qwen4-35b-a3b.v2.gravel cargo test --release -p gravel-core --test ssd_experts -- --ignored`

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

mod decode_support;

use decode_support::models;
use gravel_core::experts::ExpertId;
use gravel_core::experts::cache::{CacheRequest, ExpertCache, MIN_PLACES, PLACE_BYTES};
use gravel_cpu::tile_payload;
use gravel_kernels::moe::{SLOT_SCALARS, SLOT_STRIDE};
use gravel_model::pack::Pack;
use gravel_sys::direct_io::AlignedBuffer;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The pack of `GRAVEL_TEST_PACK`.
fn pack() -> Pack {
    let name =
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned());
    Pack::open(&models().join(name)).unwrap()
}

/// An expert laid out as a slot without its padding, read through the page cache and tiled here, independently of the
/// cache's own reads.
fn expected((pack, id): (&Pack, ExpertId)) -> Vec<u8> {
    let location = pack.expert((id.layer(), id.expert())).unwrap();
    let mut blob = vec![0u8; SLOT_STRIDE];
    let file = std::fs::File::open(pack.path()).unwrap();
    gravel_sys::file::read_exact_at(&file, (&mut blob, location.offset)).unwrap();
    let mut out = vec![0u8; PLACE_BYTES];
    tile_payload((&blob[..SLOT_SCALARS], &mut out[..SLOT_SCALARS])).unwrap();
    out[SLOT_SCALARS..].copy_from_slice(&blob[SLOT_SCALARS..PLACE_BYTES]);
    out
}

/// A seeded generator.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Some random experts of all layers, without repeats.
fn random_experts((state, count): (&mut u64, usize)) -> Vec<ExpertId> {
    let all: Vec<ExpertId> = ExpertId::all().collect();
    let mut picked: Vec<ExpertId> = Vec::new();
    while picked.len() < count {
        let id = all[usize::try_from(next(state) % all.len() as u64).unwrap()];
        if !picked.contains(&id) {
            picked.push(id);
        }
    }

    picked
}

#[test]
#[ignore = "needs the pack on an SSD and 0.5 GB of RAM"]
fn gives_the_packs_bytes_keeps_its_places_and_reads_what_it_lacks() {
    let pack = pack();
    let order = ExpertId::interleaved();
    let cache = ExpertCache::new(&CacheRequest {
        pack: &pack,
        places: MIN_PLACES,
        order: &order,
        threads: 4,
        experts: order.len(),
    })
    .unwrap();
    assert_eq!(cache.places(), MIN_PLACES);
    assert!(cache.contains(order[0]) && cache.contains(order[MIN_PLACES - 1]));
    assert!(!cache.contains(order[MIN_PLACES]));
    let mut state = 0x5eed_1234_abcd_0001;
    // Rounds of 64 random experts, as a wide layer of the CPU would ask for, far more than the places hold.
    let mut checked = 0;
    for _ in 0..12 {
        let ids = random_experts((&mut state, 64));
        let held = cache.hold(&ids).unwrap();
        for id in ids.iter().step_by(7) {
            assert_eq!(held.bytes(*id).unwrap(), expected((&pack, *id)), "{id:?}");
            checked += 1;
        }
    }

    let counters = cache.counters();
    assert!(checked > 100);
    assert!(counters.reads > 400, "{counters:?}");
    assert_eq!(counters.hits + counters.misses, 12 * 64, "{counters:?}");
    assert_eq!(counters.places, MIN_PLACES as u64);

    // A copy out of an expert that is not in RAM reads it past the cache.
    let away = ExpertId::all().find(|id| !cache.contains(*id)).unwrap();
    let mut out = vec![0u8; PLACE_BYTES];
    let mut buffer = AlignedBuffer::new(SLOT_STRIDE);
    assert!(!cache.copy_out((away, &mut out, &mut buffer)).unwrap());
    assert_eq!(out, expected((&pack, away)));
    assert!(!cache.contains(away));
    assert_eq!(cache.counters().direct_reads, 1);

    // Prefetched experts arrive without anyone waiting, and count as hits of a prefetch when they are asked for.
    let wanted: Vec<ExpertId> = ExpertId::all()
        .filter(|id| !cache.contains(*id))
        .take(16)
        .collect();
    cache.prefetch(&wanted);
    let start = Instant::now();
    while !wanted.iter().all(|id| cache.contains(*id)) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "prefetches arrive: {:?} {:?}",
            cache.counters(),
            wanted
                .iter()
                .map(|id| cache.contains(*id))
                .collect::<Vec<_>>()
        );
        std::thread::sleep(Duration::from_millis(1));
    }

    let held = cache.hold(&wanted).unwrap();
    assert_eq!(held.bytes(wanted[3]).unwrap(), expected((&pack, wanted[3])));
    let counters = cache.counters();
    assert_eq!(
        (counters.prefetched, counters.prefetch_hits),
        (16, 16),
        "{counters:?}"
    );
}

#[test]
#[ignore = "needs the pack on an SSD and 0.5 GB of RAM"]
fn keeps_the_experts_in_use_over_those_used_once() {
    let pack = pack();
    let order = ExpertId::interleaved();
    let cache = ExpertCache::new(&CacheRequest {
        pack: &pack,
        places: MIN_PLACES,
        order: &order,
        threads: 4,
        experts: order.len(),
    })
    .unwrap();
    let mut state = 0x0bad_cafe_0000_0042;
    let hot = random_experts((&mut state, 32));
    for _ in 0..40 {
        drop(cache.hold(&hot).unwrap());
        let cold = random_experts((&mut state, 16));
        drop(cache.hold(&cold).unwrap());
    }

    assert!(
        hot.iter().all(|id| cache.contains(*id)),
        "the hot experts stay"
    );
}

/// Holds per thread in [`every_hold_ends_while_others_hold_and_prefetch_at_once`].
const HOLDS: usize = 300;

#[test]
#[ignore = "needs the pack on an SSD and 0.5 GB of RAM"]
fn every_hold_ends_while_others_hold_and_prefetch_at_once() {
    // Four threads hold up to 32 experts at a time, 128 of the 256 places at most, while a fifth prefetches: experts that
    // a holder waits for arrive and may be pushed out again before it looks. Each hold must still end (2026-12-15: a hold
    // waited forever for an expert that had come and gone, because it asked for it only once). The run may be slow when
    // other work shares the drive and the cores, so it fails only when no hold ends for 30 s.
    let pack = pack();
    let order = ExpertId::interleaved();
    let cache = ExpertCache::new(&CacheRequest {
        pack: &pack,
        places: MIN_PLACES,
        order: &order,
        threads: 4,
        experts: order.len(),
    })
    .unwrap();
    let ended = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for thread in 0..4u64 {
            let (cache, ended) = (&cache, &ended);
            scope.spawn(move || {
                let mut state = 0x0dd_ba11_0000_0001 + thread;
                for _ in 0..HOLDS {
                    let count = 8 + usize::try_from(next(&mut state) % 25).unwrap();
                    drop(cache.hold(&random_experts((&mut state, count))).unwrap());
                    ended.fetch_add(1, Ordering::Relaxed);
                }
            });
        }

        let (cache, stop) = (&cache, &stop);
        scope.spawn(move || {
            let mut state = 0xfe7c_4000_0000_0001;
            while !stop.load(Ordering::Relaxed) {
                cache.prefetch(&random_experts((&mut state, 16)));
                std::thread::sleep(Duration::from_micros(500));
            }
        });
        let (mut seen, mut since) = (0, Instant::now());
        while seen < 4 * HOLDS {
            std::thread::sleep(Duration::from_millis(100));
            let now = ended.load(Ordering::Relaxed);
            if now > seen {
                (seen, since) = (now, Instant::now());
            }

            if since.elapsed() > Duration::from_secs(30) {
                // The stuck holders never return, so end the process rather than wait for the scope.
                eprintln!(
                    "no hold ended for 30 s after {seen} of {}: {:?}",
                    4 * HOLDS,
                    cache.counters()
                );
                std::process::exit(1);
            }
        }

        stop.store(true, Ordering::Relaxed);
    });
    let counters = cache.counters();
    assert!(counters.reads > 1000, "{counters:?}");
}

#[test]
#[ignore = "needs the pack on an SSD and 0.5 GB of RAM"]
fn reads_a_passs_experts_ahead_in_order_past_the_cache() {
    let pack = pack();
    let order = ExpertId::interleaved();
    let cache = ExpertCache::new(&CacheRequest {
        pack: &pack,
        places: MIN_PLACES,
        order: &order,
        threads: 4,
        experts: order.len(),
    })
    .unwrap();
    // Far more than the buffers hold, a few of them in RAM, which are not read ahead.
    let mut state = 0x9a55_0000_1111_2222;
    let mut ids = random_experts((&mut state, 150));
    ids[10] = order[0];
    ids[90] = order[1];
    let away = ids.iter().filter(|id| !cache.contains(**id)).count();
    assert!(away > 140, "{away}");
    let reads = cache.read_ahead(&ids);
    let mut out = vec![0u8; PLACE_BYTES];
    // An expert that is not the next one is not taken.
    assert!(!reads.take((ids[1], &mut out)).unwrap());
    for id in &ids {
        if cache.contains(*id) {
            assert!(!reads.take((*id, &mut out)).unwrap(), "{id:?} is in RAM");
            continue;
        }

        assert!(reads.take((*id, &mut out)).unwrap(), "{id:?}");
        assert_eq!(out, expected((&pack, *id)), "{id:?}");
    }

    let counters = cache.counters();
    assert_eq!(counters.direct_reads, away as u64, "{counters:?}");
    assert_eq!(counters.misses, away as u64, "{counters:?}");
    assert_eq!(
        counters.reads, 0,
        "nothing went into the cache: {counters:?}"
    );
    assert_eq!(
        ids.iter().filter(|id| !cache.contains(**id)).count(),
        away,
        "the cache holds what it held"
    );

    // A pass that ends early leaves nothing behind: the next one starts and reads its own experts.
    let first = random_experts((&mut state, 80));
    let ended = cache.read_ahead(&first);
    let mut away_first = first.iter().filter(|id| !cache.contains(**id));
    let (next, after) = (away_first.next().unwrap(), away_first.next().unwrap());
    assert!(ended.take((*next, &mut out)).unwrap());
    let second = random_experts((&mut state, 40));
    let reads = cache.read_ahead(&second);
    assert!(
        !ended.take((*after, &mut out)).unwrap(),
        "the earlier pass has ended"
    );
    drop(ended);
    for id in second.iter().filter(|id| !cache.contains(**id)) {
        assert!(reads.take((*id, &mut out)).unwrap(), "{id:?}");
        assert_eq!(out, expected((&pack, *id)), "{id:?}");
    }
}
