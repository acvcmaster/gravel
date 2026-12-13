//! The checks of this machine, with the real pack. Nothing is loaded.
//!
//! `cargo test -p gravel-settings --test machine -- --ignored`

#![allow(
    clippy::unwrap_used,
    missing_docs,
    clippy::missing_docs_in_private_items,
    reason = "integration test"
)]

use gravel_model::pack::Pack;
use gravel_settings::{Given, Resolved, Setting};
use std::path::Path;

/// What is wrong with settings on this machine.
fn problems(pairs: &[(&str, &str)]) -> String {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let pack = Pack::open(&models.join("qwen4-35b-a3b.gravel")).unwrap();
    let mut given = Given::default();
    for (name, text) in pairs {
        given.set((Setting::find(name).unwrap(), text)).unwrap();
    }

    let resolved = Resolved::new((&Given::default(), &given)).unwrap();
    resolved.check().unwrap();
    resolved
        .check_machine((&pack, 1))
        .map_or_else(|error| error.to_string(), |()| String::new())
}

#[test]
#[ignore = "needs the pack and performance cores that the process may use"]
fn every_problem_is_reported_before_anything_is_loaded() {
    let found = problems(&[
        ("cpus", "0-3"),
        ("ram-free-mib", "1000000"),
        ("ngram-queue-depth", "32768"),
    ]);
    assert!(found.contains("CPUs [0, 1]"), "{found}");
    assert!(
        found.contains("1048576000000 B that must stay free"),
        "{found}"
    );
    // Unless the user may lock 128 MiB.
    let locks = gravel_sys::pinned::locked_limit();
    assert_eq!(
        found.contains("--ngram-queue-depth"),
        locks < 128 << 20,
        "{found}"
    );
}

#[test]
#[ignore = "needs the pack, 41 GB of available RAM and performance cores that the process may use"]
fn what_fits_is_accepted() {
    assert_eq!(problems(&[]), "");
    assert_eq!(problems(&[("ngram-table", "ram")]), "");
}
