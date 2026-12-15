//! Benchmarks of the n-gram SSD path on real checkpoint shards, read with `O_DIRECT`. Linux only.
//!
//! `cargo run --release -p gravel-sys --example direct_io_bench -- [closed|paced|idle] [dir]`.

#[cfg(target_os = "linux")]
#[path = "direct_io_bench/linux.rs"]
mod linux;

fn main() {
    #[cfg(target_os = "linux")]
    linux::main();
    #[cfg(not(target_os = "linux"))]
    {
        use std::io::Write;
        drop(writeln!(
            std::io::stderr().lock(),
            "this benchmark runs on Linux only"
        ));
    }
}
