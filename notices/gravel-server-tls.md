# Third-party libraries for TLS in `gravel-server`

The web search (`docs/spec/web-search.md`) talks HTTPS. These crates come with it into the binary, unchanged. No source of theirs is in this
repository. `gravel-server-tls.txt` has their notices and licence texts, which have to go with a binary.

| Crate | Version | Licence | What it does |
|---|---|---|---|
| `rustls` | 0.23.49 | Apache-2.0, ISC or MIT (MIT is used) | TLS |
| `rustls-webpki` | 0.103.17 | ISC | Checks certificates |
| `rustls-pki-types` | 1.16.0 | MIT or Apache-2.0 (MIT is used) | Types for both |
| `ring` | 0.17.14 | Apache-2.0 and ISC, with files under MIT | The cryptography, in Rust, C and assembly |
| `webpki-roots` | 1.0.12 | CDLA-Permissive-2.0 | Mozilla's list of certificate authorities. It is data |
| `untrusted` | 0.9.0 | ISC | Parses untrusted input |
| `subtle` | 2.6.1 | BSD-3-Clause | Comparisons in constant time |
| `zeroize` | 1.9.2 | Apache-2.0 or MIT (MIT is used) | Clears keys from memory |
| `getrandom` | 0.2.17 | MIT or Apache-2.0 (MIT is used) | Random numbers from the system |

`cc`, `shlex` and `find-msvc-tools` (each MIT or Apache-2.0) only compile `ring`'s C and assembly.

Refresh both files when `Cargo.lock` gets other versions of these crates.
