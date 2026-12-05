# Privacy gate: no personal data anywhere in the repo, enforced by CI

OwO Speak is public, so nothing that identifies its owner or their machines may land in the tree: no personal names, no absolute home or volume paths (`/Users/<name>/`, `/Volumes/<name>/`), no machine aliases, no tailnet addresses (Tailscale's 100.64/10 range, its IPv6 prefix, MagicDNS names) and no key armor or token prefixes. We enforce the machine-checkable part (paths, addresses, key and token shapes) with `scripts/privacy-gate.sh`, run by `./scripts/ci.sh` on every PR and on `main`, rather than relying on review, because a leak merged once stays in public git history; names and machine aliases have no pattern rule and stay a review check. The number follows The OwO Line spec (`.owo-spec/policies/security.md`, section 10), which this repo's gate implements.

## Consequences

- The gate fails closed and is deliberately stricter than the spec: it flags any dotted `100.x.y.z`, and an address rebuilt to dodge a plain grep (split octets, even across lines; a dotted format string of four placeholders in Rust, shell, printf or Swift syntax; a 100.64/10 address packed into a u32 as hex, decimal or a shift). Fixtures that need an address use the RFC 6598 test address the gate allowlists, or RFC 5737 documentation addresses.
- `--self-test` runs before every scan and must flag a known-bad sample of each shape and pass known-good ones, so a pattern that silently stops matching breaks CI. Samples use stand-in addresses only, never a real one.
- Excluded from the scan: the gate script itself, the synced `.owo-spec/`, and `docs/research/`.
- The gate does not clean git history; a value that already leaked stays there until the owner decides to rewrite it.
