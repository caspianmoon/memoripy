# Rust interoperability example for `aiva-memoryd`

A minimal, dependency-free Rust client for the AIVA memory IPC v1 contract. It
demonstrates that a non-Python component of AIVA can use the memory service:
it frames JSON-RPC over the Unix socket, presents a broker-issued capability
token, captures an owner statement, runs recall, and builds a context pack.

It is **not** a second memory implementation. All memory semantics stay in
the Python service.

```sh
cargo build --release
AIVA_MEMORY_TOKEN="$(aiva-memoryd issue-token --broker-key broker.key \
  --owner owner:alice --principal aiva.rust-example --profile conversation-core)" \
  ./target/release/aiva-memory-client-example /run/aiva-memory/memory.sock
```

`tests/aiva/test_daemon.py` builds this crate and runs it against a real
`aiva-memoryd` process when `cargo` is available.
