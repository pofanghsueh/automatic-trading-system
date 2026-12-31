# Deterministic Multi-Strategy Execution Microkernel & OMS

A **standard-library-only** execution microkernel, virtual netting ledger, and crash-safe order management system (OMS) for running multiple independent strategies on a single net-mode perpetual swaps account.

> **Scope Note**: This repository publishes **only the execution architecture, correctness invariants, and fault-injection test harness**. Proprietary alpha strategies, tuned parameters, live credentials, production market data, and live performance records are intentionally excluded. A minimal synthetic example strategy is included solely to demonstrate the `StrategyPlugin` protocol.

### Verified Engineering Profile

| Metric | Value |
|---|---|
| Core & execution footprint | **3,648 LOC** (`core/`: 2,115 LOC, `subsystems/execution/`: 1,533 LOC) |
| External runtime dependencies | **Zero** (Python standard library only) |
| Static typing & lint discipline | Python 3.10+, `mypy --strict`, `ruff` |
| Offline test suite | **98 test functions (149 parametrized cases)**, 2,067 LOC: 97 unit test functions + 1 deterministic 2,000-step stateful fault-injection fuzzer |
| Determinism boundary | `MicroKernel.step` performs zero wall-clock, disk, or network IO (asserted under monkeypatch in fuzzing) |

---

### System Architecture

```mermaid
flowchart TD
    P1["StrategyPlugin A (portfolio)"] --> K
    P2["StrategyPlugin B (event)"] --> K
    P3["StrategyPlugin N"] --> K

    subgraph Core["Pure Deterministic Core (core/)"]
        K["MicroKernel.step(MarketSnapshot)"]
        NB["NettingBook (sub-ledgers, staged crossings, IMR, OCO leases, drift)"]
        LG["LegGroupManager (multi-leg atomic saga)"]
        SS["StopSynthesizer (directional cloud stops)"]
        CB["CircuitBreaker (NAV index, daily / 24h / DD latch)"]
        K --> CB
        K --> NB
        K --> LG
        K --> SS
    end

    subgraph Runtime["Imperative IO Shell (KernelRuntime + state.py)"]
        PL["ProcessLock (non-blocking flock, never unlinked)"]
        ST["atomic_write_json (tmp -> fsync -> chmod 0600 -> replace -> fsync dir)"]
        WR["Boot recovery (WAL replay, ord_seq sync, pending reconciliation)"]
    end

    subgraph Exec["Execution Layer (subsystems/execution/)"]
        EX["OkxExecutor (TokenBucket, WAL-before-send, smart maker / taker sweep)"]
        TR["OkxTransport (HMAC-SHA256 signing, env-var credentials)"]
        EX --> TR
    end

    Core --> Runtime
    Runtime --> EX
    EX --> VENUE["Exchange API (net mode, cross margin)"]
```

---

### Core Architectural Principles & Invariants

| Concern | Mechanism | Key Invariant |
|---|---|---|
| **Pure Decision Core** | Functional Core / Imperative Shell (`MicroKernel.step` vs `KernelRuntime`) | Zero `time.time()`, disk, or network calls inside `step`; deterministic replay given identical snapshot & state. |
| **Multi-Strategy Netting** | `NettingBook` virtual sub-ledgers + two-phase staged crossings | Opposite intents cross internally without exchange fees; crossings commit only **after** `REDUCE_ONLY`, IMR caps, lease eviction, and leg-group admission settle. |
| **Margin Arbitration** | Gross-demand tiered IMR caps (`TIER_IMR_CAPS`: T1 `65%`, T2 `70%`, T3 `85%`) | Scaling applies to **gross** per-plugin increases so a plugin cannot bypass a breached cap by riding on another plugin's reduction. Missing marks fail closed via `_last_mark_px`. |
| **Instrument Exclusivity** | `ExclusiveLease` (OCO lease manager) | Non-holders are forced flat on leased instruments; forced eviction is stripped of leg-group membership so group rejection can never drop an eviction flatten. |
| **Drift Reconciliation** | Sign-aware `reconcile_drift` | External shrinks (stop-outs, ADL, liquidations) rescale **only** same-sign holders—preserving opposite-sign internal hedges—and notify plugins via `on_external_shrink`. Surpluses or sign flips trigger an L2 `freeze`. |
| **Fault Isolation (L1/L2/L3)** | Plugin / Instrument / Account fault domains | A failing plugin cannot stall other plugins; a frozen instrument cannot block healthy instruments; an account breach enforces global `REDUCE_ONLY`. |
| **Multi-Leg Atomicity** | `LegGroupManager` saga coordinator | Groups execute all-or-nothing; partial/rejected legs unwind only the group's own contributors, dropping `reduceOnly` if unwinding a net-reducing fill would trigger exchange rejection (`51169`). |
| **Crash Recovery** | `ProcessLock` + `atomic_write_json` + WAL-before-send | Strict JSON (`allow_nan=False`), monotonic `ord_seq` recovery across state resets, and fail-closed unknown-order reconciliation (`3x` absent confirmation). |
| **Protective Stops** | `StopSynthesizer` | One full-coverage directional cloud stop per non-flat net position, capped by `max_stop_pct` and conservatively tick-rounded (`floor` for longs, `ceil` for shorts). |
| **Adversarial Testing** | `tests/invariants/test_stateful_fuzz.py` | 2,000-step seeded simulation enforcing invariants across 10 injected fault classes and verifying calm-phase convergence to flat. |

---

### Deep-Dive Highlights

#### 1. Two-Phase Internal Crossing & Gross-Demand IMR Arbitration (`core/netting_book.py`)
On a net-mode exchange account, multiple strategies frequently generate opposing orders on the same contract. `NettingBook` isolates each plugin in a virtual sub-ledger and crosses opposite deltas internally before emitting a single net `NetOrderPlan`.

Crucially, `compute_net_plan(..., commit=False)` **stages** internal crossings instead of booking them immediately. Crossings are committed via `commit_crossings(admitted_groups)` only after:
- global `REDUCE_ONLY` gates,
- tier-by-tier IMR scaling computed on **gross** per-plugin demand (preventing internal crossing from hiding margin breaches),
- OCO lease suppression (evicting non-holders even when they emit no intents), and
- multi-leg group admission (ensuring rejected leg groups never leave phantom crossed positions).

#### 2. Three-Layer Fault Isolation (`core/kernel.py`, `core/state.py`)
- **L1 (Plugin Domain)**: Exceptions, wrong types, non-finite targets/stops/TTLs, or spoofed `plugin_id`s disable only the offending plugin, release its leases, and emit `zero_plugin_intents` to unwind its sub-ledger safely.
- **L2 (Instrument Domain)**: Unexplained position drift, `uncertain` order outcomes, failed stop syncs, or unverified marks freeze only the affected instrument (and any leg group touching it). Freezes self-heal automatically once reconciliation or stop verification succeeds.
- **L3 (Account Domain)**: A time-weighted NAV share-unit index (`_update_nav_index`) isolates return and drawdown tracking from deposits and withdrawals. Daily loss, rolling 24-hour loss (5-minute buckets to prevent UTC-midnight resets), and peak-drawdown latches (supporting cross-midnight cooldown and explicit operator reset) switch the kernel to `REDUCE_ONLY` and optionally trigger symmetric full-book unwinding.

#### 3. Multi-Leg Atomic Saga (`LegGroupManager`)
Multi-leg strategies attach a `leg_group_id` to their intents. `_admit_leg_groups` admits a group only if **every** wanted leg survives planning, freezing, and margin checks. During execution:
- If any leg fails or partially fills while another leg has already filled, the saga emits deterministic rollback orders covering **only the group's own contributors**.
- If the filled leg had reduced another plugin's larger opposite net position, the rollback dynamically sets `reduce_only=False` (when not in global `REDUCE_ONLY` mode) so unwinding does not fail with exchange error `51169`.
- If a leg returns `uncertain`, the group transitions to `aborted` and freezes all member instruments instead of risking double-execution during recovery.

#### 4. Crash-Safe Persistence, WAL-Before-Send & Fail-Closed Execution (`core/state.py`, `subsystems/execution/okx_exec.py`)
- **Single-instance locking**: `ProcessLock` acquires a non-blocking exclusive `fcntl.flock` and intentionally never unlinks the lock file (eliminating double-lock races on unlink/recreate).
- **Atomic state writes**: `atomic_write_json` writes strict JSON (`allow_nan=False`) to a temp file, flushes, calls `os.fsync`, applies `0o600` permissions, atomically replaces via `os.replace`, and `fsync`s the parent directory.
- **Order-ID continuity**: `KernelRuntime._sync_ord_seq` scans both WAL and pending records on boot so client order IDs remain strictly monotonic even after a state-file reset.
- **Fail-closed error taxonomy**: In `OkxExecutor`, only explicit gateway/pre-match rejection codes prove an order never rested. Timeouts, `5xx`, and unlisted codes transition orders to `uncertain`, freeze the instrument, and require `3` explicit absent confirmations (`51603`) plus minimum age before clearing.
- **Rate limiting & housekeeping**: Shared `TokenBucket` throttles REST calls; WAL compaction streams in two passes to bound memory; failed algo-order cancels are persisted and retried until confirmed gone (`0` or `51400`).

#### 5. Exchange-Side Protective Stop Synthesis (`StopSynthesizer`)
Every non-flat net position is guarded by a single full-coverage directional cloud stop (`closeFraction=1`), reconciled after every execution step:
- Plugin-supplied stops are tightened to stay within the hard `max_stop_pct` ceiling and rounded conservatively to the instrument tick grid (`floor` for longs, `ceil` for shorts, guaranteed strictly on the losing side of mark).
- Missing or non-finite marks place the instrument in `unverified` and trigger an L2 stop freeze rather than silently assuming protection exists.

#### 6. Stateful Fault-Injection Fuzzing (`tests/invariants/test_stateful_fuzz.py`)
Unit tests cover isolated contracts, while the stateful fuzzer drives `MicroKernel` + `KernelRuntime` + `OkxExecutor` for **2,000 simulated steps** (~2 weeks of step time so daily breakers re-arm) against an offline `FakeOkxExchange`. Every run **must** exercise all 10 injected fault classes:
`timeout`, `524`, `partial`, `crash` (`SimulatedCrash(BaseException)` escaping `except Exception`), `stop_fail`, `429`, `stop_triggered`, `limit_partial`, `cancel_fail`, and `late_fill`.

Verified invariants on every step:
1. `time.time()` call count inside `MicroKernel.step` equals `0`.
2. Non-holders of an active `ExclusiveLease` are always zeroed and cannot hijack stops.
3. No order or saga rollback ever touches a frozen or pending instrument.
4. During the calm convergence phase, exchange positions and disabled-plugin sub-ledgers converge to within `min_sz` of zero.

---

### Repository Layout (Public Export)

```text
.
├── core/
│   ├── types.py               # Value types & strict finite-float parser
│   ├── state.py               # ProcessLock, atomic JSON, reconciliation, circuit breaker
│   ├── netting_book.py        # Virtual sub-ledgers, staged crossings, IMR, OCO leases, drift
│   └── kernel.py              # Pure MicroKernel, StopSynthesizer, LegGroupManager, KernelRuntime
├── subsystems/
│   └── execution/
│       ├── okx_exec.py        # WAL-before-send executor, TokenBucket, smart maker / taker sweep
│       └── okx_transport.py   # HTTPS transport, HMAC-SHA256 signing, env-var credentials
├── examples/
│   └── demo_ma_cross.py       # Synthetic moving-average demo implementing StrategyPlugin
├── tests/
│   ├── core/                  # Unit tests (97 test functions, 148 cases)
│   └── invariants/
│       └── test_stateful_fuzz.py  # 2,000-step stateful fault-injection fuzzer
├── pyproject.toml
└── README.md
```

### Verification

```bash
ruff check .
mypy --strict core subsystems examples tests
pytest -q
```

---

### Credits

Idea by [@pofanghsueh](https://github.com/pofanghsueh); code written with [Claude](https://claude.com).
