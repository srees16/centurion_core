"""
Configuration for the NSE long-only engine.

Every tunable lives here as a frozen dataclass so that a run is fully
described by one JSON-serialisable object.  ``EngineConfig.config_hash()``
identifies a configuration in the trial registry (PBO / DSR need every
configuration that was ever evaluated).
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple

#: (group, field) -> value that reproduces the behaviour from before the field
#: existed. Left out of ``config_hash`` at that value; see ``EngineConfig.config_hash``.
HASH_NEUTRAL_DEFAULTS: Dict[Tuple[str, str], Any] = {
    ("signals", "normalizer_window_days"): 0,
    ("signals", "ewm_memory_spans"): 0,
    ("signals", "calendar_schedule"): False,
    ("signals", "delivery_lookback"): 63,
    ("signals", "residual_momentum_months"): 36,
    ("signals", "residual_momentum_window"): 11,
    ("signals", "high_lookback"): 252,
    ("signals", "beta_lookback"): 252,
    ("portfolio", "calendar_schedule"): False,
    ("portfolio", "refill_exits"): False,
    ("portfolio", "fractional_shares"): False,
    ("portfolio", "respect_circuit_locks"): False,
    ("universe", "calendar_schedule"): False,
    ("universe", "history_window_days"): 0,
    ("universe", "price_filter_unadjusted"): False,
    ("universe", "members_only"): False,
    ("costs", "market"): "NSE",
    ("costs", "commission_rate"): 0.0,
    ("costs", "commission_cap"): 0.0,
    ("costs", "stop_slippage_bps"): 0.0,
    ("allocator", "target_vol_annual"): 0.0,
    ("allocator", "vol_target_min_scale"): 0.3,
    ("drawdown", "enabled"): False,
    ("drawdown", "halt_dd"): 0.15,
    ("drawdown", "half_dd"): 0.25,
    ("drawdown", "risk_off_dd"): 0.30,
    ("drawdown", "half_scale"): 0.5,
    ("drawdown", "rearm_sessions"): 60,
    ("regime", "crash_reentry"): False,
    ("regime", "crash_drawdown"): 0.25,
    ("regime", "crash_high_days"): 252,
    ("regime", "reentry_ma_days"): 50,
    ("sleeves", "trend_confirm_days"): 1,
    ("sleeves", "extra_symbols"): (),
}


@dataclass(frozen=True)
class DataConfig:
    """Where market data comes from and how it is filtered at load time."""

    store_dir: str = "data/nse_engine/store"
    series: Tuple[str, ...] = ("EQ", "BE")
    # Pre-filter: drop symbols that never reached this 126-day median traded
    # value.  Uses the whole sample, so it only trims memory; the point-in-time
    # universe filter (UniverseConfig) is what decides tradability.
    load_min_median_value_inr: float = 2.5e6
    float_dtype: str = "float32"
    # Back-adjust prices for cash dividends (total-return prices).  False gives
    # price-only series, e.g. for comparisons with price indices.
    adjust_dividends: bool = True


@dataclass(frozen=True)
class UniverseConfig:
    """Point-in-time liquidity universe (survivorship-free by construction)."""

    top_n_liquid: int = 300
    min_history_days: int = 252
    min_price_inr: float = 20.0
    min_median_value_inr: float = 1.0e7  # Rs 1 crore/day median traded value
    liquidity_lookback_days: int = 126
    refresh_every_n_days: int = 21
    exclude_etfs: bool = True
    # Anchor independence (legacy values keep the legacy behaviour and hash):
    calendar_schedule: bool = False   # refresh on calendar period starts, not row counts
    history_window_days: int = 0      # 0: count history since the first loaded row; >0: within this trailing window
    # False (legacy): the min_price test uses back-adjusted closes, so which names are
    # eligible in 2013 depends on splits and dividends that came later - a look-ahead
    # worth ~0.14 Sharpe over 2013-19. True: test the price actually printed that day.
    price_filter_unadjusted: bool = False
    # Only names that are index members that day (``MarketData.members``: the point-in-time
    # S&P 500 / Nasdaq-100 lists, tracker US4).  False: the liquidity universe alone (NSE).
    members_only: bool = False


@dataclass(frozen=True)
class SignalConfig:
    """Three forecast groups with fixed, hand-set weights (no optimisation)."""

    group_weights: Tuple[Tuple[str, float], ...] = (
        ("fast_trend", 1.0 / 3.0),
        ("slow_trend", 1.0 / 3.0),
        ("low_vol", 1.0 / 3.0),
    )
    fast_ewmac: Tuple[Tuple[int, int], ...] = ((8, 32), (16, 64))
    slow_ewmac: Tuple[Tuple[int, int], ...] = ((64, 256),)
    momentum_lookback: int = 252
    momentum_skip: int = 21
    low_vol_lookback: int = 252
    vol_span: int = 35
    forecast_cap: float = 20.0
    target_abs_forecast: float = 10.0
    normalizer_min_obs: int = 60
    fdm_cap: float = 2.0
    fdm_lookback_days: int = 504
    fdm_refresh_every_n_days: int = 21
    # Anchor independence (legacy values keep the legacy behaviour and hash):
    normalizer_window_days: int = 0   # 0: expanding since the first loaded row; >0: rolling window of dates
    ewm_memory_spans: int = 0         # 0: pandas EWM (infinite memory); k: kernel truncated at k x span rows
    calendar_schedule: bool = False   # FDM refresh on calendar period starts, not row counts
    # "delivery" group: cross-sectional rank of trailing mean delivery % (share of traded
    # quantity taken to demat, from NSE's MTO files). Only used when group_weights names it.
    delivery_lookback: int = 63
    # Price-based groups screened from awesome-systematic-trading (17 Sep 2026); each is
    # used only when group_weights names it.
    # "residual_momentum": market-model residuals over the last `window` months before the
    # latest one, scaled by their std; the model is fitted on `months` monthly returns.
    residual_momentum_months: int = 36
    residual_momentum_window: int = 11
    # "near_high": close / highest close over `high_lookback` sessions (52-week-high effect).
    high_lookback: int = 252
    # "low_beta": minus the beta of daily returns to the equal-weight universe.
    beta_lookback: int = 252

    def weights(self) -> Dict[str, float]:
        return dict(self.group_weights)

    def max_span(self) -> int:
        return max([s for _, s in self.fast_ewmac] + [s for _, s in self.slow_ewmac] + [self.vol_span])


@dataclass(frozen=True)
class PortfolioConfig:
    """Core long-only stock book (CNC, gross <= 1)."""

    target_positions: int = 20
    max_positions: int = 30
    exit_rank: int = 40
    max_weight: float = 0.08
    rebalance_every_n_days: int = 5
    no_trade_buffer: float = 0.25
    min_trade_value_inr: float = 5_000.0
    sector_cap: float = 0.25
    stop_atr_multiple: float = 3.0
    atr_lookback: int = 20
    stop_cooldown_days: int = 5
    vol_lookback_days: int = 60
    # Anchor independence (legacy value keeps the legacy behaviour and hash):
    calendar_schedule: bool = False   # rebalance on calendar period starts, not row counts
    # Between rebalances, fill core slots freed by exits with the next-ranked
    # names at their rebalance weights, within the allocator's gross (E1).
    # False = legacy: freed capital waits in cash for the next rebalance.
    refill_exits: bool = False
    # Quantities in fractions of a share (to 1e-6), as US brokers sell them (tracker US4).
    # False: whole shares, as NSE and BSE trade (``order_service.whole_share_refusal``).
    fractional_shares: bool = False
    # No sell fills on a bar locked at its lower circuit, no buy on one locked at its upper (tracker RB8).
    # False = legacy: every order fills at the open.  It flatters a stock that collapses limit-down.
    respect_circuit_locks: bool = False


@dataclass(frozen=True)
class RegimeConfig:
    """Market regime from NIFTY trend, breadth and India VIX (not own equity)."""

    index_symbol: str = "NIFTY50"
    trend_ma_days: int = 200
    breadth_ma_days: int = 200
    breadth_risk_on: float = 0.50
    breadth_risk_off: float = 0.35
    vix_symbol: str = "INDIAVIX"
    vix_elevated: float = 25.0
    vix_extreme: float = 35.0
    confirm_days: int = 3
    scale_risk_on: float = 1.0
    scale_neutral: float = 0.6
    scale_risk_off: float = 0.0
    # Crash re-entry (tracker R11, decision U22): inside a crash episode (NIFTY
    # >= crash_drawdown below its crash_high_days high, until a new high), force
    # risk_on while NIFTY is above its reentry_ma_days mean (confirm_days
    # confirmation), over the trend, breadth and VIX legs.  Off = the gate as before.
    crash_reentry: bool = False
    crash_drawdown: float = 0.25
    crash_high_days: int = 252
    reentry_ma_days: int = 50


@dataclass(frozen=True)
class SleeveConfig:
    """Uncorrelated long-only sleeves: gold and silver ETF trend."""

    gold_symbol: str = "GOLDBEES"
    silver_symbol: str = "SILVERBEES"
    gold_enabled: bool = True
    silver_enabled: bool = True
    trend_ma_days: int = 200
    min_history_days: int = 252
    # Trend confirmation (tracker R13): a sleeve enters / leaves its trend only
    # after this many closes in a row above / below the average (the regime's
    # hysteresis).  1 = the close alone decides, as before.
    trend_confirm_days: int = 1
    # Further ETF trend sleeves beside gold and silver (tracker R14), e.g.
    # ("MON100",).  Each shares the sleeve capital by inverse volatility.
    extra_symbols: Tuple[str, ...] = ()

    @property
    def symbols(self) -> Tuple[str, ...]:
        """Every sleeve symbol (enabled or not): kept in the data, out of the core universe."""
        return (self.gold_symbol, self.silver_symbol, *self.extra_symbols)


@dataclass(frozen=True)
class AllocatorConfig:
    """Risk budget between the core book and the metal sleeves."""

    core_risk_share: float = 0.65
    core_risk_share_min: float = 0.60
    core_risk_share_max: float = 0.70
    max_gross: float = 1.0
    vol_lookback_days: int = 60
    risk_off_to_metals: bool = True
    # Portfolio volatility target (Harvey et al. 2018; Moreira & Muir 2017): scale the
    # whole book DOWN when its estimated vol exceeds the target. Never up — a CNC
    # book cannot exceed max_gross. 0 = off (legacy behaviour and hash).
    target_vol_annual: float = 0.0
    vol_target_min_scale: float = 0.3   # floor on the scale-down, so a vol spike never empties the book


@dataclass(frozen=True)
class DrawdownConfig:
    """Exposure control from the book's OWN drawdown (``nse_engine.drawdown``).

    The regime gate reads the market; this reads the account.  Off by default
    (the legacy behaviour and hash).  Thresholds are drawdowns from the peak of
    the current episode; the rule re-arms when equity closes at or above its
    ``rearm_sessions``-session high (flat equity counts, tracker DD1).
    """

    enabled: bool = False
    halt_dd: float = 0.15        # beyond this: no new entries, no adds
    half_dd: float = 0.25        # beyond this: core exposure scaled to half_scale
    risk_off_dd: float = 0.30    # beyond this: core to zero (cash / metals per the allocator)
    half_scale: float = 0.5
    rearm_sessions: int = 60


@dataclass(frozen=True)
class CostConfig:
    """Execution costs: statutory schedule lives in nse_engine.costs."""

    max_participation: float = 0.05
    spread_floor_bps: float = 3.0
    impact_coefficient_bps: float = 25.0
    adv_lookback_days: int = 20
    dp_charge_inr: float = 15.93
    # Whose statutory charges: "NSE" (STT, stamp duty, exchange and SEBI fees, GST, DP charge) or
    # "US" (SEC and FINRA fees on sells), tracker US4.
    market: str = "NSE"
    # The broker's commission on each order, as a fraction of its value with any GST, and its cap per
    # order in the market's currency (0 = no cap).  Zerodha charges nothing for delivery; Vested and
    # INDmoney charge 0.15-0.3% (tracker US3, us_engine.costs.BROKERS).
    commission_rate: float = 0.0
    commission_cap: float = 0.0
    # A stop touched during the day sells this far below its level, never below the day's low nor live's GTT
    # limit: a resting stop sells into a falling bid (Taleb, Dynamic Hedging ch. 4 and 19, tracker DH1).
    # 0 fills at the stop, as every recorded run did; a gap through the stop fills at the open either way.
    stop_slippage_bps: float = 0.0


#: ``EngineConfig.cash_yield_annual``'s only value: unused since cost model 4, kept so hashes stand (IC1, IC2).
LEGACY_CASH_YIELD = 0.06

_INT, _NUM = "int", "num"
#: Values no configuration can mean (tracker QP1): a window, count, share or cost outside these refuses the whole
#: configuration before a backtest runs or a trial is recorded (a stop multiple of -1 stops every name at once, a
#: target of 0 positions holds nothing, and either would still count in N).  (group, field): (kind, low, high,
#: low allowed, high allowed), None = no bound on that side.  0 stays allowed where the field documents it as "off".
RANGES: Dict[Tuple[str, str], Tuple[str, Optional[float], Optional[float], bool, bool]] = {
    ("universe", "top_n_liquid"): (_INT, 1, None, True, True),
    ("universe", "min_history_days"): (_INT, 0, None, True, True),
    ("universe", "min_price_inr"): (_NUM, 0, None, True, True),
    ("universe", "min_median_value_inr"): (_NUM, 0, None, True, True),
    ("universe", "liquidity_lookback_days"): (_INT, 1, None, True, True),
    ("universe", "refresh_every_n_days"): (_INT, 1, None, True, True),
    ("universe", "history_window_days"): (_INT, 0, None, True, True),
    ("signals", "momentum_lookback"): (_INT, 1, None, True, True),
    ("signals", "momentum_skip"): (_INT, 0, None, True, True),
    ("signals", "low_vol_lookback"): (_INT, 2, None, True, True),
    ("signals", "vol_span"): (_INT, 1, None, True, True),
    ("signals", "forecast_cap"): (_NUM, 0, None, False, True),
    ("signals", "target_abs_forecast"): (_NUM, 0, None, False, True),
    ("signals", "normalizer_min_obs"): (_INT, 1, None, True, True),
    ("signals", "fdm_cap"): (_NUM, 1, None, True, True),
    ("signals", "fdm_lookback_days"): (_INT, 1, None, True, True),
    ("signals", "fdm_refresh_every_n_days"): (_INT, 1, None, True, True),
    ("signals", "normalizer_window_days"): (_INT, 0, None, True, True),
    ("signals", "ewm_memory_spans"): (_INT, 0, None, True, True),
    ("signals", "delivery_lookback"): (_INT, 1, None, True, True),
    ("signals", "residual_momentum_months"): (_INT, 1, None, True, True),
    ("signals", "residual_momentum_window"): (_INT, 1, None, True, True),
    ("signals", "high_lookback"): (_INT, 1, None, True, True),
    ("signals", "beta_lookback"): (_INT, 2, None, True, True),
    ("portfolio", "target_positions"): (_INT, 1, None, True, True),
    ("portfolio", "max_positions"): (_INT, 1, None, True, True),
    ("portfolio", "exit_rank"): (_INT, 1, None, True, True),
    ("portfolio", "max_weight"): (_NUM, 0, 1, False, True),
    ("portfolio", "rebalance_every_n_days"): (_INT, 1, None, True, True),
    ("portfolio", "no_trade_buffer"): (_NUM, 0, None, True, True),
    ("portfolio", "min_trade_value_inr"): (_NUM, 0, None, True, True),
    ("portfolio", "sector_cap"): (_NUM, 0, 1, True, True),        # None or 0: no sector cap (portfolio.capped_weights)
    ("portfolio", "stop_atr_multiple"): (_NUM, 0, None, False, True),
    ("portfolio", "atr_lookback"): (_INT, 1, None, True, True),
    ("portfolio", "stop_cooldown_days"): (_INT, 0, None, True, True),
    ("portfolio", "vol_lookback_days"): (_INT, 2, None, True, True),
    ("regime", "trend_ma_days"): (_INT, 1, None, True, True),
    ("regime", "breadth_ma_days"): (_INT, 1, None, True, True),
    ("regime", "breadth_risk_on"): (_NUM, 0, 1, True, True),
    ("regime", "breadth_risk_off"): (_NUM, 0, 1, True, True),
    ("regime", "vix_elevated"): (_NUM, 0, None, False, True),
    ("regime", "vix_extreme"): (_NUM, 0, None, False, True),
    ("regime", "confirm_days"): (_INT, 1, None, True, True),
    ("regime", "scale_risk_on"): (_NUM, 0, None, True, True),
    ("regime", "scale_neutral"): (_NUM, 0, None, True, True),
    ("regime", "scale_risk_off"): (_NUM, 0, None, True, True),
    ("regime", "crash_drawdown"): (_NUM, 0, 1, False, False),
    ("regime", "crash_high_days"): (_INT, 1, None, True, True),
    ("regime", "reentry_ma_days"): (_INT, 1, None, True, True),
    ("sleeves", "trend_ma_days"): (_INT, 1, None, True, True),
    ("sleeves", "min_history_days"): (_INT, 0, None, True, True),
    ("sleeves", "trend_confirm_days"): (_INT, 1, None, True, True),
    ("allocator", "core_risk_share"): (_NUM, 0, 1, True, True),
    ("allocator", "core_risk_share_min"): (_NUM, 0, 1, True, True),
    ("allocator", "core_risk_share_max"): (_NUM, 0, 1, True, True),
    ("allocator", "max_gross"): (_NUM, 0, None, False, True),
    ("allocator", "vol_lookback_days"): (_INT, 2, None, True, True),
    ("allocator", "target_vol_annual"): (_NUM, 0, None, True, True),
    ("allocator", "vol_target_min_scale"): (_NUM, 0, 1, False, True),
    ("drawdown", "halt_dd"): (_NUM, 0, 1, False, False),
    ("drawdown", "half_dd"): (_NUM, 0, 1, False, False),
    ("drawdown", "risk_off_dd"): (_NUM, 0, 1, False, False),
    ("drawdown", "half_scale"): (_NUM, 0, 1, True, True),
    ("drawdown", "rearm_sessions"): (_INT, 1, None, True, True),
    ("costs", "max_participation"): (_NUM, 0, 1, False, True),
    ("costs", "spread_floor_bps"): (_NUM, 0, None, True, True),
    ("costs", "impact_coefficient_bps"): (_NUM, 0, None, True, True),
    ("costs", "adv_lookback_days"): (_INT, 1, None, True, True),
    ("costs", "dp_charge_inr"): (_NUM, 0, None, True, True),
    ("costs", "commission_rate"): (_NUM, 0, None, True, True),
    ("costs", "commission_cap"): (_NUM, 0, None, True, True),
    ("costs", "stop_slippage_bps"): (_NUM, 0, 10_000, True, False),
}
#: Fields where None means "off".
NONE_MEANS_OFF = frozenset({("portfolio", "sector_cap")})


def _range_problem(name: str, value: Any, bound: Tuple[str, Optional[float], Optional[float], bool, bool]) -> str:
    kind, low, high, low_ok, high_ok = bound
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        return f"{name}={value!r} is not a finite number"
    v = float(value)
    if kind == _INT and not v.is_integer():
        return f"{name}={value!r} is not a whole number"
    if low is not None and (v < low or (v == low and not low_ok)):
        return f"{name}={value!r} is below its {'minimum' if low_ok else 'exclusive minimum'} {low:g}"
    if high is not None and (v > high or (v == high and not high_ok)):
        return f"{name}={value!r} is above its {'maximum' if high_ok else 'exclusive maximum'} {high:g}"
    return ""


def range_problems(cfg: "EngineConfig") -> List[str]:
    """Every value of ``cfg`` outside ``RANGES``, the EWMAC pairs (1 <= fast < slow) and the starting capital."""
    out = []
    for (group, key), bound in RANGES.items():
        value = getattr(getattr(cfg, group), key)
        if value is None and (group, key) in NONE_MEANS_OFF:
            continue
        problem = _range_problem(f"{group}.{key}", value, bound)
        if problem:
            out.append(problem)
    for name in ("fast_ewmac", "slow_ewmac"):
        for pair in getattr(cfg.signals, name):
            if len(pair) != 2 or _range_problem("span", pair[0], RANGES[("signals", "vol_span")]) \
                    or not (isinstance(pair[1], numbers.Real) and pair[0] < pair[1]):
                out.append(f"signals.{name} pair {pair!r} needs whole spans with 1 <= fast < slow")
    if isinstance(cfg.initial_capital, bool) or not isinstance(cfg.initial_capital, numbers.Real) \
            or not math.isfinite(float(cfg.initial_capital)) or cfg.initial_capital <= 0:
        out.append(f"initial_capital={cfg.initial_capital!r} must be a positive finite amount")
    return out


@dataclass(frozen=True)
class EngineConfig:
    start: str = "2013-01-01"
    end: str = "2025-12-31"
    initial_capital: float = 500_000.0
    # Ignored since cost model 4 (idle cash earns costs.IDLE_CASH_YIELD_ANNUAL: nothing, as
    # in a Kite account); kept at its legacy value so every recorded config hash stands.
    cash_yield_annual: float = LEGACY_CASH_YIELD
    risk_free_annual: float = 0.065
    runs_dir: str = "data/nse_engine/runs"
    data: DataConfig = field(default_factory=DataConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    sleeves: SleeveConfig = field(default_factory=SleeveConfig)
    allocator: AllocatorConfig = field(default_factory=AllocatorConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    drawdown: DrawdownConfig = field(default_factory=DrawdownConfig)

    def __post_init__(self) -> None:
        # IC2: ignored since cost model 4, yet hashed: another value would record a duplicate trial (the same
        # returns under a new hash), which inflates N for PBO and the deflated Sharpe.
        if self.cash_yield_annual != LEGACY_CASH_YIELD:
            raise ValueError(f"cash_yield_annual is ignored since cost model 4 (idle cash earns nothing, IC1) and "
                             f"stays {LEGACY_CASH_YIELD} so config hashes stand: another value would record a "
                             f"duplicate trial")
        problems = range_problems(self)
        if problems:
            raise ValueError("configuration refused (QP1): " + "; ".join(problems))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)

    def config_hash(self) -> str:
        """Hash of everything that affects results (dates and paths excluded).

        Fields added after the registry existed are left out of the hash while
        they hold their legacy value (``HASH_NEUTRAL_DEFAULTS``), so a
        configuration evaluated before the field existed keeps its hash: the
        deployed ``679cbd0c`` stays ``679cbd0c`` and PBO/DSR keep counting it as
        one configuration. A non-legacy value changes results and the hash.
        """
        d = self.to_dict()
        for k in ("start", "end", "runs_dir"):
            d.pop(k, None)
        d.get("data", {}).pop("store_dir", None)
        for (group, key), legacy in HASH_NEUTRAL_DEFAULTS.items():
            if _to_tuple(d.get(group, {}).get(key, legacy)) == legacy:   # a JSON list is the same value as a tuple
                d[group].pop(key, None)
        # A group whose every field is hash-neutral at its legacy value did not
        # exist when the registry started; an empty dict would still change the digest.
        for group in [g for g, v in d.items() if isinstance(v, dict) and not v]:
            d.pop(group)
        blob = json.dumps(d, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def anchor_independent(self) -> bool:
        """True when every schedule and filter is calendar-anchored / finite-memory."""
        return bool(
            self.signals.normalizer_window_days > 0
            and self.signals.ewm_memory_spans > 0
            and self.signals.calendar_schedule
            and self.portfolio.calendar_schedule
            and self.universe.calendar_schedule
            and self.universe.history_window_days > 0
        )

    def required_warmup_days(self) -> int:
        """Rows of data needed before ``start`` for results not to depend on the load start.

        Only meaningful for an anchor-independent configuration; with legacy
        expanding normalisers no warm-up length is enough.
        """
        sig = self.signals
        # The chain behind one combined forecast: the raw rule needs its EWM
        # memory (or the momentum lookback); the rule normaliser pools raw values
        # over the previous window, each needing that memory; the group-level
        # normaliser pools again; the FDM pools normalised group forecasts over
        # its lookback. Stages add, they do not overlap.
        active = {g for g, w in sig.group_weights if w}
        # New groups count only when used, so existing configurations keep their warm-up.
        extra = [lookback for group, lookback in (
            ("residual_momentum", (sig.residual_momentum_months + 1) * 23),
            ("near_high", sig.high_lookback),
            ("low_beta", sig.beta_lookback)) if group in active]
        rule_memory = max(sig.ewm_memory_spans * sig.max_span(),
                          sig.momentum_lookback + sig.momentum_skip, sig.low_vol_lookback,
                          sig.delivery_lookback, *extra)
        forecast_chain = (rule_memory + 2 * sig.normalizer_window_days + sig.fdm_lookback_days
                          + sig.normalizer_min_obs)
        return max(
            forecast_chain,
            self.universe.history_window_days or self.universe.min_history_days,
            self.universe.liquidity_lookback_days,
            self.regime.trend_ma_days, self.regime.breadth_ma_days,
            self.sleeves.trend_ma_days, self.sleeves.min_history_days,
            self.costs.adv_lookback_days, self.portfolio.vol_lookback_days,
        )

    def replace(self, **changes: Any) -> "EngineConfig":
        """Return a copy with top-level or dotted-path overrides.

        >>> EngineConfig().replace(**{"portfolio.target_positions": 25})
        """
        return _replace_path(self, changes)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EngineConfig":
        return _from_dict(cls, d)


def _from_dict(cls, d: Dict[str, Any]):
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        value = d[f.name]
        default = f.default if f.default_factory is MISSING else f.default_factory()  # type: ignore[misc]
        if is_dataclass(default) and isinstance(value, dict):
            value = _from_dict(type(default), value)
        elif isinstance(value, list):
            value = _to_tuple(value)
        kwargs[f.name] = value
    return cls(**kwargs)


def _to_tuple(value):
    if isinstance(value, list):
        return tuple(_to_tuple(v) for v in value)
    return value


def _replace_path(obj, changes: Dict[str, Any]):
    from dataclasses import replace

    nested: Dict[str, Dict[str, Any]] = {}
    top: Dict[str, Any] = {}
    for key, value in changes.items():
        head, _, rest = key.partition(".")
        if rest:
            nested.setdefault(head, {})[rest] = value
        else:
            top[head] = value
    for head, sub in nested.items():
        top[head] = _replace_path(getattr(obj, head), sub)
    return replace(obj, **top)
