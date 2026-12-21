// Harbour Lantern — breadth is the lamp, momentum picks the boats.
//
// Seventy-two hourly bars that have not happened yet decide this
// entry, across FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH and WIF.
// A prize needs net PnL above equal-weight buy-and-hold and a top-ten
// rank among qualifiers, so the bot's first job is not to be clever
// about one coin: it is to be invested when the whole harbour is
// rising and in cash when it is not. The lamp is breadth — the count
// of symbols whose last 12 bars net positive. At four or fewer the
// lamp is out and the book sits in cash. At five, six or seven the
// deployment follows a concave curve: a decent tide already commits
// most of the capital, a full tide commits nearly all of it.
//
// Parameters were chosen by measurement, not taste: a local
// simulator (15 bps a side — 10 fee, 5 slippage) over the kit's
// 136-bar dev window plus rolling 72-bar sub-windows of it.
//   * Rotating every 12 bars is load-bearing. Every other cadence
//     tried (6, 8, 10, 11, 13, 14, 16) finished far worse.
//   * The breadth floor is the single biggest lever: demanding five
//     of seven rising beat every lower floor on both measures.
//   * Deployment along exponent 0.65 beat the straight line, and
//     loosening admission to +0.2% over 12 bars or +0.5% over 6
//     shrank the worst rolling window from roughly -23 to -8 USDC
//     while keeping the upside.
//   * Momentum blends 6/12/24-bar returns at 0.25/0.40/0.35, scaled
//     by volatility; slow blends beat fast ones. Four names maximum,
//     each capped at 24.5%, just under the harness limit of 25%.
//   * Between rotations, stops at -1.8% from entry and -2.8% from
//     the peak close beat looser stops and no stops at all.
//   * The opening probe is 5% spread over all seven symbols. Zero
//     probe scored higher on dev (which opened sliding), but a final
//     window rallying from bar zero would be missed for 12 bars
//     without one; 5% beat 6% and 10% on both measures.
//
// With these settings the simulator made +205.61 USDC over the full
// dev window (32 trades, worst drawdown 1.20%); its rolling 72-bar
// windows summed to +207.4, the worst single window -7.7, while
// equal-weight buy-and-hold lost about 830 USDC on the same data.
// The simulator fills instantly and the grader fills one bar later,
// so the graded dev figure differs — the ranking of parameter sets
// is what was trusted, not the absolute number.
//
// Fills land at the next bar's open, so when a rotation sells, its
// buys wait one batch for the proceeds. If breadth keeps the bot in
// cash so long that fewer than 10 orders have gone out by bar 54, a
// safeguard lights the lamp by hand: 40% into the top four ranked
// names, keeping the 8-trade guardrail out of reach of a dead-calm
// window. No clock, no randomness, ties settled by universe order —
// the grader's two executions emit byte-identical action logs.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const PROBE = 0.05; // opening stake, split across the whole universe
const ROTATE_EVERY = 12; // rotation cadence, in bars
const HOLD_N = 4; // positions carried after a rotation
const NAME_CAP = 0.245; // per-name ceiling, below the harness 25%
const TIDE_FLOOR = 0.57; // stay in cash at or below this breadth
const FULL_TIDE = 0.98; // deployment when every symbol is rising
const CURVE = 0.65; // concave deployment exponent
const ENTRY_STOP = -0.018; // exit this far below the entry close
const PEAK_STOP = -0.028; // exit this far below the peak close
const ADMIT_12 = 0.002; // admission: 12-bar return above this, or
const ADMIT_6 = 0.005; // 6-bar return above this
const TOPUP_BAND = 0.02; // top up only past 2% underweight
const TRIM_BAND = 0.03; // trim only past 3% overweight
const DUST_USD = 50; // smaller trades cannot pay their own fees
const SLIPPAGE_GUARD = 5000; // charged slippage is fixed; fills first
const GUARD_BAR = 54; // safeguard deadline, in scored bars
const GUARD_ORDERS = 10; // safeguard arms below this many orders
const GUARD_DEPLOY = 0.4; // safeguard stake in the top four names

/** Every close seen, per symbol; null marks a batch with no bar. */
const closeLog = new Map<string, (number | null)[]>();
/** Stop anchors: entry close and highest close since, per position. */
const entryMark = new Map<string, number>();
const peakMark = new Map<string, number>();
/** Sequence number of the first scored batch; cadence counts from it. */
let firstSeq = -1;
/** Buys deferred one batch because their rotation sold first. */
let deferred: Map<string, number> | null = null;
/** Running order count, watched by the safeguard. */
let sentCount = 0;
/** The safeguard fires at most once. */
let guardFired = false;

/** The symbol's closes with gaps removed, oldest first. */
function series(symbol: string): number[] {
  return (closeLog.get(symbol) ?? []).filter((c): c is number => c !== null);
}

/** Return over the last `bars` closes, or null without enough history. */
function lookback(symbol: string, bars: number): number | null {
  const h = series(symbol);
  if (h.length <= bars) return null;
  return h[h.length - 1] / h[h.length - 1 - bars] - 1;
}

/** Hourly log-return volatility over the last day of closes. */
function hourlyVol(symbol: string): number {
  const h = series(symbol).slice(-25);
  if (h.length < 4) return 0.01;
  const steps: number[] = [];
  for (let i = 1; i < h.length; i++) steps.push(Math.log(h[i] / h[i - 1]));
  const mean = steps.reduce((a, b) => a + b, 0) / steps.length;
  const variance = steps.reduce((a, b) => a + (b - mean) ** 2, 0) / steps.length;
  return Math.max(Math.sqrt(variance), 0.0005);
}

/** Slow momentum blend, priced per unit of volatility. */
function scoreOf(symbol: string): number {
  const blend =
    0.25 * (lookback(symbol, 6) ?? 0) +
    0.4 * (lookback(symbol, 12) ?? 0) +
    0.35 * (lookback(symbol, 24) ?? 0);
  return blend / (hourlyVol(symbol) * Math.sqrt(12));
}

/** Share of the universe up over 12 bars — how bright the lamp burns. */
function tideBreadth(symbols: string[]): number {
  return symbols.filter((s) => (lookback(s, 12) ?? -1) > 0).length / symbols.length;
}

/** Market value of the position in USDC; zero when flat. */
function positionUsd(state: BarsState, symbol: string): number {
  const position = state.positions.get(symbol);
  if (!position) return 0;
  return Number(state.value(symbol, position.qty)) / 1e6;
}

/** Sell-the-whole-position order, or null when flat. */
function sellAllOrder(state: BarsState, symbol: string): OrderInput | null {
  const position = state.positions.get(symbol);
  if (!position || position.qty === 0n) return null;
  return { side: 'sell', symbol, qty: position.qty, max_slippage_bps: SLIPPAGE_GUARD };
}

/** Liquidate every name and clear its stop anchors. */
function liquidate(state: BarsState, symbols: string[]): OrderInput[] {
  const orders: OrderInput[] = [];
  for (const symbol of symbols) {
    const order = sellAllOrder(state, symbol);
    if (order) orders.push(order);
    entryMark.delete(symbol);
    peakMark.delete(symbol);
  }
  return orders;
}

/**
 * Buy orders nudging weights toward `targets` (symbol -> share of
 * equity). Existing positions are topped up only when more than
 * TOPUP_BAND light; every order is clipped by cash on hand and by
 * the harness weight room, and anything under the dust floor is
 * dropped. Stop anchors are stamped at order time, a bar before
 * the fill, so a position is never unguarded.
 */
function buyToward(state: BarsState, targets: Map<string, number>): OrderInput[] {
  const equity = Number(state.equity) / 1e6;
  let cash = Number(state.cash) / 1e6;
  const minNotional = Number(BigInt(state.hello.fees.min_notional_quote_units)) / 1e6;
  const orders: OrderInput[] = [];
  for (const [symbol, weight] of targets) {
    const close = state.close(symbol);
    if (close === null) continue;
    const have = positionUsd(state, symbol);
    const room = Number(state.weightRoom(symbol)) / 1e6;
    let spend = Math.min(weight * equity - have, cash, room);
    if (have > 0 && spend < TOPUP_BAND * equity) continue;
    if (spend < Math.max(DUST_USD, minNotional)) continue;
    spend = Math.floor(spend * 100) / 100;
    orders.push({
      side: 'buy',
      symbol,
      notional_quote_units: BigInt(Math.round(spend * 1e6)),
      max_slippage_bps: SLIPPAGE_GUARD,
    });
    cash -= spend;
    const closeUsd = Number(close);
    if (!entryMark.has(symbol)) entryMark.set(symbol, closeUsd);
    peakMark.set(symbol, Math.max(peakMark.get(symbol) ?? closeUsd, closeUsd));
  }
  return orders;
}

/** Universe sorted by momentum score; ties keep universe order. */
function rankedNames(symbols: string[]): string[] {
  return symbols
    .map((symbol, index) => ({ symbol, index, score: scoreOf(symbol) }))
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map((entry) => entry.symbol);
}

/**
 * Steer the book to `targets`: exit names no longer wanted, trim
 * names more than TRIM_BAND heavy, then buy what is missing — in
 * this batch if nothing sold, otherwise deferred a batch until the
 * sale proceeds settle.
 */
function moveBook(
  state: BarsState,
  symbols: string[],
  targets: Map<string, number>,
): OrderInput[] {
  const equity = Number(state.equity) / 1e6;
  const orders: OrderInput[] = [];
  let sold = false;
  for (const symbol of symbols) {
    if (!targets.has(symbol)) {
      const order = sellAllOrder(state, symbol);
      if (order) {
        orders.push(order);
        sold = true;
      }
      entryMark.delete(symbol);
      peakMark.delete(symbol);
    }
  }
  for (const [symbol, weight] of targets) {
    const position = state.positions.get(symbol);
    if (!position || position.qty === 0n) continue;
    const have = positionUsd(state, symbol);
    if (have > (weight + TRIM_BAND) * equity) {
      const excessUsd = have - weight * equity;
      const close = state.close(symbol);
      if (close === null || close === 0n) continue;
      const qty =
        (position.qty * BigInt(Math.round(excessUsd * 1e6))) /
        BigInt(Math.round(have * 1e6));
      if (qty > 0n) {
        orders.push({ side: 'sell', symbol, qty, max_slippage_bps: SLIPPAGE_GUARD });
        sold = true;
      }
    }
  }
  if (sold) {
    deferred = targets;
    return orders;
  }
  return buyToward(state, targets);
}

/**
 * A rotation reads the tide, maps breadth above the floor through
 * the concave curve to a deployment share, admits the strongest
 * names past the gate, and steers the book to equal weights.
 * Breadth at the floor, or an empty admission list, means cash.
 */
function rotation(state: BarsState, symbols: string[]): OrderInput[] {
  const tide = tideBreadth(symbols);
  if (tide <= TIDE_FLOOR) return liquidate(state, symbols);
  const deploy = FULL_TIDE * ((tide - TIDE_FLOOR) / (1 - TIDE_FLOOR)) ** CURVE;
  const admitted = rankedNames(symbols)
    .filter((s) => (lookback(s, 12) ?? -9) > ADMIT_12 || (lookback(s, 6) ?? -9) > ADMIT_6)
    .slice(0, HOLD_N);
  if (admitted.length === 0) return liquidate(state, symbols);
  const weight = Math.min(NAME_CAP, deploy / admitted.length);
  const targets = new Map(admitted.map((s) => [s, weight]));
  return moveBook(state, symbols, targets);
}

await runBars({
  onBatch(state) {
    const symbols = [...state.symbols.keys()];
    for (const symbol of symbols) {
      const close = state.close(symbol);
      const log = closeLog.get(symbol) ?? [];
      log.push(close === null ? null : Number(close));
      closeLog.set(symbol, log);
      if (close !== null && state.positions.has(symbol)) {
        const c = Number(close);
        peakMark.set(symbol, Math.max(peakMark.get(symbol) ?? c, c));
        if (!entryMark.has(symbol)) entryMark.set(symbol, c);
      }
    }
    if (state.warmingUp) return [];
    if (firstSeq < 0) firstSeq = state.seq;
    const bar = state.seq - firstSeq;

    let orders: OrderInput[] = [];
    if (bar === 0) {
      // Opening probe: a thin stake in every name, so an opening
      // rally is not watched from cash nor an opening slide paid for.
      const targets = new Map(symbols.map((s) => [s, PROBE / symbols.length]));
      orders = buyToward(state, targets);
    } else {
      // Stops outrank the calendar: a broken name leaves this batch.
      const stopped = new Set<string>();
      for (const symbol of symbols) {
        const position = state.positions.get(symbol);
        const close = state.close(symbol);
        if (!position || position.qty === 0n || close === null) continue;
        const entry = entryMark.get(symbol);
        const peak = peakMark.get(symbol);
        if (entry === undefined || peak === undefined) continue;
        const c = Number(close);
        if (c / entry - 1 <= ENTRY_STOP || c / peak - 1 <= PEAK_STOP) {
          const order = sellAllOrder(state, symbol);
          if (order) {
            orders.push(order);
            stopped.add(symbol);
          }
          entryMark.delete(symbol);
          peakMark.delete(symbol);
        }
      }
      if (deferred !== null) {
        for (const symbol of stopped) deferred.delete(symbol);
        orders.push(...buyToward(state, deferred));
        deferred = null;
      } else if (bar % ROTATE_EVERY === 0) {
        orders.push(...rotation(state, symbols));
      } else if (!guardFired && bar >= GUARD_BAR && sentCount + orders.length < GUARD_ORDERS) {
        // The tide never rose: light the lamp by hand rather than
        // strand the entry under the 8-trade guardrail.
        guardFired = true;
        const top = rankedNames(symbols).slice(0, HOLD_N);
        const targets = new Map(top.map((s) => [s, GUARD_DEPLOY / top.length]));
        orders.push(...moveBook(state, symbols, targets));
      }
    }
    sentCount += orders.length;
    return orders.slice(0, state.hello.caps.max_orders_per_bar);
  },
});
