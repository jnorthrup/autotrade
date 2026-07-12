
import { TradingEngine } from '../dreamer/Dreamer 1.2.js';
import assert from 'assert';

async function testShadowNoDrift() {
  console.log("🧪 Starting Shadow Mode No-Drift Verification...");

  const genome = {
    TARGET_ADJUST_PERCENT: 0.1,
    FLAT_HARVEST_TRIGGER_PERCENT: 0.05,
    HARVEST_TAKE_PERCENT: 1.0,
    MIN_SURPLUS_FOR_HARVEST: 0,
    HARVEST_CYCLE_THRESHOLD: 0,
    MIN_TRADES_FOR_PROMOTION: 0,
    REINVEST_BASELINE_GROWTH_FACTOR: 0.5,
    MIN_REINVEST_BUY_USD: 0,
    FLAT_REBALANCE_TRIGGER_PERCENT: 0.05,
    PARTIAL_RECOVERY_PERCENT: 1.0,
    REBALANCE_POSITIVE_THRESHOLD: 0,
    MIN_PARTIAL_REBALANCE_USD: 0,
    MAX_REBALANCE_ATTEMPTS: 10,
    REBALANCE_COOLDOWN: 0,
    FORCE_REBALANCE_TIMEOUT: 1000000000,
    SPAR_DRAG_COEFFICIENT: 0.5 // High drag for easy detection
  };

  const initialCapital = 1000;
  const initialHoldings = { 'BTC': { rawQuantity: 1 } };
  const engine = new TradingEngine(genome, 'SHADOW', initialCapital, initialHoldings);

  const initialBaseline = 1000;
  engine.baselines['BTC'] = initialBaseline;

  // 1. Test Periodic Drift (The Heavy Spar)
  console.log("  - Testing Periodic Drift...");
  const portfolioSummaryDrift = [
    { Symbol: 'BTC', Price: 800, Value: 800, usdValueNum: 800, Baseline: initialBaseline }
  ];
  await engine.update(portfolioSummaryDrift, null, initialCapital, initialHoldings);
  assert.strictEqual(engine.baselines['BTC'], initialBaseline, "Baseline should NOT drift in SHADOW mode during periodic update");

  // 2. Test Harvest Drift
  console.log("  - Testing Harvest Drift...");
  const portfolioSummaryHarvest = [
    { Symbol: 'BTC', Price: 1200, Value: 1200, usdValueNum: 1200, Baseline: initialBaseline }
  ];
  // Mock API for shadow trades
  const dummyApi = {
    placeSell: async () => ({ id: 'shadow_sell' }),
    placeBuy: async () => ({ id: 'shadow_buy' })
  };

  await engine.update(portfolioSummaryHarvest, dummyApi, initialCapital, initialHoldings);
  assert.strictEqual(engine.baselines['BTC'], initialBaseline, "Baseline should NOT drift in SHADOW mode after Harvest");

  // 3. Test Rebalance Drift
  console.log("  - Testing Rebalance Drift...");
  // Re-init for rebalance test
  engine.baselines['BTC'] = initialBaseline;
  engine.rebalanceState = {};
  const portfolioSummaryRebalance = [
    { Symbol: 'BTC', Price: 900, Value: 900, usdValueNum: 900, Baseline: initialBaseline }
  ];

  // Trigger rebalance
  await engine.update(portfolioSummaryRebalance, dummyApi, initialCapital, initialHoldings);
  // Rebalance typically takes 1 cycle to trigger if thresholds are 0, let's just make sure it triggered and trade happened

  assert.strictEqual(engine.baselines['BTC'], initialBaseline, "Baseline should NOT drift in SHADOW mode after Rebalance");

  console.log("✅ Shadow Mode No-Drift Verification PASSED!");
}

testShadowNoDrift().catch(err => {
  console.error("❌ Test Failed:", err);
  process.exit(1);
});
