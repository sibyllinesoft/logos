# P0 ECE Configuration Fixes - Implementation Summary

## Problem Statement

The canary V2 system was experiencing immediate aborts due to three critical ECE (Error Calibration Engine) configuration errors:

1. **Baseline-slice filter issue**: ECE violation triggered on A1 episode when `baseline_slice_only:true` should only check A0
2. **Consecutive logic issue**: System aborted on first breach instead of waiting for 2 consecutive breaches  
3. **ECE during ramp issue**: ECE checks were active during conservative ramp when they should be disabled

## P0 Fixes Implemented

### Fix #1: Baseline-slice Filter
**Problem**: ECE evaluator didn't properly filter on `arm=='A0'` **and** `conservative_ramp==true` when `baseline_slice_only:true`

**Solution**: 
- Modified `SafetyMonitor.check_ece_violations()` to properly filter episodes
- Only evaluate A0 episodes during conservative ramp when `baseline_slice_only=True`
- Added logging: `ece_window_skipped: {arm, reason}` for skipped episodes
- Added assertion: in first ramp window, total evaluated episodes ≡ A0 count

**Code Changes**:
```python
# P0 Fix #1: Baseline-slice filter - only check A0 when baseline_slice_only=True
if baseline_slice_only and conservative_ramp_active and arm != 'A0':
    # Log that ECE window was skipped for non-A0 arm during ramp
    logging.getLogger("CanaryBandit").info(
        f"ece_window_skipped: {{arm: {arm}, reason: 'baseline_slice_only_A0_required'}}"
    )
    return False
```

### Fix #2: Consecutive Logic with Streak Counter
**Problem**: Used time-based violation counting instead of proper consecutive streak counter

**Solution**:
- Implemented per-slice **streak counter** with proper windowing
- `breach_streak ← breach_streak+1 if ECE>τ else 0`
- `abort iff breach_streak≥2` 
- Streak resets to 0 on any non-breach

**Code Changes**:
```python
# P0 Fix #2: Consecutive logic with proper streak counter
if ece_bin > self.config.ece_threshold:
    self.ece_breach_streak += 1
    should_abort = self.ece_breach_streak >= self.config.ece_consecutive_breaches
    return should_abort
else:
    # Reset streak on non-breach
    self.ece_breach_streak = 0
    return False
```

**Unit Test**: Validates sequence `[fail, pass, fail, fail] → abort only on the last two`

### Fix #3: ECE Disabled During Ramp
**Problem**: ECE checks were active during conservative ramp period

**Solution**:
- Set `ece.enabled=false` while `conservative_ramp==true`
- ECE re-enabled automatically after 10-minute ramp window
- Keep **dominance**, **memory**, and **oscillation** SLOs active during ramp

**Code Changes**:
```python
# P0 Fix #3: ECE disabled during conservative ramp
if not ece_enabled or (conservative_ramp_active and not ece_enabled):
    if conservative_ramp_active:
        logging.getLogger("CanaryBandit").info(
            f"ece_window_skipped: {{arm: {arm}, reason: 'conservative_ramp_active'}}"
        )
    self.ece_breach_streak = 0  # Reset streak when ECE disabled
    return False
```

## Configuration Updates

Updated `configs/v9_canary_v2.yaml` to reflect P0 fixes:

```yaml
abort_predicates:
  ece_consecutive:
    baseline_slice_only: true      # P0 Fix #1
    disabled_during_ramp: true     # P0 Fix #3  
    streak_counter: true           # P0 Fix #2

conservative_ramp:
  p0_fixes:
    ece_disabled: true             # ECE disabled during ramp
    baseline_slice_filter: true    # Only A0 episodes during ramp
    episode_count_assertion: true  # Assert A0 count = total count
```

## Validation

Created comprehensive unit tests:

1. **`test_ece_consecutive_logic.py`**: Tests all three P0 fixes with synthetic data
2. **`validate_p0_fixes.py`**: Complete validation suite with 100% pass rate

### Test Results
```
🎉 ALL P0 FIXES VALIDATED SUCCESSFULLY!

The canary system now correctly implements:
  ✅ P0 Fix #1: Baseline-slice filter (A0 only during ramp)
  ✅ P0 Fix #2: Consecutive logic (streak counter with reset) 
  ✅ P0 Fix #3: ECE disabled during conservative ramp
```

## Impact

**Before Fixes**:
- Canary aborted immediately on A1 episode ECE violation during ramp
- Single ECE breach caused abort (should require 2 consecutive)
- ECE active during conservative ramp (should be disabled)

**After Fixes**:
- ECE only evaluates A0 episodes during ramp when `baseline_slice_only=True`
- Requires 2 **consecutive** breaches to abort (resets streak on pass)
- ECE completely disabled during 10-minute conservative ramp windows
- Proper logging and assertions for debugging

The configuration logic errors that caused immediate canary termination have been resolved. The canary system should now behave deterministically according to the TODO.md specification.

## Files Modified

1. **`scripts/canary_bandit.py`**: Core ECE logic fixes in `SafetyMonitor` class
2. **`configs/v9_canary_v2.yaml`**: Configuration updates reflecting P0 fixes  
3. **`scripts/test_ece_consecutive_logic.py`**: Unit tests for ECE logic
4. **`scripts/validate_p0_fixes.py`**: Comprehensive validation suite

## Next Steps

With P0 fixes complete, the TODO.md recommends:
1. Run **offline CUPED validation** on baseline data
2. **Dry-run** canary control loop on 5-min trace
3. Relaunch **Canary V2** with ECE disabled for first 10 minutes of each traffic step