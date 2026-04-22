# Phase 2 Project Management Rules

**Philosophy**: Protect against breaking working code, wasting time on dead ends, and getting stuck debugging.

---

## Rule 1: Dead End Log (Decision Journal)

**Location**: `docs/decisions.md`

**Frequency**: Update EVERY DAY after any experiment, feature test, or architectural decision.

**Template**:
```markdown
## YYYY-MM-DD: [Feature/Decision Name]
**What**: [What did you try/build?]
**Why**: [What problem were you solving?]
**Result**: [What happened? Numbers, observations, errors]
**Decision**: [KEEP / DROP / PENDING]
**Time saved/wasted**: [Estimate]
**Next action**: [If PENDING, what's the next test? If DROP, what's the alternative?]
```

**Example Entry**:
```markdown
## 2025-01-07: Parkinson Volatility Estimator
**What**: Added Parkinson vol formula: sqrt((1/(4*ln(2))) * (ln(high/low))^2)
**Why**: Thought intraday range-based vol might be less noisy than realized vol
**Result**: 
  - Correlation with realized_vol_20d = 0.96
  - Feature selection MI score = 0.03 (low)
  - Ablation: dropping it cost 0.2% accuracy (negligible)
**Decision**: DROP
**Time saved by testing first**: ~2 hours (didn't productionize useless feature)
**Next action**: Stick with realized_vol only for Vol Regime LSTM
```

**Critical Rule**: If you test a feature and it fails, DOCUMENT IT IMMEDIATELY. Don't let yourself forget and re-test it in Week 6.

---

## Rule 2: Prototype in Notebooks, Productionize in Scripts

**Workflow**:

1. **Explore in `notebooks/`**:
   - Load small sample (1 asset, 30 days)
   - Try feature calculation
   - Visualize distribution
   - Check correlation with existing features
   - If correlation > 0.9 OR MI < 0.05 → STOP, log in decisions.md

2. **If feature passes notebook test**:
   - Move to `src/` module
   - Add assertions
   - Write unit test
   - Run on full data

**Example** (`notebooks/02_test_parkinson_vol.ipynb`):
```python
# Cell 1: Load sample
df = pd.read_parquet("data/aggregates/BTC-USDT_daily.parquet").head(100)

# Cell 2: Calculate feature
df['parkinson_vol'] = np.sqrt((1/(4*np.log(2))) * (np.log(df['high']/df['low']))**2)

# Cell 3: Check correlation
print(df[['realized_vol_20d', 'parkinson_vol']].corr())
# → 0.96 correlation? STOP HERE. Log it. Don't productionize.

# Cell 4: If passed, write src/data/features.py
# Only do this if correlation < 0.9
```

**Critical Rule**: NEVER write production code for a feature until you've tested it in a notebook first.

---

## Rule 3: Unit Tests (Data Contracts)

**What to test**: Not every function. Just **data assumptions**.

**Location**: `tests/test_*.py`

**Run before every commit**:
```bash
pytest tests/ -v
```

**Test Template** (`tests/test_aggregate.py`):
```python
import pytest
import pandas as pd
from src.data.aggregate import aggregate_to_daily

def test_ohlc_consistency():
    """OHLC values must satisfy: high >= close, low <= close"""
    df = aggregate_to_daily("data/ohlcv/BTC-USDT", "2024-01-01", "2024-01-31")
    
    assert (df['high'] >= df['close']).all(), "Found high < close"
    assert (df['low'] <= df['close']).all(), "Found low > close"
    assert (df['high'] >= df['open']).all(), "Found high < open"
    assert (df['low'] <= df['open']).all(), "Found low > open"

def test_no_negative_values():
    """Prices and volume can't be negative"""
    df = aggregate_to_daily("data/ohlcv/BTC-USDT", "2024-01-01", "2024-01-31")
    
    assert (df['open'] > 0).all(), "Negative open price"
    assert (df['close'] > 0).all(), "Negative close price"
    assert (df['volume'] >= 0).all(), "Negative volume"

def test_no_missing_dates():
    """Aggregation shouldn't silently drop dates"""
    input_files = get_input_file_dates("data/ohlcv/BTC-USDT")
    df = aggregate_to_daily("data/ohlcv/BTC-USDT", "2024-01-01", "2024-01-31")
    
    output_dates = set(df['date'])
    missing = set(input_files) - output_dates
    
    assert len(missing) == 0, f"Missing {len(missing)} dates: {list(missing)[:5]}"
```

**Critical Rule**: If a bug would silently corrupt data (wrong aggregation, dropped dates, NaN propagation), write a test for it.

---

## Rule 4: Project Hygiene Checklist

**Before EVERY commit**, check:

```markdown
## Pre-Commit Checklist

- [ ] Script has docstring at top explaining what it does
- [ ] Functions have type hints (def func(x: pd.DataFrame) -> pd.DataFrame)
- [ ] At least 3 assertions checking input/output sanity
- [ ] Logging at INFO level (not print statements)
- [ ] Tested on small sample (1 asset, 30 days) before full run
- [ ] If new feature: logged in decisions.md with test results
- [ ] pytest tests/ passes
- [ ] Git commit message follows convention (feat:/fix:/data:)
```

**Before merging to `main`**, check:

```markdown
## Pre-Merge Checklist

- [ ] Feature works on validation data (2023), not just train (2020-2022)
- [ ] Decision logged in docs/decisions.md (why this feature?)
- [ ] Git tag created (git tag v0.X-feature-name)
- [ ] Can roll back to previous tag if this breaks
- [ ] Updated README.md if workflow changed
```

---

## Assertion Guidelines (Prevent Silent Bugs)

**Add assertions for**:

1. **Input assumptions**:
```python
def calculate_realized_vol(returns, window=20):
    assert len(returns) > window, f"Need >{window} returns"
    assert not returns.isnull().any(), "NaN in returns"
    # ... calculation
```

2. **Output sanity**:
```python
def calculate_realized_vol(returns, window=20):
    # ... calculation
    vol = returns.rolling(window).std()
    
    assert (vol >= 0).all(), "Negative vol"
    assert (vol < 5).all(), "Vol >500% suspicious"
    return vol
```

3. **Data contracts**:
```python
def aggregate_to_daily(df):
    # ... aggregation
    
    assert 'date' in result.columns, "Missing date column"
    assert len(result) > 0, "Empty output"
    assert not result['date'].duplicated().any(), "Duplicate dates"
    return result
```

**Critical Rule**: If you spend >30 minutes debugging something, add an assertion that would've caught it.

---

## Git Workflow (Version Control)

**Branch naming**:
```
feature/aggregate-daily
feature/vol-regime-lstm
fix/correlation-calculation
data/add-link-asset
```

**Commit message convention**:
```
feat: Daily OHLCV aggregation with validation
fix: Parkinson vol formula constant was wrong
data: Replace POL with LINK in universe
refactor: Extract feature calculation to separate module
test: Add OHLC consistency checks
docs: Update decisions.md with Parkinson vol rejection
```

**Tagging milestones**:
```bash
git tag v0.1-aggregation    # After aggregation works
git tag v0.2-features       # After feature engineering works
git tag v0.3-hmm-labels     # After regime labeling works
git tag v0.4-vol-lstm       # After vol regime model trains
# ... etc
```

**Critical Rule**: Never commit directly to `main`. Always work on a branch, test, then merge.

---

## Daily Workflow

```
09:00 - Review yesterday's decisions.md entries
09:30 - Start new feature in notebook (prototype)
11:00 - If feature passes tests → log decision → productionize
12:00 - Write unit test for new feature
14:00 - Run full pipeline on sample data
16:00 - If all tests pass → commit with checklist
17:00 - Update decisions.md with today's learnings
```

**End of day ritual**:
1. Open `docs/decisions.md`
2. Write one entry for EVERY experiment you ran today
3. Tag commits if you hit a milestone
4. Push to git

---

## What NOT To Do

❌ **Don't**: Spend >2 hours on a feature before testing it in a notebook  
✅ **Do**: 20-min notebook test → if it fails, log and move on

❌ **Don't**: Write production code without assertions  
✅ **Do**: Add 3-5 assertions per function (input/output sanity)

❌ **Don't**: Commit broken code "I'll fix it tomorrow"  
✅ **Do**: Only commit when `pytest tests/` passes

❌ **Don't**: Skip logging a failed experiment "I'll remember"  
✅ **Do**: Log EVERY experiment in decisions.md immediately

❌ **Don't**: Work directly on `main` branch  
✅ **Do**: Create feature branch, test, then merge

---

## Emergency Rollback

If something breaks and you don't know why:

```bash
# See recent commits
git log --oneline -10

# See tags
git tag

# Roll back to last working state
git checkout v0.3-hmm-labels

# Create new branch from there
git checkout -b fix/broken-feature

# Fix the issue, commit, merge back
```

**Critical Rule**: If you can't roll back to a working state in <2 minutes, you're not tagging enough milestones.

---

## Files to Create Today

```bash
mkdir -p docs
touch docs/decisions.md
touch RULES.md  # This file
touch tests/test_aggregate.py
```

**Start your first entry in `decisions.md` NOW**:
```markdown
# Phase 2 Engineering Decisions

## 2025-01-06: Project Structure Design
**What**: Designed folder structure for Phase 2
**Why**: Need systematic organization to reduce cognitive load
**Result**: Created schema/, src/, scripts/, notebooks/, tests/ structure
**Decision**: KEEP
**Next action**: Start with aggregate.py, prototype in notebook first
```

---

**These are YOUR rules. Follow them religiously. They're designed specifically for your three fears: breaking things, wasting time, debugging hell.**

**Commit to this: Every day, one entry in decisions.md. Every commit, checklist passes. Every feature, notebook first.**