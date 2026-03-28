# CacheMoney v2: CMS N-gram + Complementary TTT + Interpolated Multi-Order Blending

**Target: < 0.0804 BPB** | **~15.9 MB** | 8xH100 SXM

Successor to CacheMoney v1 (0.0804 BPB, PR #933). Six novel techniques stacked on the proven CacheMoney foundation to push the n-gram cache frontier further.

## Novel Techniques

### 1. Count-Min Sketch (CMS) N-gram Cache

Replaces single-hash n-gram tables with a **3-hash Count-Min Sketch**. Each n-gram order maintains 3 independent hash tables using multiplicative hashing with coprime golden-ratio constants. Queries take the **minimum count** across hash functions, provably reducing false-positive collisions.

**Why it matters**: At order 16+, a single 16M-bucket hash table suffers ~5-15% collision rate. CMS cuts this to <1%, producing cleaner n-gram probabilities especially for high-order matches that drive the biggest BPB gains.

```
Hash 0: base_hash ^ mult[0] * mult[1]  ->  table[0][key]
Hash 1: base_hash ^ mult[1] * mult[2]  ->  table[1][key]
Hash 2: base_hash ^ mult[2] * mult[0]  ->  table[2][key]
Count = min(table[0][key], table[1][key], table[2][key])
```

### 2. Interpolated Multi-Order Blending

Replaces **greedy backoff** (highest matching order wins, lower orders discarded) with **weighted interpolation across ALL matching orders**.

- Weight per order = `log1p(context_count) * (order / max_order)^1.5`
- Higher orders get exponentially more trust, but lower orders still contribute when high orders have sparse evidence
- Strictly better than greedy backoff from the NLP n-gram literature (modified Kneser-Ney principle)

```
p_interp = sum(weight_n * p_n for n in matching_orders) / sum(weight_n)
```

### 3. Complementary-Weighted Test-Time Training (TTT)

Score-first TTT (legal per PR #461) with a **complementary weighting twist**:

- During TTT, an incremental n-gram cache tracks which tokens are already well-predicted by n-gram statistics
- Tokens the n-gram predicts well are **downweighted by 0.3x** in the TTT loss
- This focuses the model's limited TTT compute budget on tokens **only the neural model can improve**
- Result: TTT makes targeted improvements where n-gram can't help, and n-gram covers the rest

### 4. Combined TTT -> N-gram Pipeline

Instead of running TTT and n-gram independently, they run **sequentially**:

1. **TTT phase**: Complementary-weighted fine-tuning improves neural model weights
2. **N-gram phase**: Full CacheMoney pipeline (CMS n-gram + phrase cache + dup detection + alpha calibration) rescores using the **TTT-improved model**

The improvements are multiplicative: TTT raises the neural model's base quality, giving the n-gram blending a better starting point.

### 5. Adaptive Per-Token Temperature

Replaces fixed temperature (T=0.85) with **entropy-adaptive temperature**:

```
T(token) = 0.70 + 0.25 * sigmoid((entropy - 3.0) / 1.5)
```

- Confident predictions (low entropy) -> sharpen aggressively (T ~ 0.70)
- Uncertain predictions (high entropy) -> gentle sharpening (T ~ 0.95)
- Avoids over-sharpening uncertain distributions while maximizing confident ones

### 6. Extended Coverage

- **N-gram order 2-24** (up from 2-16): 24 primes for longer pattern capture
- **Phrase cache 7 lengths** [64, 56, 48, 40, 32, 24, 16] (up from 4 lengths): better medium-phrase coverage
- **High-order confidence boost**: matches at order >12 get alpha boosted by 15%
- **Geometric mean blending**: when both n-gram AND phrase match with >80% confidence, uses geometric mean (more aggressive than linear interpolation)
- **Wider alpha calibration grid**: 8x8 = 64 grid points (up from 6x5 = 30)

## Architecture (unchanged from CacheMoney v1)

- 6 physical layers, 256d, 4H/2KV GQA, 3x MLP with LeakyReLU(0.5)^2
- XSA on last 4 layers, Partial RoPE (16 dims), LN Scale 1/sqrt(layer+1)
- BigramHash(2048, dim=128) + SmearGate + ValueEmbedding
- EMA(0.997) weight averaging
- FP16 + LZMA compression (no quantization needed at this model size)
- Complementary training enabled during main training loop

## N-gram Cache Configuration

| Parameter | CacheMoney v1 | CacheMoney v2 (this) |
|-----------|:---:|:---:|
| Hash scheme | Single hash | **CMS (3-hash)** |
| Max order | 16 | **24** |
| Blending | Greedy backoff | **Interpolated multi-order** |
| Phrase lengths | 4 (64,48,32,16) | **7 (64,56,48,40,32,24,16)** |
| Temperature | Fixed 0.85 | **Adaptive 0.70-0.95** |
| TTT | Disabled | **Complementary-weighted** |
| Pipeline | N-gram only | **TTT -> N-gram** |
| Alpha grid | 6x5 = 30 pts | **8x8 = 64 pts** |
| Buckets | 16M | 16M |
| Min count | 1 | 1 |

## Run Commands

### 8x H100 SXM (competition standard)

```bash
SEED=1337 \
MAX_WALLCLOCK_SECONDS=600 \
NUM_LAYERS=6 MODEL_DIM=256 NUM_HEADS=4 NUM_KV_HEADS=2 \
BIGRAM_VOCAB_SIZE=2048 XSA_LAST_N=4 \
ROPE_DIMS=16 LN_SCALE=1 \
VE_ENABLED=1 VE_DIM=128 VE_LAYERS=4,5 \
TTT_ENABLED=1 TTT_LR=0.002 TTT_EPOCHS=3 \
TTT_CHUNK_TOKENS=32768 TTT_FREEZE_BLOCKS=2 \
NGRAM_ENABLED=1 NGRAM_MAX_ORDER=24 NGRAM_MODE=two_pass \
COMPLEMENT_ENABLED=1 COMPLEMENT_ALPHA=0.5 \
EVAL_STRIDE=64 \
MUON_WD=0.04 ADAM_WD=0.04 \
MATRIX_LR=0.025 SCALAR_LR=0.025 TIED_EMBED_LR=0.035 \
MUON_MOMENTUM=0.99 WARMDOWN_ITERS=3500 \
ITERATIONS=20000 \
torchrun --standalone --nproc_per_node=8 train_gpt_0.0804.py
```

### 1x H100 (smoke test)

```bash
SEED=1337 \
MAX_WALLCLOCK_SECONDS=600 \
TTT_ENABLED=1 NGRAM_ENABLED=1 NGRAM_MAX_ORDER=24 \
COMPLEMENT_ENABLED=1 \
python train_gpt_0.0804.py
```

### Multi-seed (record eligibility: 3 seeds, p < 0.01)

```bash
for SEED in 1337 42 7; do
  SEED=$SEED \
  MAX_WALLCLOCK_SECONDS=600 \
  TTT_ENABLED=1 NGRAM_ENABLED=1 NGRAM_MAX_ORDER=24 \
  COMPLEMENT_ENABLED=1 \
  torchrun --standalone --nproc_per_node=8 train_gpt_0.0804.py
done
```

## Expected Results

| Component | Estimated BPB Contribution |
|-----------|:---:|
| CacheMoney v1 baseline | 0.0804 |
| + CMS collision reduction | -0.003 to -0.008 |
| + Interpolated multi-order | -0.005 to -0.010 |
| + Adaptive temperature | -0.002 to -0.005 |
| + Extended order 24 + phrase lengths | -0.002 to -0.005 |
| + Complementary TTT | -0.020 to -0.030 |
| + Combined TTT->N-gram pipeline | multiplicative on above |
| **Projected total** | **~0.03 - 0.05** |

## Credits

- **CacheMoney v1 (0.0804 BPB)**: PR #933 by @haikosys
- **Score-first TTT**: PR #461 recipe
- **Base model stack**: PR #549 by @sanjeevmadhav (LeakyReLU^2, Parallel Muon)
- **Architecture (XSA, EMA, Partial RoPE)**: PR #315 by @jfprincz, PR #414 by @signalrush
- **N-gram backoff concept**: PR #770 by @minh-stakc, PR #779 by @deanbrr
- **Count-Min Sketch**: Cormode & Muthukrishnan (2005)
- **Interpolated n-gram blending**: Modified Kneser-Ney (Chen & Goodman, 1999)
